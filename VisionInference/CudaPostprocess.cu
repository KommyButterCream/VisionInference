#include "CudaPostprocess.cuh"

#include <cuda_runtime.h> // for __device__, __global__, blockIdx, blockDim, threadIdx, gridDim, ceil, fmin, fmax, isfinite, atomicExch, atomicAdd, __fmul_rn, __fadd_rn, dim3, cudaMemsetAsync, cudaGetLastError

#include <cstddef> // for std::size_t
#include <cmath> // for std::isfinite
#include <limits> // for std::numeric_limits
#include <cstdint> // for std::int32_t, std::uint8_t

namespace VisionInference::Detail
{
    namespace
    {
        // 모델 좌표에서 패딩을 제거하고 원본 이미지 범위로 제한
        __device__ float RestoreDetectionCoordinate(
            float coordinate,
            int padding,
            double scale,
            int sourceLength)
        {
            // 패딩 제거 -> resized 배율로 나누기 -> 원본 이미지 범위 제한 -> float 좌표 저장

            const double restored = (static_cast<double>(coordinate) - padding) / scale;
            const double upper = static_cast<double>(sourceLength);
            const double clipped =
                restored < 0.0 ? 0.0 :
                restored > upper ? upper :
                restored;

            return static_cast<float>(clipped);
        }

    }

    // 검출 후보를 검증하고 원본 좌표로 복원하며 점수·최소 크기 조건에 맞지 않는 후보를 제외한다.
    __global__ void DetectionPostprocessKernel(
        float* output,
        std::size_t candidateCount,
        int sourceWidth,
        int sourceHeight,
        int padLeft,
        int padTop,
        double scaleX,
        double scaleY,
        float threshold,
        float minWidth,
        float minHeight)
    {
        using Column = DetectionOutput::Column;

        const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;

        if (index >= candidateCount)
        {
            return;
        }

        float* row = output + index * Column::Count;

        // threshold 에서 제외될 후보도 원본 숫자 검증은 수행한다.
        for (std::size_t field = 0; field < Column::Count; ++field)
        {
            if (!isfinite(row[field]))
            {
                row[Column::Score] = DetectionOutput::InvalidScore;
                return;
            }
        }

        const float score = row[Column::Score];
        const double classId = static_cast<double>(row[Column::ClassId]);

        // int32 범위를 확인한 뒤 정수 변환을 수행
        if (score < 0.0f || score > 1.0f || classId < 0.0 || classId > 2147483647.0)
        {
            row[Column::Score] = DetectionOutput::InvalidScore;
            return;
        }

        if (classId != static_cast<double>(static_cast<int>(classId)))
        {
            row[Column::Score] = DetectionOutput::InvalidScore;
            return;
        }

        // CPU와 동일하게 threshold와 같은 점수는 포함
        if (score < threshold)
        {
            row[Column::Score] = DetectionOutput::RejectedScore;
            return;
        }

        const float left = RestoreDetectionCoordinate(row[Column::Left], padLeft, scaleX, sourceWidth);
        const float top = RestoreDetectionCoordinate(row[Column::Top], padTop, scaleY, sourceHeight);
        const float right = RestoreDetectionCoordinate(row[Column::Right], padLeft, scaleX, sourceWidth);
        const float bottom = RestoreDetectionCoordinate(row[Column::Bottom], padTop, scaleY, sourceHeight);

        // CPU와 동일하게 float로 복원된 좌표에서 크기를 계산
        const float width = right - left;
        const float height = bottom - top;

        if (width <= 0.0f || height <= 0.0f || width < minWidth || height < minHeight)
        {
            row[Column::Score] = DetectionOutput::RejectedScore;
            return;
        }

        // 유효한 후보만 원본 이미지 좌표로 덮어쓴다.
        row[Column::Left] = left;
        row[Column::Top] = top;
        row[Column::Right] = right;
        row[Column::Bottom] = bottom;
    }

    // 분할 출력의 유한값·점수·클래스 범위를 검사하고 비정상 값이 있으면 오류를 기록한다.
    __global__ void SegmentationValidateKernel(
        const float* predictions,
        std::size_t candidateCount,
        std::size_t rowSize,
        const float* prototypes,
        std::size_t prototypeElements,
        std::int32_t classCount,
        std::int32_t* error)
    {
        using Column = SegmentationOutput::Column;

        const std::size_t first = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        const std::size_t stride = static_cast<std::size_t>(blockDim.x) * gridDim.x;

        // Candidate 의 값 적합성 판단
        for (std::size_t index = first; index < candidateCount; index += stride)
        {
            const float* row = predictions + index * rowSize;

            bool valid = true;

            for (std::size_t field = 0; field < rowSize; ++field)
            {
                if (!isfinite(row[field]))
                {
                    valid = false;
                    break;
                }
            }

            // NaN·무한대를 정수로 변환하지 않도록 먼저 유효성을 확인한다.
            if (valid)
            {
                const float score = row[Column::Score];
                const float classId = row[Column::ClassId];

                if (score < 0.0f || score > 1.0f || classId < 0.0f || classId >= static_cast<float>(classCount))
                {
                    valid = false;
                }
                else if (classId != static_cast<float>(static_cast<std::int32_t>(classId)))
                {
                    valid = false;
                }
            }

            if (!valid)
            {
                atomicExch(error, 1);
            }
        }

        // Prototype 의 값 적합성 판단
        // Prototype은 선형 배열로 순회하며 모든 원소를 검사한다.
        for (std::size_t index = first; index < prototypeElements; index += stride)
        {
            if (!isfinite(prototypes[index]))
            {
                atomicExch(error, 1);
            }
        }
    }

    // 조건을 통과한 분할 후보의 인덱스를 점수 내림차순으로 선택하고 선택 개수를 기록한다.
    __global__ void SegmentationSelectCandidatesKernel(
        const float* predictions,
        std::size_t candidateCount,
        std::size_t rowSize,
        float scoreThreshold,
        std::size_t maxInstances,
        const std::int32_t* error,
        std::int32_t* candidates,
        std::int32_t* selectedCount)
    {
        using Column = SegmentationOutput::Column;

        // 스레드 1개로만 처리한다.
        // 후보 목록은 스레드 하나가 순서대로 작성한다.
        if (blockIdx.x != 0 || threadIdx.x != 0)
        {
            return;
        }

        *selectedCount = 0;

        // 앞선 검증에서 문제가 발견되면 후보를 만들지 않는다.
        if (*error != 0)
        {
            return;
        }

        std::size_t count = 0;

        for (std::size_t index = 0; index < candidateCount; ++index)
        {
            // 각 Candidate 시작 주소(row)를 계산
            const float* row = predictions + index * rowSize;
            const float score = row[Column::Score];

            // CPU와 동일하게 threshold와 같은 점수도 포함한다.
            if (score < scoreThreshold)
            {
                continue;
            }

            if (row[Column::Right] <= row[Column::Left] || row[Column::Bottom] <= row[Column::Top])
            {
                continue;
            }

            // 삽입 위치는 현재 저장된 요소의 다음번 인덱스를 가리킬 것이다.
            std::size_t position = count;

            // 어떤 순서로 읽을지 정하는 번호 목록 생성 (삽입 정렬)
            // 기존 후보들을 밀어서 자리 만들기
            while (position > 0)
            {
                // 앞 후보의 번호와 점수를 읽는다.
                const std::int32_t previousIndex = candidates[position - 1];
                const float previousScore = predictions[static_cast<std::size_t>(previousIndex) * rowSize + Column::Score];

                // 이전 점수가 더 높거나 같으면 그 뒤에 넣는다.
                // 원본 행 순서로 방문하므로 동점은 작은 행 번호가 먼저다.
                if (previousScore >= score)
                {
                    break;
                }

                // 새 후보가 더 높은 점수이므로 기존 후보를 오른쪽으로 한 칸 옮긴다
                candidates[position] = previousIndex;

                // 옮겼으므로 이제 비어있는 위치를 가리킨다.
                --position;
            }

            // 찾은 자리에 새 후보 번호 넣기
            candidates[position] = static_cast<std::int32_t>(index);
            ++count;
        }

        // 높은 점수 순서로 정렬한 후 처리 개수를 제한한다.
        if (maxInstances != 0 && count > maxInstances)
        {
            count = maxInstances;
        }

        *selectedCount = static_cast<std::int32_t>(count);
    }

    // 선택된 객체의 계수와 공통 prototype 평면을 가중합하여 객체별 logit 마스크를 계산한다.
    __global__ void SegmentationCalculateMaskKernel(
        const float* predictions,       // 후보별 박스·점수·클래스·마스크 계수
        std::size_t candidateCount,
        std::size_t rowSize,
        const float* prototypes,        // 후보들이 공통으로 사용하는 32개의 마스크 재료 평면
        std::size_t maskPixels,
        const std::int32_t* candidates,
        const std::int32_t* selectedCount,
        std::size_t selectedOrdinal,
        float* mask,
        std::int32_t* error)
    {
        using Column = SegmentationOutput::Column;

        // 이 커널도 오류를 기록하므로 오류 플래그를 원자적으로 읽는다.
        if (atomicAdd(error, 0) != 0)
        {
            return;
        }

        const std::int32_t count = *selectedCount;

        // 선택된 후보 수보다 뒤의 순번은 처리할 객체가 없다.
        if (count <= 0 || selectedOrdinal >= static_cast<std::size_t>(count))
        {
            return;
        }

        if (static_cast<std::size_t>(count) > candidateCount)
        {
            atomicExch(error, 1);
            return;
        }

        // 이번에 처리할 후보 인덱스
        const std::int32_t candidate = candidates[selectedOrdinal];

        if (candidate < 0 || static_cast<std::size_t>(candidate) >= candidateCount)
        {
            atomicExch(error, 1);
            return;
        }

        // 마스크 계수 시작 위치 찾는다.
        const float* coefficients = predictions + static_cast<std::size_t>(candidate) * rowSize + Column::MaskBegin;

        const std::size_t maskChannels = rowSize - Column::MaskBegin;
        const std::size_t first = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        const std::size_t stride = static_cast<std::size_t>(blockDim.x) * gridDim.x; // 전체 스레드 수량

        for (std::size_t pixel = first; pixel < maskPixels; pixel += stride)
        {
            float value = 0.0f;

            // 모든 prototype 평면에서 같은 위치의 값을 읽어 합산한다.
            for (std::size_t channel = 0; channel < maskChannels; ++channel)
            {
                // 각 마스크 픽셀에서 n 개 평면의 같은 위치를 읽는다.
                const float prototype = prototypes[channel * maskPixels + pixel];

                // 곱셈과 덧셈의 반올림을 분리해 FMA 결합을 피한다.
                const float product = __fmul_rn(coefficients[channel], prototype);

                value = __fadd_rn(value, product);
            }

            // 유한한 입력끼리 계산해도 누적 결과가 overflow할 수 있다.
            if (!isfinite(value))
            {
                atomicExch(error, 1);
                mask[pixel] = 0.0f;
                continue;
            }

            // 계산 결과를 마스크에 기록
            mask[pixel] = value;
        }
    }

    // source는 한 채널 float 이미지다.
    // strideElements는 바이트가 아니라 한 행의 float 원소 간격이다.
    __device__ float SampleSegmentationMask(
        const float* source,
        std::size_t strideElements,
        int width,
        int height,
        double x,
        double y)
    {
        // 경계 바깥에서는 가장 가까운 가장자리 값을 사용한다.
        const double maxX = static_cast<double>(width - 1);
        const double maxY = static_cast<double>(height - 1);

        x = x < 0.0 ? 0.0 : (x > maxX ? maxX : x);
        y = y < 0.0 ? 0.0 : (y > maxY ? maxY : y);

        // 음수를 제거했으므로 정수 변환은 내림과 같다.
        const int x0 = static_cast<int>(x);
        const int y0 = static_cast<int>(y);

        const int x1 = x0 < width - 1 ? x0 + 1 : x0;
        const int y1 = y0 < height - 1 ? y0 + 1 : y0;

        const float weightX = static_cast<float>(x - x0);
        const float weightY = static_cast<float>(y - y0);

        const float* top = source + static_cast<std::size_t>(y0) * strideElements;
        const float* bottom = source + static_cast<std::size_t>(y1) * strideElements;

        // 위쪽 두 점과 아래쪽 두 점을 각각 가로 방향으로 보간한다.
        const float upper = __fadd_rn(
            __fmul_rn(top[x0], 1.0f - weightX),
            __fmul_rn(top[x1], weightX));

        const float lower = __fadd_rn(
            __fmul_rn(bottom[x0], 1.0f - weightX),
            __fmul_rn(bottom[x1], weightX));

        // 두 행의 보간 결과를 세로 방향으로 섞는다.
        return __fadd_rn(
            __fmul_rn(upper, 1.0f - weightY),
            __fmul_rn(lower, weightY));
    }

    // 객체별 logit 마스크를 이중 선형 보간하여 패딩 제거에 필요한 작업 크기로 확대한다.
    __global__ void SegmentationResizeMaskKernel(
        const float* source,
        int sourceWidth,
        int sourceHeight,
        float* destination,
        int destinationWidth,
        int destinationHeight,
        const std::int32_t* selectedCount,
        std::size_t selectedOrdinal,
        std::int32_t* error)
    {
        if (atomicAdd(error, 0) != 0)
        {
            return;
        }

        const std::int32_t count = *selectedCount;

        if (count <= 0 || selectedOrdinal >= static_cast<std::size_t>(count))
        {
            return;
        }

        const std::size_t width = static_cast<std::size_t>(destinationWidth);
        const std::size_t pixels = width * static_cast<std::size_t>(destinationHeight);

        const std::size_t first = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        const std::size_t stride = static_cast<std::size_t>(blockDim.x) * gridDim.x;

        // scale 만큼 이미지를 키운다(Resize)
        const double scaleX = static_cast<double>(sourceWidth) / destinationWidth;
        const double scaleY = static_cast<double>(sourceHeight) / destinationHeight;

        for (std::size_t pixel = first; pixel < pixels; pixel += stride)
        {
            // 확대 임시 결과 이미지에서의 출력 픽셀 좌표 x, y
            const std::size_t x = pixel % width;
            const std::size_t y = pixel / width;

            // 출력 픽셀에서 원본을 거꾸로 찾아 읽는다.
            // 확대 후 픽셀의 중심을 확대 전 마스크 좌표로 역변환한다.
            const double sourceX = (static_cast<double>(x) + 0.5) * scaleX - 0.5;
            const double sourceY = (static_cast<double>(y) + 0.5) * scaleY - 0.5;

            // 주변 4개 픽셀로 보간
            const float value = SampleSegmentationMask(
                source,
                static_cast<std::size_t>(sourceWidth),
                sourceWidth,
                sourceHeight,
                sourceX,
                sourceY);

            if (!isfinite(value))
            {
                atomicExch(error, 1);
                destination[pixel] = 0.0f;
                continue;
            }

            // 확대된 마스크에 결과 픽셀을 쓴다
            destination[pixel] = value;
        }
    }

    // 마스크를 원본 좌표로 보간해 박스·임계값 조건을 적용하고 기존 라벨을 유지하며 클래스 맵에 병합한다.
    __global__ void SegmentationMergeMaskKernel(
        const float* predictions,
        std::size_t candidateCount,
        std::size_t rowSize,
        const std::int32_t* candidates,
        const std::int32_t* selectedCount,
        std::size_t selectedOrdinal,
        const float* mask,
        int workingWidth,
        int cropLeft,
        int cropTop,
        int contentWidth,
        int contentHeight,
        int sourceWidth,
        int sourceHeight,
        int padLeft,
        int padTop,
        double scaleX,
        double scaleY,
        double logitThreshold,
        std::uint8_t* classMap,
        std::int32_t* error)
    {
        using Column = SegmentationOutput::Column;

        if (atomicAdd(error, 0) != 0)
        {
            return;
        }

        const std::int32_t count = *selectedCount;

        if (count <= 0 || selectedOrdinal >= static_cast<std::size_t>(count))
        {
            return;
        }

        if (static_cast<std::size_t>(count) > candidateCount)
        {
            atomicExch(error, 1);
            return;
        }

        // 처리할 후보 인덱스
        const std::int32_t candidate = candidates[selectedOrdinal];

        if (candidate < 0 || static_cast<std::size_t>(candidate) >= candidateCount)
        {
            atomicExch(error, 1);
            return;
        }

        const float* row = predictions + static_cast<std::size_t>(candidate) * rowSize;

        // 박스 좌표는 모델 입력 기준이므로 전처리의 패딩과 배율을 되돌린다.
        // 원본 이미지 기준으로 좌표를 되돌린다.
        const double left = (static_cast<double>(row[Column::Left]) - padLeft) / scaleX;
        const double top = (static_cast<double>(row[Column::Top]) - padTop) / scaleY;
        const double right = (static_cast<double>(row[Column::Right]) - padLeft) / scaleX;
        const double bottom = (static_cast<double>(row[Column::Bottom]) - padTop) / scaleY;

        // 클래스 ID의 범위와 정수 여부는 앞선 검증 커널에서 확인했다.
        const auto label = static_cast<std::uint8_t>(static_cast<std::int32_t>(row[Column::ClassId]) + 1);

        // 마스크에서 패딩을 제거한 영역의 시작 주소
        const float* content =
            mask +
            static_cast<std::size_t>(cropTop) *         // 마스크 기준 좌표
            static_cast<std::size_t>(workingWidth) +    // 마스크 기준 좌표
            static_cast<std::size_t>(cropLeft);         // 마스크 기준 좌표

        // left <= x < right에 해당하는 정수 픽셀 범위를 원본 안으로 제한한다.
        // 원본 이미지 좌표, 객체 박스 안의 픽셀만 스레드가 나누어 처리. 이미지 전체 처리가 아니다.
        // LT, RB Rectangle 영역만 처리해서 속도 향상을 시킨다.
        const int xBegin = static_cast<int>(ceil(fmin(fmax(left, 0.0), static_cast<double>(sourceWidth))));
        const int xEnd = static_cast<int>(ceil(fmin(fmax(right, 0.0), static_cast<double>(sourceWidth))));
        const int yBegin = static_cast<int>(ceil(fmin(fmax(top, 0.0), static_cast<double>(sourceHeight))));
        const int yEnd = static_cast<int>(ceil(fmin(fmax(bottom, 0.0), static_cast<double>(sourceHeight))));

        if (xEnd <= xBegin || yEnd <= yBegin)
        {
            return;
        }

        // 객체 영역의 너비와 픽셀 수 계산
        const auto width = static_cast<std::size_t>(xEnd - xBegin);
        const std::size_t pixels = width * static_cast<std::size_t>(yEnd - yBegin);

        // 스레드 인덱스
        const std::size_t first = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        const std::size_t stride = static_cast<std::size_t>(blockDim.x) * gridDim.x;

        // 원본 이미지 좌표에서 유효 마스크 영역으로 돌아가는 배율이다.
        const double maskScaleX = static_cast<double>(contentWidth) / sourceWidth;
        const double maskScaleY = static_cast<double>(contentHeight) / sourceHeight;

        for (std::size_t pixel = first; pixel < pixels; pixel += stride)
        {
            // 원본 이미지 좌표
            const double x = static_cast<double>(xBegin + pixel % width);
            const double y = static_cast<double>(yBegin + pixel / width);

            // CPU와 동일하게 left <= x < right, top <= y < bottom을 적용한다.
            if (x < left || x >= right || y < top || y >= bottom)
            {
                continue;
            }

            // 원본 이미지 좌표로부터 마스크 이미지 소수점 좌표 계산
            const double maskX = (x + 0.5) * maskScaleX - 0.5;
            const double maskY = (y + 0.5) * maskScaleY - 0.5;

            // 마스크 이미지에서 주변 4개 픽셀로 보간
            const float value = SampleSegmentationMask(
                content,
                static_cast<std::size_t>(workingWidth),
                contentWidth,
                contentHeight,
                maskX,
                maskY);

            if (!isfinite(value))
            {
                atomicExch(error, 1);
                continue;
            }

            // ROI 내부 인덱스를 원본 클래스 맵 인덱스로 변환한다.
            const std::size_t outputPixel =
                static_cast<std::size_t>(y) * static_cast<std::size_t>(sourceWidth) +
                static_cast<std::size_t>(x);

            // 원본 이미지 크기와 동일한 ClassMap 에 결과를 쓴다.
            // 높은 점수 후보가 먼저 기록한 픽셀은 덮어쓰지 않는다.
            if (classMap[outputPixel] == 0 && static_cast<double>(value) > logitThreshold)
            {
                classMap[outputPixel] = label;
            }
        }
    }

    cudaError_t LaunchDetectionPostprocess(
        float* output,
        std::size_t candidateCount,
        int sourceWidth,
        int sourceHeight,
        int padLeft,
        int padTop,
        double scaleX,
        double scaleY,
        float threshold,
        float minWidth,
        float minHeight,
        cudaStream_t stream) noexcept
    {
        if (output == nullptr ||
            stream == nullptr ||
            candidateCount == 0 ||
            sourceWidth <= 0 ||
            sourceHeight <= 0 ||
            padLeft < 0 ||
            padTop < 0)
        {
            return cudaErrorInvalidValue;
        }

        // 좌표 복원에서 나눗셈에 사용하는 배율을 검증한다.
        if (!std::isfinite(scaleX) ||
            !std::isfinite(scaleY) ||
            scaleX <= 0.0 ||
            scaleY <= 0.0)
        {
            return cudaErrorInvalidValue;
        }

        if (!std::isfinite(threshold) ||
            threshold < 0.0f ||
            threshold > 1.0f ||
            !std::isfinite(minWidth) ||
            !std::isfinite(minHeight) ||
            minWidth < 0.0f ||
            minHeight < 0.0f)
        {
            return cudaErrorInvalidValue;
        }

        constexpr std::size_t maxSize = (std::numeric_limits<std::size_t>::max)();
        constexpr std::size_t rowBytes = DetectionOutput::Column::Count * sizeof(float);

        // 후보 개수를 바이트 크기로 변환할 때의 오버플로를 방지한다.
        if (candidateCount > maxSize / rowBytes)
        {
            return cudaErrorInvalidValue;
        }

        constexpr unsigned int blockSize = 256;

        // 덧셈 오버플로 없이 필요한 블록 수를 올림 계산한다.
        const std::size_t blockCount = (candidateCount - 1) / blockSize + 1;

        // 현재 지원하는 CUDA 장치의 grid.x 범위 안에서 실행한다.
        if (blockCount > 2147483647u)
        {
            return cudaErrorInvalidConfiguration;
        }

        const dim3 block(blockSize);
        const dim3 grid(static_cast<unsigned int>(blockCount));

        DetectionPostprocessKernel<<<grid, block, 0, stream>>>(
            output,
            candidateCount,
            sourceWidth,
            sourceHeight,
            padLeft,
            padTop,
            scaleX,
            scaleY,
            threshold,
            minWidth,
            minHeight);

        // 실행 요청 오류만 확인한다. GPU 완료 대기는 호출자가 담당한다.
        return cudaGetLastError();
    }

    cudaError_t LaunchSegmentationValidate(
        const float* predictions,
        std::size_t candidateCount,
        std::size_t rowSize,
        const float* prototypes,
        std::size_t prototypeElements,
        std::int32_t classCount,
        std::int32_t* error,
        cudaStream_t stream) noexcept
    {
        if (predictions == nullptr ||
            prototypes == nullptr ||
            error == nullptr ||
            stream == nullptr ||
            candidateCount == 0 ||
            prototypeElements == 0 ||
            rowSize <= SegmentationOutput::MaskBegin ||
            classCount <= 0 ||
            classCount > 255)
        {
            return cudaErrorInvalidValue;
        }

        constexpr std::size_t maxSize = (std::numeric_limits<std::size_t>::max)();

        if (candidateCount > maxSize / rowSize ||
            candidateCount * rowSize > maxSize / sizeof(float) ||
            prototypeElements > maxSize / sizeof(float))
        {
            return cudaErrorInvalidValue;
        }

        // 같은 stream에서 초기화 후 검증 커널이 실행된다.
        const cudaError_t clearStatus = cudaMemsetAsync(error, 0, sizeof(std::int32_t), stream);

        if (clearStatus != cudaSuccess)
        {
            return clearStatus;
        }

        constexpr unsigned int threads = 256;
        constexpr std::size_t maxBlocks = 4096; // 큰 출력도 제한된 grid에서 stride 간격으로 끝까지 검사한다.

        const std::size_t workCount = candidateCount > prototypeElements ? candidateCount : prototypeElements;
        const std::size_t requiredBlocks = (workCount - 1) / threads + 1;
        const auto blocks = static_cast<unsigned int>(requiredBlocks < maxBlocks ? requiredBlocks : maxBlocks);

        SegmentationValidateKernel<<<blocks, threads, 0, stream>>>(
            predictions,
            candidateCount,
            rowSize,
            prototypes,
            prototypeElements,
            classCount,
            error);

        return cudaGetLastError();
    }

    cudaError_t LaunchSegmentationSelectCandidates(
        const float* predictions,
        std::size_t candidateCount,
        std::size_t rowSize,
        float scoreThreshold,
        std::size_t maxInstances,
        const std::int32_t* error,
        std::int32_t* candidates,
        std::int32_t* selectedCount,
        cudaStream_t stream) noexcept
    {
        if (predictions == nullptr ||
            error == nullptr ||
            candidates == nullptr ||
            selectedCount == nullptr ||
            stream == nullptr ||
            candidateCount == 0 ||
            rowSize <= SegmentationOutput::MaskBegin ||
            maxInstances > candidateCount)
        {
            return cudaErrorInvalidValue;
        }

        if (!std::isfinite(scoreThreshold) || scoreThreshold < 0.0f || scoreThreshold > 1.0f)
        {
            return cudaErrorInvalidValue;
        }

        constexpr std::size_t maxSize = (std::numeric_limits<std::size_t>::max)();
        constexpr std::int32_t maxCount = (std::numeric_limits<std::int32_t>::max)();

        if (candidateCount > static_cast<std::size_t>(maxCount) ||
            candidateCount > maxSize / sizeof(std::int32_t) ||
            candidateCount > maxSize / rowSize ||
            candidateCount * rowSize > maxSize / sizeof(float))
        {
            return cudaErrorInvalidValue;
        }

        // 블록 하나, 스레드 하나로 후보 선택과 정렬을 수행한다.
        SegmentationSelectCandidatesKernel<<<1, 1, 0, stream>>>(
            predictions,
            candidateCount,
            rowSize,
            scoreThreshold,
            maxInstances,
            error,
            candidates,
            selectedCount);

        return cudaGetLastError();
    }

    cudaError_t LaunchSegmentationCalculateMask(
        const float* predictions,
        std::size_t candidateCount,
        std::size_t rowSize,
        const float* prototypes,
        std::size_t maskPixels,
        const std::int32_t* candidates,
        const std::int32_t* selectedCount,
        std::size_t selectedOrdinal,
        float* mask,            // output
        std::int32_t* error,    // output
        cudaStream_t stream) noexcept
    {
        if (predictions == nullptr ||
            prototypes == nullptr ||
            candidates == nullptr ||
            selectedCount == nullptr ||
            mask == nullptr ||
            error == nullptr ||
            stream == nullptr ||
            candidateCount == 0 ||
            maskPixels == 0 ||
            rowSize <= SegmentationOutput::MaskBegin ||
            selectedOrdinal >= candidateCount)
        {
            return cudaErrorInvalidValue;
        }

        constexpr std::size_t maxSize = (std::numeric_limits<std::size_t>::max)();
        constexpr std::int32_t maxCount = (std::numeric_limits<std::int32_t>::max)();
        const std::size_t maskChannels = rowSize - SegmentationOutput::MaskBegin;

        if (candidateCount > static_cast<std::size_t>(maxCount) ||
            candidateCount > maxSize / rowSize ||
            candidateCount * rowSize > maxSize / sizeof(float) ||
            maskPixels > maxSize / maskChannels ||
            maskPixels * maskChannels > maxSize / sizeof(float))
        {
            return cudaErrorInvalidValue;
        }

        constexpr unsigned int threads = 256;
        constexpr std::size_t maxBlocks = 4096;
        const std::size_t requiredBlocks = (maskPixels - 1) / threads + 1;
        const auto blocks = static_cast<unsigned int>(requiredBlocks < maxBlocks ? requiredBlocks : maxBlocks);

        SegmentationCalculateMaskKernel<<<blocks, threads, 0, stream>>>(
            predictions,
            candidateCount,
            rowSize,
            prototypes,
            maskPixels,
            candidates,
            selectedCount,
            selectedOrdinal,
            mask,           // output
            error);         // output

        return cudaGetLastError();
    }

    cudaError_t LaunchSegmentationResizeMask(
        const float* source,
        int sourceWidth,
        int sourceHeight,
        float* destination,
        int destinationWidth,
        int destinationHeight,
        const std::int32_t* selectedCount,
        std::size_t selectedOrdinal,
        std::int32_t* error,
        cudaStream_t stream) noexcept
    {
        if (source == nullptr ||
            destination == nullptr ||
            source == destination ||
            selectedCount == nullptr ||
            error == nullptr ||
            stream == nullptr ||
            sourceWidth <= 0 ||
            sourceHeight <= 0 ||
            destinationWidth <= 0 ||
            destinationHeight <= 0)
        {
            return cudaErrorInvalidValue;
        }

        constexpr std::size_t maxSize = (std::numeric_limits<std::size_t>::max)();

        const auto sourceW = static_cast<std::size_t>(sourceWidth);
        const auto sourceH = static_cast<std::size_t>(sourceHeight);
        const auto destinationW = static_cast<std::size_t>(destinationWidth);
        const auto destinationH = static_cast<std::size_t>(destinationHeight);

        if (sourceW > maxSize / sourceH || destinationW > maxSize / destinationH)
        {
            return cudaErrorInvalidValue;
        }

        const std::size_t sourcePixels = sourceW * sourceH;
        const std::size_t destinationPixels = destinationW * destinationH;

        if (sourcePixels > maxSize / sizeof(float) || destinationPixels > maxSize / sizeof(float))
        {
            return cudaErrorInvalidValue;
        }

        constexpr unsigned int threads = 256;
        constexpr std::size_t maxBlocks = 4096;
        const std::size_t requiredBlocks = (destinationPixels - 1) / threads + 1;
        const auto blocks = static_cast<unsigned int>(requiredBlocks < maxBlocks ? requiredBlocks : maxBlocks);

        SegmentationResizeMaskKernel<<<blocks, threads, 0, stream>>>(
            source,
            sourceWidth,
            sourceHeight,
            destination,
            destinationWidth,
            destinationHeight,
            selectedCount,
            selectedOrdinal,
            error);

        return cudaGetLastError();
    }

    cudaError_t LaunchSegmentationMergeMask(
        const float* predictions,
        std::size_t candidateCount,
        std::size_t rowSize,
        const std::int32_t* candidates,
        const std::int32_t* selectedCount,
        std::size_t selectedOrdinal,
        const float* mask,
        int workingWidth,
        int workingHeight,
        int cropLeft,
        int cropTop,
        int contentWidth,
        int contentHeight,
        int sourceWidth,
        int sourceHeight,
        int padLeft,
        int padTop,
        double scaleX,
        double scaleY,
        double logitThreshold,
        std::uint8_t* classMap,
        std::int32_t* error,
        cudaStream_t stream) noexcept
    {
        if (predictions == nullptr ||
            candidates == nullptr ||
            selectedCount == nullptr ||
            mask == nullptr ||
            classMap == nullptr ||
            error == nullptr ||
            stream == nullptr ||
            candidateCount == 0 ||
            rowSize <= SegmentationOutput::MaskBegin ||
            selectedOrdinal >= candidateCount)
        {
            return cudaErrorInvalidValue;
        }

        if (workingWidth <= 0 ||
            workingHeight <= 0 ||
            contentWidth <= 0 ||
            contentHeight <= 0 ||
            sourceWidth <= 0 ||
            sourceHeight <= 0 ||
            cropLeft < 0 ||
            cropTop < 0 ||
            padLeft < 0 ||
            padTop < 0)
        {
            return cudaErrorInvalidValue;
        }

        // crop 시작 위치가 유효하고 전체 영역이 작업 마스크 안에 있어야 한다.
        // 덧셈 대신 뺄셈으로 검사하여 좌표 합산의 오버플로우를 피한다.
        if (cropLeft >= workingWidth ||
            cropTop >= workingHeight ||
            contentWidth > workingWidth - cropLeft ||
            contentHeight > workingHeight - cropTop)
        {
            return cudaErrorInvalidValue;
        }

        if (!std::isfinite(scaleX) ||
            !std::isfinite(scaleY) ||
            scaleX <= 0.0 ||
            scaleY <= 0.0 ||
            !std::isfinite(logitThreshold))
        {
            return cudaErrorInvalidValue;
        }

        constexpr std::size_t maxSize = (std::numeric_limits<std::size_t>::max)();
        constexpr std::int32_t maxCount = (std::numeric_limits<std::int32_t>::max)();

        // prediction 행 주소와 후보 번호 배열의 크기 계산을 확인한다.
        if (candidateCount > static_cast<std::size_t>(maxCount) ||
            candidateCount > maxSize / sizeof(std::int32_t) ||
            candidateCount > maxSize / rowSize ||
            candidateCount * rowSize > maxSize / sizeof(float))
        {
            return cudaErrorInvalidValue;
        }

        const auto workingW = static_cast<std::size_t>(workingWidth);
        const auto workingH = static_cast<std::size_t>(workingHeight);
        const auto sourceW = static_cast<std::size_t>(sourceWidth);
        const auto sourceH = static_cast<std::size_t>(sourceHeight);

        if (workingW > maxSize / workingH || sourceW > maxSize / sourceH)
        {
            return cudaErrorInvalidValue;
        }

        const std::size_t workingPixels = workingW * workingH;
        const std::size_t sourcePixels = sourceW * sourceH;

        if (workingPixels > maxSize / sizeof(float))
        {
            return cudaErrorInvalidValue;
        }

        // classMap은 픽셀당 1바이트이므로 sourcePixels가 필요한 바이트 수다.
        constexpr unsigned int threads = 256;
        // 준비 작업을 수행하는 스레드 수를 제한하고 grid-stride로 ROI를 끝까지 처리한다.
        constexpr std::size_t maxBlocks = 128;
        const std::size_t requiredBlocks = (sourcePixels - 1) / threads + 1;
        const auto blocks = static_cast<unsigned int>(requiredBlocks < maxBlocks ? requiredBlocks : maxBlocks);

        SegmentationMergeMaskKernel<<<blocks, threads, 0, stream>>>(
            predictions,
            candidateCount,
            rowSize,
            candidates,
            selectedCount,
            selectedOrdinal,
            mask,
            workingWidth,
            cropLeft,
            cropTop,
            contentWidth,
            contentHeight,
            sourceWidth,
            sourceHeight,
            padLeft,
            padTop,
            scaleX,
            scaleY,
            logitThreshold,
            classMap,
            error);

        return cudaGetLastError();
    }
}
