#include "CudaPostprocess.cuh"

#include <cuda_runtime.h> // for __device__, __global__, blockIdx, blockDim, threadIdx, isfinite, dim3, cudaGetLastError

#include <cstddef> // for std::size_t
#include <cmath> // for std::isfinite
#include <limits> // for std::numeric_limits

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
}
