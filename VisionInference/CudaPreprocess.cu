#include "CudaPreprocess.cuh"

#include <cuda_runtime.h> // for __device__, __global__, __float2int_rn, blockIdx, blockDim, threadIdx, dim3, cudaError_t, cudaStream_t, cudaErrorInvalidValue, cudaErrorInvalidConfiguration, cudaGetLastError

#include <cstddef> // for std::size_t
#include <limits> // for std::numeric_limits

namespace VisionInference::Detail
{
    namespace
    {
        enum BgrChannel { Blue = 0, Green, Red };
        enum RgbPlane { RedPlane = 0, GreenPlane, BluePlane };

        // 원본 이미지 실수 좌표에서 특정 색상 채널의 값을 계산.
        // 한 픽셀의 한 채널 값을 0~1 범위로 반환.
        __device__ float SampleBilinear(
            const unsigned char* source,    // GPU에 복사된 원본 BGR 이미지
            std::size_t sourceStrideBytes,  // 다음 행까지의 바이트 간격
            int sourceWidth,                // 원본 너비
            int sourceHeight,               // 원본 높이
            float sourceX,                  // 값을 구할 원본 X 좌표
            float sourceY,                  // 값을 구할 원본 Y 좌표
            int channel)                    // B=0, G=1, R=2
        {
            // 가장 자리 밖의 좌표는 가장 가까운 픽셀로 제한
            // 유효 범위 좌표로 좌표 위치 계산
            sourceX = sourceX < 0.0f ? 0.0f : sourceX;
            sourceY = sourceY < 0.0f ? 0.0f : sourceY;

            const float maxX = static_cast<float>(sourceWidth - 1);
            const float maxY = static_cast<float>(sourceHeight - 1);

            sourceX = sourceX > maxX ? maxX : sourceX;
            sourceY = sourceY > maxY ? maxY : sourceY;

            // 주변 네 픽셀의 좌표 찾기
            // source 는 float 값이므로 소수점을 날려서 x0, y0 계산
            // x0, y0 에서 +1(px) 을 하여 x1, y1 계산
            const int x0 = static_cast<int>(sourceX);
            const int y0 = static_cast<int>(sourceY);

            const int x1 = x0 < sourceWidth - 1 ? x0 + 1 : x0;
            const int y1 = y0 < sourceHeight - 1 ? y0 + 1 : y0;

            // 각 픽셀을 얼마나 섞을지 weight 계산 
            const float weightX = sourceX - static_cast<float>(x0);
            const float weightY = sourceY - static_cast<float>(y0);
            
            // 위쪽 행, 아래쪽 행의 시작 메모리 주소 계산
            const auto* row0 = source + static_cast<std::size_t>(y0) * sourceStrideBytes;
            const auto* row1 = source + static_cast<std::size_t>(y1) * sourceStrideBytes;

            // 해당 행 안에서 원하는 픽셀과 채널의 위치 offset 계산
            const std::size_t offset0 = static_cast<std::size_t>(x0) * 3 + channel;
            const std::size_t offset1 = static_cast<std::size_t>(x1) * 3 + channel;

            // 가로 방향 먼저 weight 를 적용하여 섞는다.
            // row0[offset0] A: 왼쪽 위
            // row0[offset1] B: 오른쪽 위
            // row1[offset0] C : 왼쪽 아래
            // row1[offset1] D : 오른쪽 아래

            // top = A + B -> ab
            const float top = row0[offset0] * (1.0f - weightX) + row0[offset1] * weightX;
            
            // bottom = C + D -> cd
            const float bottom = row1[offset0] * (1.0f - weightX) + row1[offset1] * weightX;

            // 세로방향인 top 과 bottom 결과를 섞는다.
            // value = ab + cd
            const float value = top * (1.0f - weightY) + bottom * weightY;

            // 반올림 후 정수화
            const int rounded = __float2int_rn(value);
            const int pixel = rounded < 0 ? 0 : (rounded > 255 ? 255 : rounded);

            return static_cast<float>(pixel) / 255.0f;
        }

    }

    // BGR 이미지를 리사이즈·중앙 crop하고 정규화된 RGB 평면 텐서로 변환한다.
    __global__ void ClassificationPreprocessKernel(
        const unsigned char* source,
        std::size_t sourceStrideBytes,
        int sourceWidth,
        int sourceHeight,
        int resizedWidth,
        int resizedHeight,
        int cropLeft,
        int cropTop,
        int targetSize,
        float* destination)
    {
        // 출력 좌표 계산
        const int x = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
        const int y = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);

        if (x >= targetSize || y >= targetSize)
        {
            return;
        }

        // 잘라낸 출력 좌표를 resize 된 전체 이미지의 좌표로 되돌린다.
        // 중앙 crop의 시작 좌표를 더하여 resize 이미지 좌표로 변환한다.
        const int resizedX = x + cropLeft;
        const int resizedY = y + cropTop;

        // resize 이전, 원본 이미지의 좌표를 계산
        const float scaleX = static_cast<float>(sourceWidth) / static_cast<float>(resizedWidth);
        const float scaleY = static_cast<float>(sourceHeight) / static_cast<float>(resizedHeight);

        // 픽셀 중심으로 기준으로(0.5f) resize 이미지상의 좌표를 원본 이미지의 실수 좌표를 구한다.
        // sourceX, Y 는 원본 이미지상의 픽셀 인덱스 좌표.
        const float sourceX = (static_cast<float>(resizedX) + 0.5f) * scaleX - 0.5f;
        const float sourceY = (static_cast<float>(resizedY) + 0.5f) * scaleY - 0.5f;

        // 한 채널에 들어가는 픽셀 개수 계산(planeSize)
        const std::size_t side = static_cast<std::size_t>(targetSize);
        const std::size_t planeSize = side * side;

        // 출력 위치 인덱스 계산
        const std::size_t index = static_cast<std::size_t>(y) * side + static_cast<std::size_t>(x);

        // BGR 원본에서 채널을 선택하고 RGB의 각 평면에 저장
        destination[RgbPlane::RedPlane * planeSize + index] = SampleBilinear(
            source, sourceStrideBytes,
            sourceWidth, sourceHeight,
            sourceX, sourceY, BgrChannel::Red);

        destination[RgbPlane::GreenPlane * planeSize + index] = SampleBilinear(
            source, sourceStrideBytes,
            sourceWidth, sourceHeight,
            sourceX, sourceY, BgrChannel::Green);

        destination[RgbPlane::BluePlane * planeSize + index] = SampleBilinear(
            source, sourceStrideBytes,
            sourceWidth, sourceHeight,
            sourceX, sourceY, BgrChannel::Blue);

    }

    // OBJ·SEG 입력에 사용할 BGR 이미지를 letterbox하고 정규화된 RGB 평면 텐서로 변환한다.
    __global__ void DetectionPreprocessKernel(
        const unsigned char* source,
        std::size_t sourceStrideBytes,
        int sourceWidth,
        int sourceHeight,
        int resizedWidth,
        int resizedHeight,
        int padLeft,
        int padTop,
        int targetWidth,
        int targetHeight,
        float* destination)
    {
        // 출력 좌표 계산
        const int x = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
        const int y = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);

        if (x >= targetWidth || y >= targetHeight)
        {
            return;
        }

        const std::size_t width = static_cast<std::size_t>(targetWidth);
        const std::size_t planeSize = width * static_cast<std::size_t>(targetHeight);

        // 출력 위치 인덱스 계산
        const std::size_t index = static_cast<std::size_t>(y) * width + static_cast<std::size_t>(x);

        // 패딩을 제외한 resize 이미지 내부의 좌표
        const int resizedX = x - padLeft;
        const int resizedY = y - padTop;

        // 기본 패딩 값(Ultralytics의 기본 letterbox) : 114
        constexpr float paddingValue = 114.0f / 255.0f;

        float red = paddingValue;
        float green = paddingValue;
        float blue = paddingValue;

        // 이미지 영역에서만 원본 픽셀을 읽는다.
        if (resizedX >= 0 && resizedY >= 0 &&
            resizedX < resizedWidth && resizedY < resizedHeight)
        {
            const float scaleX = static_cast<float>(sourceWidth) / static_cast<float>(resizedWidth);
            const float scaleY = static_cast<float>(sourceHeight) / static_cast<float>(resizedHeight);

            // 픽셀 중심을 기준으로 원본의 실수 좌표를 계산
            const float sourceX = (static_cast<float>(resizedX) + 0.5f) * scaleX - 0.5f;
            const float sourceY = (static_cast<float>(resizedY) + 0.5f) * scaleY - 0.5f;

            red = SampleBilinear(
                source,
                sourceStrideBytes,
                sourceWidth,
                sourceHeight,
                sourceX,
                sourceY,
                BgrChannel::Red);

            green = SampleBilinear(
                source,
                sourceStrideBytes,
                sourceWidth,
                sourceHeight,
                sourceX,
                sourceY,
                BgrChannel::Green);

            blue = SampleBilinear(
                source,
                sourceStrideBytes,
                sourceWidth,
                sourceHeight,
                sourceX,
                sourceY,
                BgrChannel::Blue);
        }

        // 패딩 영역을 포함한 모든 출력 픽셀을 기록한다.
        destination[RgbPlane::RedPlane * planeSize + index] = red;
        destination[RgbPlane::GreenPlane * planeSize + index] = green;
        destination[RgbPlane::BluePlane * planeSize + index] = blue;
    }

    cudaError_t LaunchClassificationPreprocess(
        const unsigned char* source,
        std::size_t sourceStrideBytes,
        int sourceWidth,
        int sourceHeight,
        int resizedWidth,
        int resizedHeight,
        int cropLeft,
        int cropTop,
        int targetSize,
        float* destination,
        cudaStream_t stream) noexcept
    {
        if (source == nullptr ||
            destination == nullptr ||
            stream == nullptr ||
            sourceWidth <= 0 ||
            sourceHeight <= 0 ||
            resizedWidth <= 0 ||
            resizedHeight <= 0 ||
            targetSize <= 0 ||
            cropLeft < 0 ||
            cropTop < 0)
        {
            return cudaErrorInvalidValue;
        }

        // 크롭 영역 전체가 resize 이미지 안에 있어야 한다.
        if (targetSize > resizedWidth || targetSize > resizedHeight)
        {
            return cudaErrorInvalidValue;
        }

        // 오버플로우 방지를 위해 이항하여 뺄셈으로 변경
        if (cropLeft > resizedWidth - targetSize ||
            cropTop > resizedHeight - targetSize)
        {
            return cudaErrorInvalidValue;
        }

        constexpr std::size_t maxSize = (std::numeric_limits<std::size_t>::max)();

        const auto width = static_cast<std::size_t>(sourceWidth);
        const auto height = static_cast<std::size_t>(sourceHeight);
        const auto side = static_cast<std::size_t>(targetSize);

        if (width > maxSize / 3)
        {
            return cudaErrorInvalidValue;
        }
        
        // 행 주소 계산과 출력 버퍼 크기 계산의 오버플로를 방지한다.
        if (sourceStrideBytes < width * 3 ||
            sourceStrideBytes > maxSize / height ||
            side > maxSize / side)
        {
            return cudaErrorInvalidValue;
        }

        const std::size_t planeSize = side * side;

        if (planeSize > maxSize / (3 * sizeof(float)))
        {
            return cudaErrorInvalidValue;
        }

        // 기본 비교 버전: 블록 하나에 16×16개의 스레드를 배치한다.
        constexpr unsigned int blockSide = 16;

        // 모든 픽셀에 대해 계산이 가능하도록 올림 나눗셈 처리
        // 필요한 그리드의 크기 계산
        const unsigned int gridSide = (static_cast<unsigned int>(targetSize) - 1) / blockSide + 1;

        // 현재 2차원 실행 구조의 grid.y 한도를 넘는 입력은 거부한다.
        if (gridSide > 65535u)
        {
            return cudaErrorInvalidConfiguration;
        }

        const dim3 block(blockSide, blockSide);
        const dim3 grid(gridSide, gridSide);

        ClassificationPreprocessKernel<<<grid, block, 0, stream>>>(
            source,
            sourceStrideBytes,
            sourceWidth,
            sourceHeight,
            resizedWidth,
            resizedHeight,
            cropLeft,
            cropTop,
            targetSize,
            destination);

        // 실행 요청 오류를 확인한다. GPU 작업 완료를 기다리지는 않는다.
        return cudaGetLastError();
    }

    cudaError_t LaunchDetectionPreprocess(
        const unsigned char* source,
        std::size_t sourceStrideBytes,
        int sourceWidth,
        int sourceHeight,
        int resizedWidth,
        int resizedHeight,
        int padLeft,
        int padTop,
        int targetWidth,
        int targetHeight,
        float* destination,
        cudaStream_t stream) noexcept
    {
        if (source == nullptr ||
            destination == nullptr ||
            stream == nullptr ||
            sourceWidth <= 0 ||
            sourceHeight <= 0 ||
            resizedWidth <= 0 ||
            resizedHeight <= 0 ||
            targetWidth <= 0 ||
            targetHeight <= 0 ||
            padLeft < 0 ||
            padTop < 0)
        {
            return cudaErrorInvalidValue;
        }

        if (resizedWidth > targetWidth ||
            resizedHeight > targetHeight)
        {
            return cudaErrorInvalidValue;
        }

        // resize 이미지가 출력 영역 안에 완전히 들어가야 한다.
        // 덧셈 오버플로를 피하도록 뺄셈으로 검사한다.
        if (padLeft > targetWidth - resizedWidth ||
            padTop > targetHeight - resizedHeight)
        {
            return cudaErrorInvalidValue;
        }

        constexpr std::size_t maxSize = (std::numeric_limits<std::size_t>::max)();

        const auto sourceWidthSize = static_cast<std::size_t>(sourceWidth);
        const auto sourceHeightSize = static_cast<std::size_t>(sourceHeight);

        const auto targetWidthSize = static_cast<std::size_t>(targetWidth);
        const auto targetHeightSize = static_cast<std::size_t>(targetHeight);

        if (sourceWidthSize > maxSize / 3)
        {
            return cudaErrorInvalidValue;
        }

        // 원본 행 주소와 출력 평면 크기 계산을 검증한다.
        if (sourceStrideBytes < sourceWidthSize * 3 ||
            sourceStrideBytes > maxSize / sourceHeightSize ||
            targetWidthSize > maxSize / targetHeightSize)
        {
            return cudaErrorInvalidValue;
        }

        const std::size_t planeSize = targetWidthSize * targetHeightSize;

        if (planeSize > maxSize / (3 * sizeof(float)))
        {
            return cudaErrorInvalidValue;
        }

        constexpr unsigned int blockSide = 16;

        const unsigned int gridWidth =
            (static_cast<unsigned int>(targetWidth) - 1) /
            blockSide + 1;

        const unsigned int gridHeight =
            (static_cast<unsigned int>(targetHeight) - 1) /
            blockSide + 1;

        // 현재 사용하는 2차원 실행 구조의 grid.y 한도.
        if (gridHeight > 65535u)
        {
            return cudaErrorInvalidConfiguration;
        }

        const dim3 block(blockSide, blockSide);
        const dim3 grid(gridWidth, gridHeight);

        DetectionPreprocessKernel<<<grid, block, 0, stream>>>(
            source,
            sourceStrideBytes,
            sourceWidth,
            sourceHeight,
            resizedWidth,
            resizedHeight,
            padLeft,
            padTop,
            targetWidth,
            targetHeight,
            destination);

        // 등록 오류만 확인하며 GPU 완료는 기다리지 않는다.
        return cudaGetLastError();
    }
}
