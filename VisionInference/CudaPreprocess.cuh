#pragma once

#include <cuda_runtime_api.h> // for cudaError_t, cudaStream_t

#include <cstddef> // for std::size_t

namespace VisionInference::Detail
{
	// source와 destination은 device 메모리
	[[nodiscard]] cudaError_t LaunchClassificationPreprocess(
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
	    cudaStream_t stream) noexcept;

	// source와 destination은 device 메모리
	// resize와 padding을 적용한 RGB NCHW 텐서를 생성한다.
	[[nodiscard]] cudaError_t LaunchDetectionPreprocess(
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
	    cudaStream_t stream) noexcept;
}
