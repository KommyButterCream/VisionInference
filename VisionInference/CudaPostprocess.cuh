#pragma once

#include <cuda_runtime_api.h> // for cudaError_t, cudaStream_t

#include <cstddef> // for std::size_t

namespace VisionInference::Detail
{
	namespace DetectionOutput
	{
		// CPU 후처리와 CUDA 커널이 공유하는 출력 열 순서
		enum Column : std::size_t
		{
			Left = 0,
			Top,
			Right,
			Bottom,
			Score,
			ClassId,
			Count
		};

		// GPU 후처리가 끝난 출력에서만 사용하는 상태 표시
		inline constexpr float RejectedScore = -1.0f;
		inline constexpr float InvalidScore = -2.0f;
	}

	// device 출력 [candidateCount, 6]을 제자리에서 처리한다.
	// 정상 후보의 좌표는 원본 이미지 기준으로 변경된다.
	[[nodiscard]] cudaError_t LaunchDetectionPostprocess(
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
		cudaStream_t stream) noexcept;
}