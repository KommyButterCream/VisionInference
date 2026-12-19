#pragma once

#include <cuda_runtime_api.h> // for cudaError_t, cudaStream_t

#include <cstddef> // for std::size_t
#include <cstdint> // for std::int32_t, std::uint8_t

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

	namespace SegmentationOutput
	{
		// CPU 후처리와 CUDA 커널이 공유하는 prediction의 열 순서다.
		enum Column : std::size_t
		{
			Left = 0,
			Top,
			Right,
			Bottom,
			Score,
			ClassId,

			// 이 위치부터 모델의 maskChannels 개수만큼 계수가 이어진다.
			MaskBegin
		};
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

	// 모든 포인터는 device 메모리다.
	// error를 0으로 초기화하고 잘못된 출력이 발견되면 1로 설정한다.
	[[nodiscard]] cudaError_t LaunchSegmentationValidate(
	    const float* predictions,
	    std::size_t candidateCount,
	    std::size_t rowSize,
	    const float* prototypes,
	    std::size_t prototypeElements,
	    std::int32_t classCount,
	    std::int32_t* error,
	    cudaStream_t stream) noexcept;

	// 같은 stream에서 LaunchSegmentationValidate를 먼저 실행해야 한다.
	// candidates는 전체 후보 수만큼의 int32 저장 공간을 가진다.
	[[nodiscard]] cudaError_t LaunchSegmentationSelectCandidates(
	    const float* predictions,
	    std::size_t candidateCount,
	    std::size_t rowSize,
	    float scoreThreshold,
	    std::size_t maxInstances,
	    const std::int32_t* error,
	    std::int32_t* candidates,
	    std::int32_t* selectedCount,
	    cudaStream_t stream) noexcept;

	// 같은 stream에서 출력 검증과 후보 선택을 먼저 실행해야 한다.
	// selectedOrdinal은 정렬된 후보 목록에서 처리할 순번이다.
	// mask는 maskPixels개의 float를 저장할 device 버퍼다.
	[[nodiscard]] cudaError_t LaunchSegmentationCalculateMask(
	    const float* predictions,
	    std::size_t candidateCount,
	    std::size_t rowSize,
	    const float* prototypes,
	    std::size_t maskPixels,
	    const std::int32_t* candidates,
	    const std::int32_t* selectedCount,
	    std::size_t selectedOrdinal,
	    float* mask,
	    std::int32_t* error,
	    cudaStream_t stream) noexcept;

	// source와 destination은 서로 겹치지 않는 device float 버퍼다.
	// 선택된 후보가 없는 순번은 아무 작업도 수행하지 않는다.
	[[nodiscard]] cudaError_t LaunchSegmentationResizeMask(
	    const float* source,
	    int sourceWidth,
	    int sourceHeight,
	    float* destination,
	    int destinationWidth,
	    int destinationHeight,
	    const std::int32_t* selectedCount,
	    std::size_t selectedOrdinal,
	    std::int32_t* error,
	    cudaStream_t stream) noexcept;

	// 같은 stream에서 검증·후보 선택·마스크 계산·필요한 확대를 마친 뒤 호출한다.
	// classMap은 요청 시작 시 한 번만 0으로 초기화하고 후보 간에는 유지한다.
	[[nodiscard]] cudaError_t LaunchSegmentationMergeMask(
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
	    cudaStream_t stream) noexcept;
}
