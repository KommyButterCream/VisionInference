#pragma once


#include "InferenceTypes.h"

#include <cstddef> // for std::size_t
#include <cstdint> // for std::int32_t
#include <variant> // for std::variant

namespace VisionInference
{
	// Open 이후 유지되는 설정
	struct ModelOptions
	{
		std::int32_t deviceId = 0;

		TaskKind taskKind = TaskKind::Classification;

		ProcessingBackend preprocessBackend = ProcessingBackend::Cpu;
		ProcessingBackend postprocessBackend = ProcessingBackend::Cpu;

		HostMemoryMode hostMemoryMode = HostMemoryMode::Pageable;

		// 대기·준비·실행·후처리 중인 요청을 합산한다.
		// 0은 미설정이며, 새 Open에서는 오류로 처리한다.
		std::size_t maxPendingRequests = 0;

		// 완료 후 보관 중인 토큰까지 포함한 상태 저장소 개수다.
		// 0이면 maxPendingRequests와 같은 크기로 생성한다.
		std::size_t requestStateCapacity = 0;

		// 결과 후보 배열에 사용할 메모리 예산이다.
		// 0이면 상태 풀 용량 × 이미지당 최대 결과 크기로 계산한다.
		// 객체 자체와 shared_ptr 관리 메모리는 포함하지 않는다.
		std::size_t resultBufferBudgetBytes = 0;

		std::size_t executionSlotCount = 1;

		std::size_t maxBatchSize = 1;
	};

	// 호출마다 달라지는 분류 조건이다.
	struct ClassificationOptions
	{
		float threshold = 0.0f;
	};

	// 실제 검출·분할 조건은 해당 Task 구현 전에 확정한다.
	struct DetectionOptions
	{

	};

	struct SegmentationOptions
	{

	};

	using InferenceOptions = std::variant<ClassificationOptions, DetectionOptions, SegmentationOptions>;
}
