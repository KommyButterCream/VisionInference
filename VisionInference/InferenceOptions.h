#pragma once


#include "InferenceTypes.h"

#include <cstddef> // for std::size_t
#include <cstdint> // for std::int32_t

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

		std::size_t executionSlotCount = 1;

		std::size_t maxBatchSize = 1;
	};

	// 호출마다 달라질 수 있는 설정
	struct InferenceOptions
	{
		float classificationThreshold = 0.0f;
	};
}
