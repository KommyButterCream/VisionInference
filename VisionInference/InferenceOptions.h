#pragma once

#include "InferenceTypes.h"

#include <cstddef> // for std::size_t
#include <cstdint> // for std::int32_t
#include <variant> // for std::variant

namespace VisionInference
{
	// 모델을 Open 할 때 결정되고, 해당 모델 사용하는 동안 유지
	struct ModelOptions
	{
		std::int32_t deviceId = 0;

		TaskKind taskKind = TaskKind::Classification;

		ProcessingBackend preprocessBackend = ProcessingBackend::Cpu;
		ProcessingBackend postprocessBackend = ProcessingBackend::Cpu;

		HostMemoryMode hostMemoryMode = HostMemoryMode::Pageable;
		
		// 대기 중과 실행 중 요청을 합친 최대 개수
		std::size_t maxPendingRequests = 8;

		// 완료 후 보관 중인 요청까지 포함한 전체 슬롯 개수
		// 0 이면 maxPendingRequests와 같은 값으로 설정
		std::size_t requestCapacity = 0;

		// 풀에서 사전 준비할 결과 배열의 데이터 용량 예산
		// 0이면 모델 정보와 요청 슬롯 개수로 계산
		std::size_t resultBufferBudgetBytes = 0;
	};

	struct ClassificationOptions
	{
		float threshold = 0.0f;
	};

	struct DetectionOptions
	{
		float threshold = 0.25f;

		float minWidth = 0.0f;
		float minHeight = 0.0f;

		std::size_t maxDetections = 0;
	};

	using InferenceOptions = std::variant<ClassificationOptions, DetectionOptions>;
}
