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

		// SEG 클래스 맵에 사용할 클래스 수. SEG에서는 1~255를 지정한다.
		// CLS/OBJ에서는 사용하지 않는다.
		std::int32_t segmentationClassCount = 0;

		// SEG 이미지 한 장이 반환할 클래스 맵의 최대 픽셀 수.
		// SEG에서는 반드시 지정하며, 모델 입력 크기와는 별개다.
		std::size_t segmentationMaxPixels = 0;

		ProcessingBackend preprocessBackend = ProcessingBackend::Cpu;
		ProcessingBackend postprocessBackend = ProcessingBackend::Cpu;

		HostMemoryMode hostMemoryMode = HostMemoryMode::Pageable;
		
		// Open 시 결정하며, TensorRT 추론 구간에 CUDA Graph를 사용한다.
		bool useCudaGraph = false;

		// 대기 중과 실행 중 요청을 합친 최대 개수
		std::size_t maxPendingRequests = 8;

		// 완료 후 보관 중인 요청까지 포함한 전체 슬롯 개수
		// 0 이면 maxPendingRequests와 같은 값으로 설정
		std::size_t requestCapacity = 0;

		// 풀에서 사전 준비할 결과 배열의 데이터 용량 예산
		// 0이면 모델 정보와 요청 슬롯 개수로 계산
		std::size_t resultBufferBudgetBytes = 0;

		// Dynamic은 1~maxBatchSize, Fixed는 정확히 maxBatchSize장만 접수한다.
		std::size_t maxBatchSize = 1;

		// CUDA Graph는 실행 크기가 하나일 때만 사용할 수 있다.
		BatchMode batchMode = BatchMode::Dynamic;

		// OverlapUpload는 GPU 전처리에서 다음 요청의 원본 복사를 미리 등록한다.
		// OverlapTransfer는 SEG의 CUDA 전후처리와 Pinned 메모리를 요구한다.
		PipelineMode pipelineMode = PipelineMode::Sequential;

		[[nodiscard]] bool UsesInputStream() const noexcept
		{
			return pipelineMode == PipelineMode::OverlapUpload || UsesOutputStream();
		}

		[[nodiscard]] bool UsesOutputStream() const noexcept
		{
			return pipelineMode == PipelineMode::OverlapTransfer;
		}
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

	struct SegmentationOptions
	{
		float scoreThreshold = 0.25f;
		float maskThreshold = 0.5f;
		std::size_t maxInstances = 0;
	};

	using InferenceOptions = std::variant<ClassificationOptions, DetectionOptions, SegmentationOptions>;
}
