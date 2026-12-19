#pragma once

#include "InferenceTypes.h"
#include "InferenceOptions.h"
#include "InferenceResult.h"

#include <opencv2/core/mat.hpp> // for cv::Mat

#include <chrono>             // for std::chrono::milliseconds
#include <condition_variable> // for std::condition_variable
#include <cstddef>            // for std::size_t
#include <cstdint>            // for std::int32_t, std::uint8_t
#include <mutex>              // for std::mutex
#include <span>               // for std::span
#include <vector>             // for std::vector

namespace VisionInference::Detail
{
	struct TaskResult
	{
		// Classification
		std::vector<ClassificationScore> m_classification;

		// ObjectDetection
		std::vector<DetectionBox> m_detection;

		// Segmentation
		std::vector<std::uint8_t> m_segmentation; // 최종 클래스 맵 메모리 소유
		std::int32_t m_segmentationError = 0;     // 기존 일반 메모리 오류 상태
		std::uint8_t* m_registeredMap = nullptr;  // CUDA에 등록한 원본 메모리 주소 보관
		std::int32_t* m_pinnedError = nullptr;    // 	Pinned 메모리 오류 상태 주소
		std::int32_t m_segmentationWidth = 0;
		std::int32_t m_segmentationHeight = 0;

		[[nodiscard]] std::int32_t& SegmentationError() noexcept
		{
			return m_pinnedError ? *m_pinnedError : m_segmentationError;
		}

		void Clear() noexcept
		{
			m_classification.clear();
			m_detection.clear();

			m_segmentation.clear();
			SegmentationError() = 0;
			m_segmentationWidth = 0;
			m_segmentationHeight = 0;
		}
	};

	class InferenceSessionImpl;

	struct InferenceRequest final
	{
	public:
		InferenceRequest() = default;
		~InferenceRequest() = default;

		InferenceRequest(const InferenceRequest&) = delete;
		InferenceRequest& operator=(const InferenceRequest&) = delete;

		InferenceRequest(InferenceRequest&&) = delete;
		InferenceRequest& operator=(InferenceRequest&&) = delete;

	public:
		// 접수 전에 호출, 픽셀을 복사하지 않고 참조만 하고 옵션은 값으로 보관
		[[nodiscard]] Status SetInput(
			std::span<const cv::Mat> sources,
			const InferenceOptions& requestOptions) noexcept;

		[[nodiscard]] Status Wait() const;

		[[nodiscard]] WaitStatus WaitFor(std::chrono::milliseconds timeout) const;

		void Reset() noexcept;

		[[nodiscard]] std::span<const cv::Mat> Images() const noexcept
		{
			return { m_images.data(), m_batchSize };
		}

		[[nodiscard]] std::span<TaskResult> Results() noexcept
		{
			return { m_results.data(), m_batchSize };
		}

		// 풀에서 최대 Batch 크기만큼 준비하고 실제 사용 개수만 별도로 관리한다.
		std::vector<cv::Mat> m_images;

		InferenceOptions m_options;

		std::vector<TaskResult> m_results;
		std::size_t m_batchSize = 0;

		// SEG 이미지 한 장에 허용되는 최대 픽셀 수
		std::size_t m_segmentationPixelLimit = 0;

	private:
		friend class InferenceSessionImpl;

		mutable std::mutex m_mutex;
		mutable std::condition_variable m_completed;

		bool m_ready = false;
		Status m_status = Status::InvalidArgument;
	};
}
