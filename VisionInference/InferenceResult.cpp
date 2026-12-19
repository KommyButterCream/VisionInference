#include "InferenceResult.h"

#include "InferenceRequest.h"

#include <cstddef> // for std::size_t
#include <cstdint> // for std::uint8_t
#include <limits> // for std::numeric_limits
#include <span> // for std::span
#include <utility> // for std::exchange, std::move
#include <variant> // for std::holds_alternative

namespace VisionInference
{
	InferenceResult::InferenceResult() noexcept = default;
	InferenceResult::~InferenceResult() noexcept = default;

	InferenceResult::InferenceResult(const InferenceResult& other) noexcept = default;
	InferenceResult& InferenceResult::operator=(const InferenceResult& other) noexcept = default;

	InferenceResult::InferenceResult(InferenceResult&& other) noexcept
	    : m_status(std::exchange(other.m_status, Status::InvalidArgument))
	    , m_request(std::move(other.m_request))
	{
	}

	InferenceResult& InferenceResult::operator=(InferenceResult&& other) noexcept
	{
		if (this != &other)
		{
			m_status = std::exchange(other.m_status, Status::InvalidArgument);

			m_request = std::move(other.m_request);
		}

		return *this;
	}

	Status InferenceResult::GetStatus() const noexcept
	{
		return m_status;
	}

	std::size_t InferenceResult::BatchSize() const noexcept
	{
		if (m_status != Status::Ok || !m_request)
		{
			return 0;
		}

		return m_request->m_batchSize;
	}

	std::span<const ClassificationScore> InferenceResult::Classification(std::size_t imageIndex) const noexcept
	{
		if (imageIndex >= BatchSize())
		{
			return {};
		}

		if (!std::holds_alternative<ClassificationOptions>(m_request->m_options))
		{
			return {};
		}

		return std::span<const ClassificationScore>{ m_request->m_results[imageIndex].m_classification };
	}

	std::span<const DetectionBox> InferenceResult::Detection(std::size_t imageIndex) const noexcept
	{
		if (imageIndex >= BatchSize())
		{
			return {};
		}

		if (!std::holds_alternative<DetectionOptions>(m_request->m_options))
		{
			return {};
		}

		return std::span<const DetectionBox>{ m_request->m_results[imageIndex].m_detection };
	}

	SegmentationMap InferenceResult::Segmentation(std::size_t imageIndex) const noexcept
	{
		if (imageIndex >= BatchSize())
		{
			return {};
		}

		if (!std::holds_alternative<SegmentationOptions>(m_request->m_options))
		{
			return {};
		}

		const auto& result = m_request->m_results[imageIndex];

		if (result.m_segmentationWidth <= 0 || result.m_segmentationHeight <= 0)
		{
			return {};
		}

		const auto width = static_cast<std::size_t>(result.m_segmentationWidth);
		const auto height = static_cast<std::size_t>(result.m_segmentationHeight);

		constexpr std::size_t maxSize = (std::numeric_limits<std::size_t>::max)();

		if (width > maxSize / height)
		{
			return {};
		}

		const std::size_t pixelCount = width * height;

		if (result.m_segmentation.size() != pixelCount)
		{
			return {};
		}

		SegmentationMap map;
		map.width = result.m_segmentationWidth;
		map.height = result.m_segmentationHeight;
		map.strideBytes = width;
		map.pixels = std::span<const std::uint8_t>{ result.m_segmentation };

		return map;
	}
}
