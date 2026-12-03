#include "InferenceResult.h"
#include "InferenceRequest.h"

#include <cstddef> // for std::size_t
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

		return 1;
	}

	std::span<const ClassificationScore> InferenceResult::Classification(std::size_t imageIndex) const noexcept
	{
		if (m_status != Status::Ok || !m_request || imageIndex != 0)
		{
			return {};
		}

		if (!std::holds_alternative<ClassificationOptions>(m_request->options))
		{
			return {};
		}

		return std::span<const ClassificationScore>{ m_request->result.classification };
	}

	std::span<const DetectionBox> InferenceResult::Detection(std::size_t imageIndex) const noexcept
	{
		if (m_status != Status::Ok || !m_request || imageIndex != 0)
		{
			return {};
		}

		if (!std::holds_alternative<DetectionOptions>(m_request->options))
		{
			return {};
		}

		return std::span<const DetectionBox>{ m_request->result.detection };
	}
}
