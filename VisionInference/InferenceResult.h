#pragma once

#include "VisionInference.h" // for VI_ClassScore
#include "Export.h"
#include "InferenceTypes.h"

#include <cstddef> // for std::size_t
#include <cstdint> // for std::int32_t
#include <memory> // for std::shared_ptr
#include <span> // for std::span
#include <vector> // for std::vector


namespace VisionInference
{
	namespace Detail
	{
		struct ResultData;
		struct RequestState;
		class InferenceModelImpl;
	}

	struct ClassificationScore
	{
		std::int32_t classId = -1;
		float score = 0.0f;
	};

	class RequestToken;

	class InferenceResult final
	{
	public:
		VI_API InferenceResult() noexcept;
		VI_API ~InferenceResult() noexcept;

		VI_API InferenceResult(const InferenceResult& other) noexcept;
		VI_API InferenceResult& operator=(const InferenceResult& other) noexcept;

		VI_API InferenceResult(InferenceResult&& other) noexcept;
		VI_API InferenceResult& operator=(InferenceResult&& other) noexcept;

	public:
		[[nodiscard]] VI_API VisionInference::Status GetStatus() const noexcept;

		[[nodiscard]] VI_API std::size_t BatchSize() const noexcept;

		[[nodiscard]] VI_API std::span<const ClassificationScore> Classification(std::size_t imageIndex = 0) const noexcept;

	private:
		friend class RequestToken;
		friend struct Detail::RequestState;
		friend class Detail::InferenceModelImpl;

		VisionInference::Status m_status = VisionInference::Status::InvalidArgument;

		std::shared_ptr<const Detail::ResultData> m_data;
	};
}
using ClassificationScore = VI_ClassScore;

struct ClassificationResult
{
	std::vector<ClassificationScore> scores;
};

class ResultBuilder
{
public:
	void Reset() noexcept
	{
		m_classification.clear();
	}

	void AddClassificationResult(std::span<const ClassificationScore> scores)
	{
		ClassificationResult result;
		result.scores.assign(scores.begin(), scores.end());
		m_classification.push_back(result);
	}

	std::span<const ClassificationResult> Classification() const noexcept
	{
		return m_classification;
	}

private:
	std::vector<ClassificationResult> m_classification;
};
