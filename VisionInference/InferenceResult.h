#pragma once

#include "Export.h"
#include "InferenceTypes.h"

#include <cstddef> // for std::size_t
#include <cstdint> // for std::int32_t
#include <memory> // for std::shared_ptr
#include <span> // for std::span

namespace VisionInference
{
	namespace Detail
	{
		struct ResultData;
		struct RequestState;
		class InferenceSessionImpl;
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
		friend class Detail::InferenceSessionImpl;

		VisionInference::Status m_status = VisionInference::Status::InvalidArgument;

		std::shared_ptr<const Detail::ResultData> m_data;
	};
}