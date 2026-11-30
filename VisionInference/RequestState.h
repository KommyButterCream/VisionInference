#pragma once

#include "InferenceResult.h"
#include "InferenceTypes.h"

#include <chrono> // for std::chrono::milliseconds
#include <condition_variable> // for std::condition_variable
#include <memory> // for std::shared_ptr
#include <mutex> // for std::mutex

namespace VisionInference::Detail
{
	class RequestStatePool;

	struct RequestState final
	{
	public:
		[[nodiscard]] bool Complete(VisionInference::Status status, std::shared_ptr<const ResultData> data = {});

		[[nodiscard]] WaitStatus WaitFor(std::chrono::milliseconds timeout);

		[[nodiscard]] InferenceResult GetResult();

	private:
		friend class RequestStatePool;

		// 마지막 공유 참조가 해제된 뒤 풀에서만 호출한다.
		void ResetForReuse() noexcept;

	private:
		std::mutex m_mutex;
		std::condition_variable m_condition;

		bool m_completed = false;
		InferenceResult m_result;
	};
}
