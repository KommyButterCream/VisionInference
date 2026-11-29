#pragma once

#include "InferenceResult.h"
#include "InferenceTypes.h"

#include <chrono> // for std::chrono::milliseconds
#include <condition_variable> // for std::condition_variable
#include <memory> // for std::shared_ptr
#include <mutex> // for std::mutex

namespace VisionInference::Detail
{
	struct RequestState final
	{
	public:
		[[nodiscard]] bool Complete(VisionInference::Status status, std::shared_ptr<const ResultData> data = {});

		[[nodiscard]] WaitStatus WaitFor(std::chrono::milliseconds timeout);

		[[nodiscard]] InferenceResult GetResult();

	private:
		std::mutex m_mutex;
		std::condition_variable m_condition;

		bool m_completed = false;
		InferenceResult m_result;
	};
}
