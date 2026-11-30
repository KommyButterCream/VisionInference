#include "RequestState.h"

#include <chrono> // for std::chrono::milliseconds
#include <memory> // for std::shared_ptr
#include <mutex> // for std::lock_guard, std::unique_lock
#include <utility> // for std::move

namespace VisionInference::Detail
{
	bool RequestState::Complete(VisionInference::Status status, std::shared_ptr<const ResultData> data)
	{
		// 성공 결과에는 저장소가 반드시 있어야 한다.
		if (status == VisionInference::Status::Ok && !data)
		{
			status = VisionInference::Status::InternalError;
		}

		{
			std::lock_guard<std::mutex> lock{ m_mutex };

			if (m_completed)
			{
				return false;
			}

			m_result.m_status = status;

			// 실패한 요청의 미완성 데이터는 외부에 공개하지 않는다.
			if (status == VisionInference::Status::Ok)
			{
				m_result.m_data = std::move(data);
			}

			m_completed = true;
		}

		m_condition.notify_all();

		return true;
	}

	WaitStatus RequestState::WaitFor(std::chrono::milliseconds timeout)
	{
		std::unique_lock<std::mutex> lock(m_mutex);

		if (m_completed)
		{
			return WaitStatus::Ready;
		}

		if (timeout <= std::chrono::milliseconds::zero())
		{
			return WaitStatus::Timeout;
		}

		const bool completed = m_condition.wait_for(
			lock,
			timeout,
			[this]
			{
				return m_completed;
			});

		return completed ? WaitStatus::Ready : WaitStatus::Timeout;
	}

	InferenceResult RequestState::GetResult()
	{
		std::unique_lock<std::mutex> lock(m_mutex);

		m_condition.wait(
			lock,
			[this]
			{
				return m_completed;
			});

		return m_result;
	}

	void RequestState::ResetForReuse() noexcept
	{
		m_result = {};
		m_completed = false;
	}
}