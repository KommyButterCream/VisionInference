#include "RequestQueue.h"
#include "RequestState.h"

#include <cstddef> // for std::size_t
#include <memory> // for std::shared_ptr, std::unique_ptr
#include <mutex> // for std::lock_guard, std::unique_lock
#include <optional> // for std::optional, std::nullopt
#include <stdexcept> // for std::logic_error
#include <utility> // for std::move

namespace VisionInference::Detail
{
	std::unique_ptr<RequestQueue> RequestQueue::Create(std::size_t capacity) noexcept
	{
		if (capacity == 0)
		{
			return {};
		}

		try
		{
			// make_unique 내부에서는 private 생성자에 접근할 수 없다.
			return std::unique_ptr<RequestQueue>(new RequestQueue(capacity));
		}
		catch (...)
		{
			return {};
		}
	}

	RequestQueue::RequestQueue(std::size_t capacity)
		: m_ring(capacity)
	{
	}

	Status RequestQueue::TryPush(InferenceRequest&& request)
	{
		{
			std::lock_guard<std::mutex> lock{ m_mutex };

			if (!m_accepting)
			{
				return Status::QueueStopped;
			}

			// SetInput 검증과 새 완료 상태 준비를 끝낸 요청만 받는다.
			if (!request.state || !request.result || !request.data)
			{
				return Status::InvalidArgument;
			}

			if (m_pending >= m_ring.size())
			{
				return Status::QueueFull;
			}

			m_ring[m_tail] = std::move(request);

			request = {};

			++m_tail;
			if (m_tail == m_ring.size())
			{
				m_tail = 0;
			}

			++m_queued;
			++m_pending;
		}

		m_ready.notify_one();

		return Status::Ok;
	}

	std::optional<InferenceRequest> RequestQueue::WaitPop()
	{
		std::unique_lock<std::mutex> lock{ m_mutex };

		// 현재 요청을 완료하기 전에 다음 요청으로 덮어쓰지 않는다.
		if (m_running)
		{
			throw std::logic_error(
				"Finish the current request before dequeuing.");
		}

		m_ready.wait(
			lock,
			[this]
			{
				return !m_accepting || m_queued > 0;
			});

		if (m_queued == 0)
		{
			return std::nullopt;
		}

		InferenceRequest request = std::move(m_ring[m_head]);
		m_ring[m_head] = {};

		++m_head;
		if (m_head == m_ring.size())
		{
			m_head = 0;
		}

		--m_queued;

		m_running = request.state;

		return request;
	}

	bool RequestQueue::Finish(
		InferenceRequest& request,
		Status status,
		std::shared_ptr<const ResultData> data)
	{
		std::lock_guard<std::mutex> lock(m_mutex);

		if (!m_running || request.state != m_running)
		{
			return false;
		}

		auto state = m_running;

		request = {};

		const bool completed = state->Complete(status, std::move(data));

		m_running.reset();
		--m_pending;

		return completed;
	}

	void RequestQueue::StopAccepting()
	{
		{
			std::lock_guard<std::mutex> lock(m_mutex);
			m_accepting = false;
		}
		m_ready.notify_all();
	}

	Status RequestQueue::CheckAdmission()
	{
		std::lock_guard<std::mutex> lock(m_mutex);

		if (!m_accepting)
		{
			return Status::QueueStopped;
		}

		if (m_pending >= m_ring.size())
		{
			return Status::QueueFull;
		}

		return Status::Ok;
	}
}
