#pragma once

#include "InferenceRequest.h"

#include <condition_variable> // for std::condition_variable
#include <cstddef> // for std::size_t
#include <memory> // for std::shared_ptr, std::unique_ptr
#include <mutex> // for std::mutex
#include <optional> // for std::optional
#include <vector> // for std::vector

namespace VisionInference::Detail
{
	struct ResultData;

	class RequestQueue final
	{
	public:
		// 생성 실패는 nullptr로 반환한다. 호출자는 ResourcePreparationFailed로 처리한다.
		[[nodiscard]] static std::unique_ptr<RequestQueue> Create(std::size_t capacity) noexcept;

		// 성공할 때만 이동한다. 거절하면 호출자의 요청을 유지한다.
		[[nodiscard]] Status TryPush(InferenceRequest&& request);

		// 단일 worker 전용. 접수 중단 후 큐가 비면 nullopt를 반환한다.
		[[nodiscard]] std::optional<InferenceRequest> WaitPop();

		[[nodiscard]] bool Finish(
			InferenceRequest& request,
			Status status,
			std::shared_ptr<const ResultData> data = {});

		void StopAccepting();

		[[nodiscard]] Status CheckAdmission();

	private:
		explicit RequestQueue(std::size_t capacity);

		std::mutex m_mutex;
		std::condition_variable m_ready;

		std::vector<InferenceRequest> m_ring;

		std::size_t m_head = 0;
		std::size_t m_tail = 0;

		std::size_t m_queued = 0; // 버퍼에서 기다리는 요청 수
		std::size_t m_pending = 0; // 대기 + 전처리 + 추론 + 후처리 중인 요청 수

		std::shared_ptr<RequestState> m_running;

		bool m_accepting = true;
	};
}
