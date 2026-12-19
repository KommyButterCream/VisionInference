#pragma once

#include "InferenceRequest.h"
#include "InferenceTypes.h"

#include <cstddef> // for std::size_t
#include <cstdint> // for std::int32_t
#include <memory> // for std::shared_ptr, std::enable_shared_from_this
#include <mutex> // for std::mutex
#include <vector> // for std::vector

namespace VisionInference::Detail
{
	class RequestPool final : public std::enable_shared_from_this<RequestPool>
	{
	public:
		~RequestPool() noexcept;

		RequestPool(const RequestPool&) = delete;
		RequestPool& operator=(const RequestPool&) = delete;

		RequestPool(RequestPool&&) = delete;
		RequestPool& operator=(RequestPool&&) = delete;

	public:
		[[nodiscard]] static std::shared_ptr<RequestPool> Create(
		    std::size_t capacity,
		    TaskKind taskKind,
		    std::size_t resultCapacity,
		    std::size_t maxBatchSize,
		    std::size_t resultBufferBudgetBytes,
		    bool pinSegmentation = false) noexcept;

		[[nodiscard]] std::shared_ptr<InferenceRequest> Acquire();

		[[nodiscard]] std::size_t Capacity() const noexcept
		{
			return m_requests.size();
		}

	private:
		explicit RequestPool(std::size_t capacity);

		void Release(std::size_t index) noexcept;

		std::int32_t* m_pinnedErrors = nullptr;
		std::vector<InferenceRequest> m_requests;
		std::vector<std::size_t> m_freeIndices;
		std::mutex m_mutex;
	};
}
