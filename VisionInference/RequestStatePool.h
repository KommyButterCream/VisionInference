#pragma once

#include "RequestState.h"

#include <cstddef> // for std::size_t
#include <memory> // for std::shared_ptr, std::unique_ptr, std::enable_shared_from_this
#include <mutex> // for std::mutex
#include <vector> // for std::vector

namespace VisionInference::Detail
{
	class RequestStatePool final : public std::enable_shared_from_this<RequestStatePool>
	{
	public:
		[[nodiscard]] static std::shared_ptr<RequestStatePool> Create(std::size_t capacity) noexcept;

		[[nodiscard]] std::shared_ptr<RequestState> Acquire();

	private:
		explicit RequestStatePool(std::size_t capacity);

		void Release(std::size_t index) noexcept;

	private:
		std::mutex m_mutex;

		std::unique_ptr<RequestState[]> m_states;

		std::vector<std::size_t> m_freeIndices;
	};
}