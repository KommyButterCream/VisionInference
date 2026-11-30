#include "RequestStatePool.h"

#include <cstddef> // for std::size_t
#include <memory> // for std::shared_ptr, std::make_unique
#include <mutex> // for std::lock_guard
#include <utility> // for std::move

namespace VisionInference::Detail
{
    std::shared_ptr<RequestStatePool> RequestStatePool::Create(std::size_t capacity) noexcept
    {
        if (capacity == 0)
        {
            return {};
        }

        try
        {
            return std::shared_ptr<RequestStatePool>(new RequestStatePool(capacity));
        }
        catch (...)
        {
            return {};
        }
    }

    RequestStatePool::RequestStatePool(std::size_t capacity)
        : m_states(std::make_unique<RequestState[]>(capacity))
        , m_freeIndices(capacity)
    {
        for (std::size_t index = 0; index < capacity; ++index)
        {
            m_freeIndices[index] = capacity - 1 - index;
        }
    }

    std::shared_ptr<RequestState> RequestStatePool::Acquire()
    {
        auto owner = shared_from_this();

        std::size_t index = 0;

        {
            std::lock_guard<std::mutex> lock{ m_mutex };

            if (m_freeIndices.empty())
            {
                return {};
            }

            index = m_freeIndices.back();
            m_freeIndices.pop_back();
        }

        return std::shared_ptr<RequestState>(
            &m_states[index],
            [owner = std::move(owner), index](RequestState*) noexcept
            {
                owner->Release(index);
            });
    }

    void RequestStatePool::Release(std::size_t index) noexcept
    {
        m_states[index].ResetForReuse();

        std::lock_guard<std::mutex> lock{ m_mutex };

        m_freeIndices.push_back(index);
    }
}
