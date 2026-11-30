#include "ResultDataPool.h"
#include <cstddef> // for std::size_t
#include <limits> // for std::numeric_limits
#include <memory> // for std::shared_ptr, std::make_unique
#include <mutex> // for std::lock_guard
#include <stdexcept> // for std::length_error
#include <utility> // for std::move
namespace VisionInference::Detail
{
    std::shared_ptr<ResultDataPool> ResultDataPool::Create(
        std::size_t classCount, std::size_t budgetBytes) noexcept
    {
        constexpr auto maxSize = (std::numeric_limits<std::size_t>::max)();
        if (classCount == 0 || classCount > maxSize / sizeof(ClassificationScore)) return {};
        const auto capacity = budgetBytes / (classCount * sizeof(ClassificationScore));
        if (capacity == 0) return {};
        try
        {
            return std::shared_ptr<ResultDataPool>(new ResultDataPool(capacity, classCount, budgetBytes));
        }
        catch (...) { return {}; }
    }
    ResultDataPool::ResultDataPool(std::size_t capacity, std::size_t classCount, std::size_t budgetBytes)
        : m_results(std::make_unique<ResultData[]>(capacity)), m_freeIndices(capacity)
    {
        for (std::size_t index = 0; index < capacity; ++index)
        {
            m_results[index].classification.resize(1);
            auto& scores = m_results[index].classification[0];
            scores.reserve(classCount);
            // reserve가 실제 확보한 용량도 예산 안에 있어야 한다.
            if (scores.capacity() > budgetBytes / sizeof(ClassificationScore))
                throw std::length_error("Result storage exceeds budget.");
            budgetBytes -= scores.capacity() * sizeof(ClassificationScore);
            m_freeIndices[index] = capacity - 1 - index;
        }
    }
    std::shared_ptr<ResultData> ResultDataPool::Acquire()
    {
        auto owner = shared_from_this();
        std::size_t index;
        {
            std::lock_guard<std::mutex> lock(m_mutex);
            if (m_freeIndices.empty()) return {};
            index = m_freeIndices.back();
            m_freeIndices.pop_back();
        }
        // 관리 메모리 할당 실패 시에도 deleter가 슬롯을 반환한다.
        return std::shared_ptr<ResultData>(&m_results[index],
            [owner = std::move(owner), index](ResultData*) noexcept { owner->Release(index); });
    }
    void ResultDataPool::Release(std::size_t index) noexcept
    {
        m_results[index].Reset();
        std::lock_guard<std::mutex> lock(m_mutex);
        m_freeIndices.push_back(index);
    }
}
