#pragma once
#include "ResultData.h"
#include <cstddef> // for std::size_t
#include <memory> // for std::shared_ptr, std::unique_ptr, std::enable_shared_from_this
#include <mutex> // for std::mutex
#include <vector> // for std::vector
namespace VisionInference::Detail
{
    class ResultDataPool final : public std::enable_shared_from_this<ResultDataPool>
    {
    public:
        [[nodiscard]] static std::shared_ptr<ResultDataPool> Create(
            std::size_t classCount, std::size_t budgetBytes) noexcept;
        [[nodiscard]] std::shared_ptr<ResultData> Acquire();
    private:
        ResultDataPool(std::size_t capacity, std::size_t classCount, std::size_t budgetBytes);
        void Release(std::size_t index) noexcept;
        std::mutex m_mutex;
        std::unique_ptr<ResultData[]> m_results;
        std::vector<std::size_t> m_freeIndices;
    };
}
