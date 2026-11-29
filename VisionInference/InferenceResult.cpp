#include "InferenceResult.h"
#include "ResultData.h"

#include <cstddef> // for std::size_t
#include <span> // for std::span
#include <utility> // for std::exchange, std::move

namespace VisionInference
{
    InferenceResult::InferenceResult() noexcept = default;
    InferenceResult::~InferenceResult() noexcept = default;

    InferenceResult::InferenceResult(const InferenceResult& other) noexcept = default;
    InferenceResult& InferenceResult::operator=(const InferenceResult& other) noexcept = default;

    InferenceResult::InferenceResult(InferenceResult&& other) noexcept
        : m_status(std::exchange(other.m_status, VisionInference::Status::InvalidArgument))
        , m_data(std::move(other.m_data))
    {
    }

    InferenceResult& InferenceResult::operator=(InferenceResult&& other) noexcept
    {
        if (this == &other)
        {
            return *this;
        }

        m_status = std::exchange(other.m_status, VisionInference::Status::InvalidArgument);

        m_data = std::move(other.m_data);

        return *this;
    }

    VisionInference::Status InferenceResult::GetStatus() const noexcept
    {
        return m_status;
    }

    std::size_t InferenceResult::BatchSize() const noexcept
    {
        // 실패 결과와 기본 생성된 객체에는 조회할 데이터가 없다.
        if (m_status != VisionInference::Status::Ok || !m_data)
        {
            return 0;
        }

        return m_data->classification.size();
    }

    std::span<const ClassificationScore> InferenceResult::Classification(std::size_t imageIndex) const noexcept
    {
        if (m_status != VisionInference::Status::Ok || !m_data)
        {
            return {};
        }

        if (imageIndex >= m_data->classification.size())
        {
            return {};
        }

        const auto& scores = m_data->classification[imageIndex];

        return std::span<const ClassificationScore>(scores.data(), scores.size());
    }
}