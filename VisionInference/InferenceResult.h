#pragma once

#include "Export.h"
#include "InferenceTypes.h"

#include <cstddef> // for std::size_t
#include <cstdint> // for std::int32_t
#include <memory> // for std::shared_ptr
#include <span> // for std::span
#include <vector> // for std::vector

namespace VisionInference
{
    namespace Detail
    {
        struct InferenceRequest;
    }

    class RequestToken;

    struct ClassificationScore
    {
        std::int32_t classId = -1;
        float score = 0.0f;
    };

    struct DetectionBox
    {
        std::int32_t classId = -1;
        float score = 0.0f;

        float left = 0.0f;
        float top = 0.0f;
        float right = 0.0f;
        float bottom = 0.0f;
    };

    namespace Detail
    {
        struct TaskResult
        {
            std::vector<ClassificationScore> classification;
            std::vector<DetectionBox> detection;

            void Clear() noexcept
            {
                classification.clear();
                detection.clear();
            }
        };
    }

    class InferenceResult final
    {
    public:
        VI_API InferenceResult() noexcept;
        VI_API ~InferenceResult() noexcept;

        VI_API InferenceResult(const InferenceResult& other) noexcept;
        VI_API InferenceResult& operator=(const InferenceResult& other) noexcept;

        VI_API InferenceResult(InferenceResult&& other) noexcept;
        VI_API InferenceResult& operator=(InferenceResult&& other) noexcept;

    public:
        [[nodiscard]] VI_API Status GetStatus() const noexcept;
        [[nodiscard]] VI_API std::size_t BatchSize() const noexcept;
       
        [[nodiscard]] VI_API std::span<const ClassificationScore> Classification(std::size_t imageIndex = 0) const noexcept;
        [[nodiscard]] VI_API std::span<const DetectionBox> Detection(std::size_t imageIndex = 0) const noexcept;

    private:
        friend class RequestToken;

        Status m_status = Status::InvalidArgument;

        std::shared_ptr<const Detail::InferenceRequest> m_request;
    };
}
