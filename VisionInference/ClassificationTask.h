#pragma once

#include "InferenceInterface.h"

#include <cstddef> // for std::size_t
#include <span> // for std::span

namespace VisionInference::Detail
{
    class ClassificationTask final : public InferenceInterface
    {
    public:
        [[nodiscard]] Status Configure(
            std::span<const TensorBuffer> inputs,
            std::span<const TensorBuffer> outputs,
            const ModelOptions& options) noexcept override;

    private:
        int m_targetSize = 0;
        std::size_t m_inputElementCount = 0;
        std::size_t m_classCount = 0;
    };
}