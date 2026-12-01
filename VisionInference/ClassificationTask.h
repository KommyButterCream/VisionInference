#pragma once

#include <opencv2/core/mat.hpp> // for cv::Mat

#include "InferenceInterface.h"

#include <cstddef> // for std::size_t
#include <span> // for std::span
#include <vector> // for std::vector

namespace VisionInference::Detail
{
    class ClassificationTask final : public InferenceInterface
    {
    public:
        [[nodiscard]] Status Configure(
            std::span<const TensorBuffer> inputs,
            std::span<const TensorBuffer> outputs,
            const ModelOptions& options) noexcept override;

        [[nodiscard]] Status Preprocess(
            const cv::Mat& image,
            std::span<TensorBuffer> inputs) const noexcept override;

        [[nodiscard]] Status ValidateOptions(
            const InferenceOptions& options) const noexcept override;

        [[nodiscard]] Status Postprocess(
            std::span<const TensorBuffer> outputs,
            const InferenceOptions& options,
            std::vector<ClassificationScore>& result) const noexcept override;

    private:
        int m_targetSize = 0;
        std::size_t m_inputElementCount = 0;
        std::size_t m_classCount = 0;
    };
}