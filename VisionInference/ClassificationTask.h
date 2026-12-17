#pragma once

#include <opencv2/core/mat.hpp> // for cv::Mat
#include <opencv2/core/types.hpp> // for cv::Size, cv::Point
#include <cuda_runtime_api.h> // for cudaStream_t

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

        [[nodiscard]] std::size_t ResultCapacity() const noexcept override;

        [[nodiscard]] Status Preprocess(
            const cv::Mat& image,
            std::span<TensorBuffer> inputs,
            std::size_t imageIndex) const noexcept override;

        [[nodiscard]] Status PreprocessGpu(
            const unsigned char* source,
            std::size_t sourceStrideBytes,
            int sourceWidth,
            int sourceHeight,
            std::span<TensorBuffer> inputs,
            cudaStream_t stream,
            std::size_t imageIndex) const noexcept override;

        [[nodiscard]] Status ValidateOptions(
            const InferenceOptions& options) const noexcept override;

        [[nodiscard]] Status Postprocess(
            std::span<const TensorBuffer> outputs,
            cv::Size sourceSize,
            const InferenceOptions& options,
            TaskResult& taskResult,
            std::size_t imageIndex) const noexcept override;

    private:
        // CPU, GPU가 같은 resize 크기와 crop 좌표를 사용
        [[nodiscard]] bool CalculateResizeAndCrop(
            int sourceWidth,
            int sourceHeight,
            cv::Size& resizedSize,
            cv::Point& cropOrigin) const noexcept;

    private:
        int m_targetSize = 0;
        std::size_t m_inputElementCount = 0;
        std::size_t m_classCount = 0;
    };
}
