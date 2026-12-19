#pragma once

#include "InferenceInterface.h"
#include <opencv2/core/types.hpp> // for cv::Size

#include <cstddef> // for std::size_t
#include <span> // for std::span

namespace VisionInference::Detail
{
    class DetectionTask final : public InferenceInterface
    {
    public:
        [[nodiscard]] Status Configure(
            std::span<const TensorBuffer> inputs,
            std::span<const TensorBuffer> outputs,
            const ModelOptions& options) noexcept override;

        [[nodiscard]] std::size_t ResultCapacity() const noexcept override;

        [[nodiscard]] Status ValidateOptions(
            const InferenceOptions& options) const noexcept override;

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

        [[nodiscard]] Status Postprocess(
            std::span<const TensorBuffer> outputs,
            cv::Size sourceSize,
            const InferenceOptions& options,
            TaskResult& result,
            std::size_t imageIndex) const noexcept override;

        [[nodiscard]] Status PostprocessGpu(
            std::span<TensorBuffer> outputs,
            cv::Size sourceSize,
            const InferenceOptions& options,
            cudaStream_t stream,
            std::size_t imageIndex,
            OutputSlot&) const noexcept override;

    private:
        struct LetterboxInfo
        {
            int resizedWidth = 0;
            int resizedHeight = 0;

            int padLeft = 0;
            int padTop = 0;

            // 원본 좌표를 모델 입력 좌표로 변환할 때 사용하는 비율
            double scaleX = 0.0;
            double scaleY = 0.0;
        };

        [[nodiscard]] bool CalculateLetterbox(
            int sourceWidth,
            int sourceHeight,
            LetterboxInfo& info) const noexcept;

    private:
        // Open 시 결정된 후처리 경로에 따라 출력 해석 방법을 구분한다.
        ProcessingBackend m_postprocessBackend = ProcessingBackend::Cpu;

        int m_targetWidth = 0;
        int m_targetHeight = 0;

        std::size_t m_inputElementCount = 0;
        std::size_t m_outputElementCount = 0;
        std::size_t m_candidateCount = 0;
    };
}
