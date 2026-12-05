#pragma once

#include "InferenceInterface.h"

#include <opencv2/core/mat.hpp> // for cv::Mat
#include <opencv2/core/types.hpp> // for cv::Size
#include <cuda_runtime_api.h> // for cudaStream_t

#include <cstddef> // for std::size_t
#include <cstdint> // for std::int32_t
#include <span> // for std::span
#include <vector> // for std::vector

namespace VisionInference::Detail
{
    class SegmentationTask final : public InferenceInterface
    {
    public:
        [[nodiscard]] Status Configure(
            std::span<const TensorBuffer> inputs,
            std::span<const TensorBuffer> outputs,
            const ModelOptions& options) noexcept override;

        // SEG 결과 저장 용량은 클래스 맵의 최대 픽셀 수다.
        [[nodiscard]] std::size_t ResultCapacity() const noexcept override;

        [[nodiscard]] Status ValidateOptions(
            const InferenceOptions& options) const noexcept override;

        [[nodiscard]] Status Preprocess(
            const cv::Mat& image,
            std::span<TensorBuffer> inputs) const noexcept override;

        [[nodiscard]] Status PreprocessGpu(
            const unsigned char* source,
            std::size_t sourceStrideBytes,
            int sourceWidth,
            int sourceHeight,
            std::span<TensorBuffer> inputs,
            cudaStream_t stream) const noexcept override;

        // CPU 기준 구현: 두 출력으로부터 원본 크기의 클래스 맵을 만든다.
        [[nodiscard]] Status Postprocess(
            std::span<const TensorBuffer> outputs,
            cv::Size sourceSize,
            const InferenceOptions& options,
            TaskResult& result) const noexcept override;

    private:
        struct LetterboxInfo
        {
            int resizedWidth = 0;
            int resizedHeight = 0;

            int padLeft = 0;
            int padTop = 0;

            double scaleX = 0.0;
            double scaleY = 0.0;
        };

        [[nodiscard]] bool CalculateLetterbox(
            int sourceWidth,
            int sourceHeight,
            LetterboxInfo& info) const noexcept;

        // 출력 데이터를 복사하지 않고 처리할 후보의 행 인덱스만 저장
        [[nodiscard]] Status SelectCandidates(
            std::span<const TensorBuffer> outputs,
            const InferenceOptions& options,
            std::vector<std::size_t>& selected) const noexcept;

        // 후보 하나의 마스크 logit을 prototype 해상도로 계산한다.
        // mask는 호출자가 보관하며 같은 크기의 메모리를 재사용한다.
        [[nodiscard]] Status CalculateMask(
            std::span<const float> coefficients,
            std::span<const float> prototypes,
            cv::Mat& mask) const noexcept;

        // Prototype 해상도의 패딩을 제거하고 원본 크기의 logit으로 복원한다.
        [[nodiscard]] Status RestoreMask(
            const cv::Mat& mask,
            cv::Size sourceSize,
            cv::Mat& restored) const noexcept;

    private:
        int m_targetWidth = 0;
        int m_targetHeight = 0;

        // 출력 순서는 이름이나 고정 인덱스 대신 Configure에서 판별한다.
        std::size_t m_predictionIndex = 0;
        std::size_t m_prototypeIndex = 0;

        std::size_t m_candidateCount = 0;
        int m_maskChannels = 0;
        int m_maskWidth = 0;
        int m_maskHeight = 0;

        // 클래스 수는 모델 설정에서, 나머지 텐서 크기는 엔진에서 얻는다.
        std::int32_t m_classCount = 0;
        std::size_t m_maxPixels = 0;
    };
}
