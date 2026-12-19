#pragma once

#include "InferenceInterface.h"

#include <opencv2/core/mat.hpp> // for cv::Mat
#include <opencv2/core/types.hpp> // for cv::Size, cv::Rect
#include <cuda_runtime_api.h> // for cudaStream_t

#include <cstddef> // for std::size_t
#include <cstdint> // for std::int32_t
#include <span> // for std::span
#include <vector> // for std::vector
#include <memory> // for std::unique_ptr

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

        [[nodiscard]] std::size_t OutputSlotBytes() const noexcept override
        {
            return m_gpu ? m_maxPixels * sizeof(std::uint8_t) : 0;
        }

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

        // CPU 기준 구현: 두 출력으로부터 원본 크기의 클래스 맵을 만든다.
        [[nodiscard]] Status Postprocess(
            std::span<const TensorBuffer> outputs,
            cv::Size sourceSize,
            const InferenceOptions& options,
            TaskResult& result,
            std::size_t imageIndex) const noexcept override;

        // 같은 stream에 GPU 후처리를 등록하며 완료 대기는 호출자가 담당한다.
        [[nodiscard]] Status PostprocessGpu(
            std::span<TensorBuffer> outputs,
            cv::Size sourceSize,
            const InferenceOptions& options,
            cudaStream_t stream,
            std::size_t imageIndex,
            OutputSlot& slot) const noexcept override;

        [[nodiscard]] Status Download(
            std::span<TensorBuffer> outputs,
            cv::Size sourceSize,
            TaskResult& result,
            cudaStream_t stream,
            const OutputSlot& slot) const noexcept override;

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

        struct GpuResources
        {
            DeviceBuffer candidates;        // 점수순으로 정렬된 후보의 행 번호(후보 수 × 정수 크기)
            DeviceBuffer candidateCount;    // 선택된 후보 수(정수 하나)

            // 객체 하나를 처리하는 작업 공간이며, 다음 객체에서 재사용
            DeviceBuffer mask;              // 객체 하나의 prototype 해상도 logit(maskWidth x maskHeight x float)
            DeviceBuffer expandedMask;      // 패딩 경계 정렬을 위한 확대 마스크(모델 입력 너비 × 높이 × float)
        };

        [[nodiscard]] bool CalculateLetterbox(
            int sourceWidth,
            int sourceHeight,
            LetterboxInfo& info) const noexcept;

        // 출력 데이터를 복사하지 않고 처리할 후보의 행 인덱스만 저장
        [[nodiscard]] Status SelectCandidates(
            std::span<const TensorBuffer> outputs,
            const InferenceOptions& options,
            std::size_t imageIndex,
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

        // CPU와 GPU가 같은 확대 크기와 패딩 제거 영역을 사용한다.
        [[nodiscard]] Status CalculateMaskRegion(
            cv::Size sourceSize,
            cv::Size& workingSize,
            cv::Rect& contentRect) const noexcept;

        // Configure에서 모델 정보를 확정한 뒤 GPU 모드일 때 준비한다.
        [[nodiscard]] Status PrepareGpuResources(int deviceId) noexcept;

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

        // CPU 후처리 모드에서는 생성하지 않는다.
        std::unique_ptr<GpuResources> m_gpu;
    };
}
