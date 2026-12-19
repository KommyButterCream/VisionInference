#pragma once

#include <span> // for std::span
#include <opencv2/core/mat.hpp> // for cv::Mat

#include "InferenceResult.h"
#include "InferenceTypes.h"
#include "InferenceOptions.h"

#include <filesystem> // for std::filesystem::path
#include <memory> // for std::unique_ptr
#include <cstddef> // for std::size_t

namespace VisionInference::Detail
{
	struct TensorRTResources;
	class InferenceInterface;
    struct OutputSlot;

    // CUDA ElapsedTime 측정 결과
    struct GpuTiming
    {
        // 측정 OFF 또는 측정값이 유효하지 않은 경우 false다.
        bool valid = false;

        float hostToDeviceMs = 0.0f;
        float preprocessMs = 0.0f;
        float inferenceMs = 0.0f;
        // CPU 후보 수집과 정렬을 제외한 GPU 후처리 구간.
        float postprocessMs = 0.0f;
        float deviceToHostMs = 0.0f;
    };

	class InferenceInstance final
	{
    public:
        InferenceInstance() noexcept;
        ~InferenceInstance() noexcept;

        InferenceInstance(const InferenceInstance&) = delete;
        InferenceInstance& operator=(const InferenceInstance&) = delete;

        InferenceInstance(InferenceInstance&&) = delete;
        InferenceInstance& operator=(InferenceInstance&&) = delete;

    public:
        [[nodiscard]] Status Open(
            const std::filesystem::path& enginePath,
            const ModelOptions& options) noexcept;

        [[nodiscard]] Status Close() noexcept;

        [[nodiscard]] bool IsOpen() const noexcept;

        // 실행 상태는 Worker에서만 확인한다.
        [[nodiscard]] bool HasExecutionFailed() const noexcept;

        [[nodiscard]] Status Inference(
            std::span<const cv::Mat> images,
            const InferenceOptions& options,
            std::span<TaskResult> results,
            GpuTiming* timing = nullptr,
            std::span<const cv::Mat> nextImages = {}) noexcept;

        [[nodiscard]] std::size_t ResultCapacity() const noexcept;

        [[nodiscard]] Status ValidateRequest(std::size_t batchSize, const InferenceOptions& options) const noexcept;

    private:
        // 단일 Worker만 요청 사이에서 실행 단계를 교차할 수 있다.
        friend class InferenceSessionImpl;

        [[nodiscard]] Status BeginInference(
            std::span<const cv::Mat> images,
            const InferenceOptions& options,
            std::span<TaskResult> results,
            GpuTiming* timing,
            std::span<const cv::Mat> nextImages) noexcept;

        [[nodiscard]] Status QueueDownload(
            std::span<const cv::Mat> images,
            const InferenceOptions& options,
            std::span<TaskResult> results,
            GpuTiming* timing) noexcept;

        [[nodiscard]] Status FinishWithError(Status status) noexcept;

        Status PrepareEngine(
            const std::filesystem::path& enginePath,
            int deviceId,
            TensorRTResources& resources);

        // 업로드와 전처리는 같은 원본 슬롯을 사용한다.
        [[nodiscard]] Status Upload(
            const cv::Mat& image,
            std::size_t slotIndex,
            std::size_t imageIndex,
            bool measure) noexcept;

        [[nodiscard]] Status Prefetch(std::span<const cv::Mat> nextImages) noexcept;

        [[nodiscard]] Status Download(
            const cv::Mat& image,
            TaskResult& result,
            const OutputSlot& slot) noexcept;

        [[nodiscard]] Status CompleteDownload(
            std::span<const cv::Mat> images,
            const InferenceOptions& options,
            std::span<TaskResult> results,
            GpuTiming* timing) noexcept;

        [[nodiscard]] Status PreprocessUploadedImage(
            std::size_t slotIndex,
            std::size_t imageIndex,
            bool measure) noexcept;

        [[nodiscard]] Status PrepareBatch(TensorRTResources& resources, const char* inputName) noexcept;

        [[nodiscard]] Status SetBatchSize(TensorRTResources& resources, std::size_t batchSize) noexcept;

        Status PrepareTensorInfo(TensorRTResources& resources);

        Status PrepareExecution(TensorRTResources& resources, HostMemoryMode hostMemoryMode, std::size_t slotBytes);

        // Graph 캡처 전에 입력을 초기화하고 TensorRT 실행 준비를 완료한다.
        [[nodiscard]] Status WarmupExecution(TensorRTResources& resources) noexcept;

        // 워밍업 후 TensorRT 추론을 캡처하고 실행 Graph를 준비한다.
        [[nodiscard]] Status PrepareCudaGraph(TensorRTResources& resources) noexcept;

    private:
        std::unique_ptr<TensorRTResources> m_resources;

        std::unique_ptr<InferenceInterface> m_task;
	};
}
