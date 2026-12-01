#pragma once

#include <opencv2/core/mat.hpp> // for cv::Mat

#include "InferenceResult.h"
#include "InferenceTypes.h"
#include "InferenceOptions.h"

#include <filesystem> // for std::filesystem::path
#include <memory> // for std::unique_ptr
#include <vector> // for std::vector
#include <cstddef> // for std::size_t

namespace VisionInference::Detail
{
	struct TensorRTResources;
	class InferenceInterface;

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

        [[nodiscard]] Status Inference(
            const cv::Mat& image,
            const InferenceOptions& options,
            std::vector<ClassificationScore>& result) noexcept;

        [[nodiscard]] std::size_t ClassificationClassCount() const noexcept;

        [[nodiscard]] Status ValidateOptions(const InferenceOptions& options) const noexcept;

    private:
        Status PrepareEngine(
            const std::filesystem::path& enginePath,
            int deviceId,
            TensorRTResources& resources);

        Status PrepareTensorInfo(TensorRTResources& resources);

        Status PrepareExecution(TensorRTResources& resources);

    private:
        std::unique_ptr<TensorRTResources> m_resources;

        std::unique_ptr<InferenceInterface> m_task;
	};
}
