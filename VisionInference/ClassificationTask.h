#pragma once

#include "InferenceOptions.h"

#include <opencv2/core/mat.hpp> // cv::Mat
#include "InferenceInterface.h" // for InferenceInterface and task contracts

#include <cstddef> // for std::size_t
#include <span> // for std::span

class ClassificationTask final : public InferenceInterface
{
public:
    VisionInference::TaskKind Kind() const noexcept override;

    VisionInference::Status Configure(const TensorCatalog& tensors, const VisionInference::ModelOptions& options) override;

    VisionInference::Status Preprocess(ExecutionSlot& slot) const override;

    VisionInference::Status EnqueuePostprocess(ExecutionSlot& slot) const override;

    VisionInference::Status BuildResult(const ExecutionSlot& slot, VisionInference::Detail::ResultData& result) const override;

    void Reset() noexcept;

private:
    // 기존에 구현한 모델 검증과 분류 알고리즘이다.
    bool ConfigureTensors(const TensorInfo& inputInfo, const TensorInfo& outputInfo) noexcept;

    bool PreprocessImage(const cv::Mat& image, std::span<float> inputTensor, ImageTransform* transform) const noexcept;

private:
	int m_targetSize = 0;
	std::size_t m_inputElementCount = 0;
	std::size_t m_classCount = 0;

    TensorInfo m_configuredInput;
    TensorInfo m_configuredOutput;
    VisionInference::ModelOptions m_options;
};
