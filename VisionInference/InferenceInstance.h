#pragma once

#include <opencv2/core/mat.hpp> // cv::Mat
#include "InferenceTypes.h" // for TensorInfo
#include "ClassificationTask.h" // for ClassificationTask
#include "ExecutionSlot.h" // for ExecutionSlot

#include <NvInferRuntime.h> // for nvinfer1::ILogger, IRuntime, ICudaEngine, IExecutionContext

#include <memory> // for std::unique_ptr
#include <cstdint> // for std::int32_t
#include <filesystem> // for std::filesystem::path
#include <cstddef> // for std::size_t

// TensorRT가 전달하는 오류, 경고 메시지를 처리하기 위한 로거 클래스
class TensorRTLogger final : public nvinfer1::ILogger
{
public:
	void log(Severity severity, const char* message) noexcept override;
};

namespace VisionInference::Detail { struct ResultData; }

class InferenceInstance
{
public:
	InferenceInstance() noexcept = default;
	~InferenceInstance() noexcept;

	InferenceInstance(const InferenceInstance&) = delete;
	InferenceInstance& operator=(const InferenceInstance&) = delete;

	InferenceInstance(InferenceInstance&&) = delete;
	InferenceInstance& operator=(InferenceInstance&&) = delete;

	VisionInference::Status Open(const std::filesystem::path& enginePath, std::int32_t deviceId = 0) noexcept;
	void Close() noexcept;
	bool IsOpen() const noexcept;

	[[nodiscard]] std::size_t ClassificationClassCount() const noexcept;

	VisionInference::Status Infer(const cv::Mat& image, float threshold, VisionInference::Detail::ResultData& result) noexcept;

private:
	void PrintModelInfo() const noexcept;
	bool SelectDevice() const noexcept;
	bool ReadModelInfo();

	bool AllocateBuffers();
	void ReleaseBuffers() noexcept;

	bool PrepareExecution() noexcept;

	bool RunTensor() noexcept;

private:
	std::int32_t m_deviceId = -1;

	TensorInfo m_inputInfo;
	TensorInfo m_outputInfo;

	ClassificationTask m_classificationTask;

	TensorRTLogger m_logger;

	std::unique_ptr<nvinfer1::IRuntime> m_runtime;
	std::unique_ptr<nvinfer1::ICudaEngine> m_engine;

	// 슬롯의 context가 engine보다 먼저 정리되도록 마지막에 둔다.
	ExecutionSlot m_slot;
};

