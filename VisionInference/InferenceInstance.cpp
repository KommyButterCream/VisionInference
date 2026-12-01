#include "InferenceInstance.h"
#include "Buffers.h"
#include "InferenceInterface.h"

#include <cuda_runtime_api.h> // for cudaGetDeviceCount, cudaSetDevice
#include <NvInferRuntime.h> // for nvinfer1::ILogger, nvinfer1::IRuntime, nvinfer1::ICudaEngine, nvinfer1::IExecutionContext

#include <cstdio> // for std::fprintf, stderr
#include <cstdint> // for std::int32_t
#include <memory> // for std::unique_ptr
#include <vector> // for std::vector
#include <cstddef> // for std::size_t
#include <fstream> // for std::ifstream, std::ios, std::streamoff, std::streamsize
#include <limits> // for std::numeric_limits
#include <utility> // for std::cmp_greater

namespace VisionInference::Detail
{
	class TensorRTLogger final : public nvinfer1::ILogger
	{
	public:
		void log(Severity severity, const char* message) noexcept override
		{
			if (message == nullptr)
			{
				return;
			}

			// 경고와 오류만 기록한다.
			if (severity > Severity::kWARNING)
			{
				return;
			}

			std::fprintf(stderr, "[TensorRT] %s\n", message);
		}
	};

	struct TensorRTResources final
	{
		std::int32_t deviceId = -1;

		TensorRTLogger logger;

		std::unique_ptr<nvinfer1::IRuntime> runtime;
		std::unique_ptr<nvinfer1::ICudaEngine> engine;

		CudaStream stream;

		std::vector<TensorBuffer> inputs;
		std::vector<TensorBuffer> outputs;

		std::unique_ptr<nvinfer1::IExecutionContext> context;
	};


	InferenceInstance::InferenceInstance() noexcept = default;

	InferenceInstance::~InferenceInstance() noexcept
	{
		static_cast<void>(Close());
	}

	Status InferenceInstance::Close() noexcept
	{
		Status status = Status::Ok;

		if (m_resources)
		{
			if (m_resources->deviceId >= 0)
			{
				if (!CheckCuda(cudaSetDevice(m_resources->deviceId), "cudaSetDevice during model close"))
				{
					status = Status::ExecutionFailed;
				}
			}

			// Task 와 버퍼를 정리하기 전에 GPU 완료를 확인
			if (!m_resources->stream.Synchronize())
			{
				status = Status::ExecutionFailed;
			}
		}

		m_task.reset();

		m_resources.reset();

		return status;
	}

	bool InferenceInstance::IsOpen() const noexcept
	{
		return m_resources != nullptr && m_task != nullptr;
	}

	Status InferenceInstance::PrepareEngine(
		const std::filesystem::path& enginePath,
		int deviceId,
		TensorRTResources& resources)
	{
		if (resources.runtime ||
			resources.engine ||
			resources.context)
		{
			return Status::InvalidArgument;
		}

		if (enginePath.empty() || deviceId < 0)
		{
			return Status::InvalidArgument;
		}
		
		int deviceCount = 0;

		if (!CheckCuda(cudaGetDeviceCount(&deviceCount), "cudaGetDeviceCount"))
		{
			return Status::ResourcePreparationFailed;
		}

		if (deviceId >= deviceCount)
		{
			return Status::InvalidArgument;
		}

		if (!CheckCuda(cudaSetDevice(deviceId), "cudaSetDevice"))
		{
			return Status::ResourcePreparationFailed;
		}

		resources.deviceId = deviceId;

		std::ifstream file(enginePath, std::ios::binary | std::ios::ate);

		if (!file.is_open())
		{
			return Status::FileReadFailed;
		}

		const std::streamoff fileSize = file.tellg();

		if (fileSize <= 0)
		{
			return Status::FileReadFailed;
		}

		std::vector<char> engineData;

		if (std::cmp_greater(fileSize, engineData.max_size()) ||
			std::cmp_greater(fileSize, (std::numeric_limits<std::streamsize>::max)()))
		{
			return Status::FileReadFailed;
		}

		engineData.resize(static_cast<std::size_t>(fileSize));

		file.seekg(0, std::ios::beg);

		if (!file.read(engineData.data(), static_cast<std::streamsize>(fileSize)))
		{
			return Status::FileReadFailed;
		}

		resources.runtime.reset(nvinfer1::createInferRuntime(resources.logger));

		if (!resources.runtime)
		{
			return Status::ResourcePreparationFailed;
		}

		resources.engine.reset(resources.runtime->deserializeCudaEngine(
			engineData.data(), engineData.size()));

		if (!resources.engine)
		{
			return Status::ModelOpenFailed;
		}

		resources.context.reset(resources.engine->createExecutionContext());

		if (!resources.context)
		{
			return Status::ResourcePreparationFailed;
		}

		return Status::Ok;
	}

	Status InferenceInstance::PrepareTensorInfo(TensorRTResources& resources)
	{
		if (!resources.engine ||
			!resources.inputs.empty() ||
			!resources.outputs.empty())
		{
			return Status::InvalidArgument;
		}

		const int tensorCount = resources.engine->getNbIOTensors();

		if (tensorCount <= 0)
		{
			return Status::UnsupportedModel;
		}

		// 첫번째 for loop 으로 개수 확인
		std::size_t inputCount = 0;
		std::size_t outputCount = 0;

		for (int index = 0; index < tensorCount; ++index)
		{
			const char* name = resources.engine->getIOTensorName(index);

			if (name == nullptr || name[0] == '\0')
			{
				return Status::UnsupportedModel;
			}

			const auto mode = resources.engine->getTensorIOMode(name);

			if (mode == nvinfer1::TensorIOMode::kINPUT)
			{
				++inputCount;
			}
			else if (mode == nvinfer1::TensorIOMode::kOUTPUT)
			{
				++outputCount;
			}
			else
			{
				return Status::UnsupportedModel;
			}
		}

		if (inputCount == 0 || outputCount == 0)
		{
			return Status::UnsupportedModel;
		}

		std::vector<TensorBuffer> inputs(inputCount);
		std::vector<TensorBuffer> outputs(outputCount);

		std::size_t inputIndex = 0;
		std::size_t outputIndex = 0;

		// 두번째 for loop 으로 정보 입력
		for (int index = 0; index < tensorCount; ++index)
		{
			const char* name = resources.engine->getIOTensorName(index);
			const auto mode = resources.engine->getTensorIOMode(name);

			TensorBuffer* buffer = nullptr;

			if (mode == nvinfer1::TensorIOMode::kINPUT)
			{
				buffer = &inputs[inputIndex++];
			}
			else
			{
				buffer = &outputs[outputIndex++];
			}

			if (resources.engine->getTensorFormat(name) != nvinfer1::TensorFormat::kLINEAR ||
				resources.engine->getTensorLocation(name) != nvinfer1::TensorLocation::kDEVICE ||
				resources.engine->isShapeInferenceIO(name))
			{
				std::fprintf(
					stderr,
					"[VisionInference] Unsupported tensor format: %s\n",
					name);

				return Status::UnsupportedModel;
			}

			if (!buffer->SetInfo(
				name,
				resources.engine->getTensorShape(name),
				resources.engine->getTensorDataType(name)))
			{
				std::fprintf(
					stderr,
					"[VisionInference] Unsupported tensor information: %s\n",
					name);

				return Status::UnsupportedModel;
			}

			std::fprintf(
				stderr,
				"[VisionInference] %s: elements=%zu, bytes=%zu\n",
				buffer->Name().c_str(),
				buffer->ElementCount(),
				buffer->SizeBytes());
		}

		resources.inputs.swap(inputs);
		resources.outputs.swap(outputs);

		return Status::Ok;
	}

	Status InferenceInstance::PrepareExecution(TensorRTResources& resources)
	{
		if (!resources.context ||
			resources.deviceId < 0 ||
			resources.inputs.empty() ||
			resources.outputs.empty() ||
			resources.stream.Get() != nullptr)
		{
			return Status::InvalidArgument;
		}

		for (const auto& input : resources.inputs)
		{
			if (input.DeviceData() != nullptr || !input.Host().empty())
			{
				return Status::InvalidArgument;
			}
		}

		for (const auto& output : resources.outputs)
		{
			if (output.DeviceData() != nullptr || !output.Host().empty())
			{
				return Status::InvalidArgument;
			}
		}

		if (!resources.stream.Create(resources.deviceId))
		{
			return Status::ResourcePreparationFailed;
		}

		for (auto& input : resources.inputs)
		{
			if (!input.Allocate(resources.deviceId))
			{
				return Status::ResourcePreparationFailed;
			}
		}

		for (auto& output : resources.outputs)
		{
			if (!output.Allocate(resources.deviceId))
			{
				return Status::ResourcePreparationFailed;
			}
		}

		for (auto& input : resources.inputs)
		{
			if (!resources.context->setTensorAddress(
				input.Name().c_str(),
				input.DeviceData()))
			{
				std::fprintf(
					stderr,
					"[VisionInference] Failed to set input address: %s\n",
					input.Name().c_str());

				return Status::ResourcePreparationFailed;
			}
		}

		for (auto& output : resources.outputs)
		{
			if (!resources.context->setTensorAddress(
				output.Name().c_str(),
				output.DeviceData()))
			{
				std::fprintf(
					stderr,
					"[VisionInference] Failed to set output address: %s\n",
					output.Name().c_str());

				return Status::ResourcePreparationFailed;
			}
		}

		return Status::Ok;
	}
}
