#include "InferenceInstance.h"
#include "Buffers.h"
#include "InferenceInterface.h"
#include "ClassificationTask.h"
#include "DetectionTask.h"
#include "SegmentationTask.h"
#include "VisionInferenceConfig.h"

#include <span> // for std::span
#include <cuda_runtime_api.h> // for cudaError_t, cudaSuccess, cudaGetDeviceCount, cudaSetDevice, cudaMemcpyAsync, cudaMemcpy2DAsync, cudaMemcpyHostToDevice, cudaMemsetAsync, cudaGraph_t, cudaGraphExec_t, cudaGraphExecDestroy, cudaStreamBeginCapture, cudaStreamCaptureModeThreadLocal, cudaStreamEndCapture, cudaGraphInstantiate, cudaGraphDestroy, cudaGraphUpload, cudaGraphLaunch
#include <NvInferRuntime.h> // for nvinfer1::ILogger, nvinfer1::IRuntime, nvinfer1::ICudaEngine, nvinfer1::IExecutionContext

#include <exception> // for std::exception
#include <new> // for std::bad_alloc
#include <cstdio> // for std::fprintf, stderr
#include <cstdint> // for std::int32_t, std::int64_t
#include <memory> // for std::unique_ptr, std::make_unique
#include <vector> // for std::vector
#include <cstddef> // for std::size_t
#include <fstream> // for std::ifstream, std::ios, std::streamoff, std::streamsize
#include <limits> // for std::numeric_limits
#include <utility> // for std::cmp_greater, std::move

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

	namespace
	{
		TensorRTLogger& GetTensorRTLogger()
		{
			// TensorRT 종료 과정의 참조를 위해 최초 생성 후 삭제하지 않는다.
			static TensorRTLogger* const logger = new TensorRTLogger;
			return *logger;
		}
	}

	struct TensorRTResources final
	{
		std::int32_t deviceId = -1;

		bool executionFailed = false;
		bool dynamicBatch = false;
		std::size_t maxBatchSize = 1;     // 세션이 허용하는 이미지 수 상한
		std::size_t currentBatchSize = 1; // Context와 텐서에 적용된 이미지 수

		std::unique_ptr<nvinfer1::IRuntime> runtime;
		std::unique_ptr<nvinfer1::ICudaEngine> engine;

		CudaStream stream;

#if VI_ENABLE_GPU_TIMING
		// GPU 실행 구간의 경계를 기록한다.
		CudaEvent transferStart;
		CudaEvent sourceReady;
		CudaEvent inputReady;
		CudaEvent inferenceFinished;
		CudaEvent postprocessFinished;
		CudaEvent outputReady;
#endif

		// GPU 전처리에 사용할 원본 BGR 이미지 저장소
		DeviceBuffer sourceImage;

		std::vector<TensorBuffer> inputs;
		std::vector<TensorBuffer> outputs;

		ProcessingBackend preprocessBackend = ProcessingBackend::Cpu;
		ProcessingBackend postprocessBackend = ProcessingBackend::Cpu;

		bool useCudaGraph = false;

		std::unique_ptr<nvinfer1::IExecutionContext> context;

		cudaGraphExec_t inferenceGraph = nullptr;

		~TensorRTResources() noexcept
		{
			// context와 입출력 버퍼가 소멸하기 전에 Graph를 해제한다.
			static_cast<void>(ResetGraph());
		}

		[[nodiscard]] bool ResetGraph() noexcept
		{
			if (inferenceGraph == nullptr)
			{
				return true;
			}

			if (!CheckCuda(
				cudaSetDevice(deviceId),
				"cudaSetDevice during graph reset"))
			{
				return false;
			}

			if (!CheckCuda(
				cudaGraphExecDestroy(inferenceGraph),
				"cudaGraphExecDestroy"))
			{
				return false;
			}

			inferenceGraph = nullptr;
			return true;
		}
	};


	InferenceInstance::InferenceInstance() noexcept = default;

	InferenceInstance::~InferenceInstance() noexcept
	{
		static_cast<void>(Close());
	}

	Status InferenceInstance::Open(const std::filesystem::path& enginePath, const ModelOptions& options) noexcept
	{
		const Status closeStatus = Close();

		if (closeStatus != Status::Ok)
		{
			return closeStatus;
		}

		if (enginePath.empty() || options.deviceId < 0 || options.maxBatchSize == 0)
		{
			return Status::InvalidArgument;
		}

		if (options.taskKind != TaskKind::Classification &&
			options.taskKind != TaskKind::Detection &&
			options.taskKind != TaskKind::Segmentation)
		{
			return Status::UnsupportedModel;
		}

		if ((options.preprocessBackend != ProcessingBackend::Cpu &&
			options.preprocessBackend != ProcessingBackend::Cuda) ||
			(options.postprocessBackend != ProcessingBackend::Cpu &&
            options.postprocessBackend != ProcessingBackend::Cuda))
		{
			return Status::UnsupportedOption;
		}

		if (options.hostMemoryMode != HostMemoryMode::Pageable &&
			options.hostMemoryMode != HostMemoryMode::Pinned)
		{
			return Status::UnsupportedOption;
		}

		try
		{
			auto resources = std::make_unique<TensorRTResources>();

			resources->preprocessBackend = options.preprocessBackend;
			resources->postprocessBackend = options.postprocessBackend;
			resources->useCudaGraph = options.useCudaGraph;
			resources->maxBatchSize = options.maxBatchSize;

			std::unique_ptr<InferenceInterface> task;

			switch (options.taskKind)
			{
			case TaskKind::Classification:
				task = std::make_unique<ClassificationTask>();
				break;

			case TaskKind::Detection:
				task = std::make_unique<DetectionTask>();
				break;

			case TaskKind::Segmentation:
				task = std::make_unique<SegmentationTask>();
				break;

			default:
				return Status::UnsupportedModel;
			}

			Status status = PrepareEngine(enginePath, options.deviceId, *resources);

			if (status != Status::Ok)
			{
				return status;
			}

			status = PrepareTensorInfo(*resources);

			if (status != Status::Ok)
			{
				return status;
			}

			status = task->Configure(resources->inputs, resources->outputs, options);

			if (status != Status::Ok)
			{
				return status;
			}

			status = PrepareExecution(*resources, options.hostMemoryMode);

			if (status != Status::Ok)
			{
				return status;
			}

			// 최대 출력도 할당 범위에 맞는지 확인한 후 단일 이미지 상태로 복원한다.
			if (resources->maxBatchSize > 1)
			{
				status = SetBatchSize(*resources, resources->maxBatchSize);
				if (status != Status::Ok)
				{
					return status;
				}

				status = SetBatchSize(*resources, 1);
				if (status != Status::Ok)
				{
					return status;
				}
			}

			if (resources->useCudaGraph)
			{
				status = PrepareCudaGraph(*resources);

				if (status != Status::Ok)
				{
					return status;
				}
			}

			m_resources = std::move(resources);
			m_task = std::move(task);

			return Status::Ok;
		}
		catch (const std::bad_alloc& exception)
		{
			std::fprintf(
				stderr,
				"[VisionInference] Open allocation failed: %s\n",
				exception.what());

			return Status::OutOfMemory;
		}
		catch (const std::exception& exception)
		{
			std::fprintf(
				stderr,
				"[VisionInference] Open failed: %s\n",
				exception.what());

			return Status::InternalError;
		}
		catch (...)
		{
			std::fprintf(
				stderr,
				"[VisionInference] Open failed: unknown exception.\n");

			return Status::InternalError;
		}
	}

	Status InferenceInstance::Close() noexcept
	{
		Status status = Status::Ok;

		if (m_resources)
		{
			if (m_resources->deviceId >= 0)
			{
				if (!CheckCuda(
					cudaSetDevice(m_resources->deviceId),
					"cudaSetDevice during model close"))
				{
					status = Status::ExecutionFailed;
				}
			}

			// Task 와 버퍼를 정리하기 전에 GPU 완료를 확인
			if (!m_resources->stream.Synchronize())
			{
				status = Status::ExecutionFailed;
			}

			// GPU 완료를 기다린 뒤 실행 Graph를 해제한다.
			if (!m_resources->ResetGraph())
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

	Status InferenceInstance::Inference(
		std::span<const cv::Mat> images,
		const InferenceOptions& options,
		std::span<TaskResult> results,
		GpuTiming* timing) noexcept
	{
		if (timing != nullptr)
		{
			*timing = {};
		}

		if (images.empty() || images.size() != results.size())
		{
			return Status::InvalidArgument;
		}

		// Task별 전후처리가 연결될 때까지 여러 장의 실행을 제한한다.
		if (images.size() != 1)
		{
			return Status::UnsupportedOption;
		}

		const auto& image = images.front();
		auto& result = results.front();
		result.Clear();

		if (!IsOpen())
		{
			return Status::ModelNotOpen;
		}

		auto& resources = *m_resources;

		if (resources.executionFailed)
		{
			return Status::ExecutionFailed;
		}

		const Status optionStatus = ValidateOptions(options);

		if (optionStatus != Status::Ok)
		{
			return optionStatus;
		}

		if (!CheckCuda(cudaSetDevice(resources.deviceId), "cudaSetDevice during inference"))
		{
			resources.executionFailed = true;
			return Status::ExecutionFailed;
		}

		const Status batchStatus = SetBatchSize(resources, images.size());
		if (batchStatus != Status::Ok)
		{
			return batchStatus;
		}

		const bool useGpuPreprocess = resources.preprocessBackend == ProcessingBackend::Cuda;
		const bool useGpuPostprocess = resources.postprocessBackend == ProcessingBackend::Cuda;

		if (!useGpuPreprocess)
		{
			const Status preprocessStatus = m_task->Preprocess(image, resources.inputs, 0);

			if (preprocessStatus != Status::Ok)
			{
				return preprocessStatus;
			}
		}

		const auto failExecution = [&resources]() noexcept
			{
				resources.executionFailed = true;
				static_cast<void>(resources.stream.Synchronize());
				return Status::ExecutionFailed;
			};

#if VI_ENABLE_GPU_TIMING
		if (timing != nullptr &&
			!resources.transferStart.Record(resources.stream.Get()))
		{
			return failExecution();
		}
#endif

		if (useGpuPreprocess)
		{
			std::size_t sourceStrideBytes = 0;

			const Status uploadStatus = UploadSourceImage(image, resources, sourceStrideBytes);

			if (uploadStatus != Status::Ok)
			{
				if (!resources.stream.Synchronize())
				{
					return failExecution();
				}

				return uploadStatus;
			}

#if VI_ENABLE_GPU_TIMING
			if (timing != nullptr &&
				!resources.sourceReady.Record(resources.stream.Get()))
			{
				return failExecution();
			}
#endif

			const Status preprocessStatus = m_task->PreprocessGpu(
				static_cast<const unsigned char*>(resources.sourceImage.Data()),
				sourceStrideBytes,
				image.cols,
				image.rows,
				resources.inputs,
				resources.stream.Get(),
				0);

			if (preprocessStatus != Status::Ok)
			{
				if (preprocessStatus == Status::ExecutionFailed)
				{
					return failExecution();
				}

				if (!resources.stream.Synchronize())
				{
					return failExecution();
				}

				return preprocessStatus;
			}
		}
		else
		{
			for (auto& input : resources.inputs)
			{
				if (!CheckCuda(
					cudaMemcpyAsync(
						input.DeviceData(),
						input.Host().data(),
						input.SizeBytes(),
						cudaMemcpyHostToDevice,
						resources.stream.Get()),
					"input cudaMemcpyAsync"))
				{
					return failExecution();
				}
			}
		}

#if VI_ENABLE_GPU_TIMING
		if (timing != nullptr &&
			!resources.inputReady.Record(resources.stream.Get()))
		{
			return failExecution();
		}
#endif

		if (resources.useCudaGraph)
		{
			// Graph 사용을 요청했다면 Open에서 실행 Graph가 준비되어 있어야 한다.
			if (resources.inferenceGraph == nullptr)
			{
				std::fprintf(
					stderr,
					"[VisionInference] CUDA Graph is not prepared.\n");

				return failExecution();
			}

			// 현재 입력 텐서의 데이터로 캡처된 추론 작업을 실행한다.
			if (!CheckCuda(
				cudaGraphLaunch(
					resources.inferenceGraph,
					resources.stream.Get()),
				"cudaGraphLaunch"))
			{
				return failExecution();
			}
		}
		else
		{
			// Graph를 사용하지 않으면 기존 TensorRT 실행 경로를 사용한다.
			if (!resources.context->enqueueV3(resources.stream.Get()))
			{
				std::fprintf(
					stderr,
					"[VisionInference] TensorRT enqueueV3 failed.\n");

				return failExecution();
			}
		}

#if VI_ENABLE_GPU_TIMING
		if (timing != nullptr &&
			!resources.inferenceFinished.Record(resources.stream.Get()))
		{
			return failExecution();
		}
#endif
		if (useGpuPostprocess)
		{
			const Status gpuPostprocessStatus = m_task->PostprocessGpu(
				resources.outputs,
				image.size(),
				options,
				resources.stream.Get(),
				0);

			if (gpuPostprocessStatus != Status::Ok)
			{
				if (gpuPostprocessStatus == Status::ExecutionFailed)
				{
					return failExecution();
				}

				// 추론은 이미 등록됐으므로 완료를 확인한 뒤 요청을 종료한다.
				if (!resources.stream.Synchronize())
				{
					return failExecution();
				}

				return gpuPostprocessStatus;
			}
#if VI_ENABLE_GPU_TIMING
            if (timing != nullptr &&
                !resources.postprocessFinished.Record(resources.stream.Get()))
            {
                return failExecution();
            }
#endif
		}

        const Status downloadStatus = m_task->Download(
            resources.outputs, image.size(), result, resources.stream.Get());
        if (downloadStatus != Status::Ok)
        {
            if (downloadStatus == Status::ExecutionFailed)
            {
                return failExecution();
            }
            // 등록된 작업이 결과 버퍼를 더 이상 사용하지 않을 때 반환한다.
            if (!resources.stream.Synchronize())
            {
                return failExecution();
            }
            return downloadStatus;
        }

#if VI_ENABLE_GPU_TIMING
		if (timing != nullptr &&
			!resources.outputReady.Record(resources.stream.Get()))
		{
			return failExecution();
		}
#endif

		if (!resources.stream.Synchronize())
		{
			resources.executionFailed = true;
			return Status::ExecutionFailed;
		}

#if VI_ENABLE_GPU_TIMING
		GpuTiming measured;

		if (timing != nullptr)
		{
			// CPU 경로는 H2D 직후 입력 준비가 끝난다.
			const CudaEvent& transferEnd = useGpuPreprocess ? resources.sourceReady : resources.inputReady;

			if (!resources.transferStart.ElapsedMilliseconds(transferEnd, measured.hostToDeviceMs))
			{
				return failExecution();
			}

			if (useGpuPreprocess &&
				!resources.sourceReady.ElapsedMilliseconds(resources.inputReady, measured.preprocessMs))
			{
				return failExecution();
			}

            if (!resources.inputReady.ElapsedMilliseconds(resources.inferenceFinished, measured.inferenceMs))
            {
                return failExecution();
            }

            if (useGpuPostprocess &&
                !resources.inferenceFinished.ElapsedMilliseconds(resources.postprocessFinished, measured.postprocessMs))
            {
                return failExecution();
            }

            // CPU 후처리 경로에서는 추론 직후부터 출력 복사를 측정한다.
            const CudaEvent& downloadStart = useGpuPostprocess
                ? resources.postprocessFinished : resources.inferenceFinished;
            if (!downloadStart.ElapsedMilliseconds(resources.outputReady, measured.deviceToHostMs))
            {
                return failExecution();
            }

			measured.valid = true;
		}
#endif

		const Status postprocessStatus = m_task->Postprocess(
			resources.outputs,
			image.size(),
			options,
			result,
			0);

		if (postprocessStatus != Status::Ok)
		{
			return postprocessStatus;
		}

#if VI_ENABLE_GPU_TIMING
		// 추론과 후처리가 모두 성공했을 때만 측정값을 전달한다.
		if (timing != nullptr)
		{
			*timing = measured;
		}
#endif

		return Status::Ok;
	}

	std::size_t InferenceInstance::ResultCapacity() const noexcept
	{
		if (!IsOpen())
		{
			return 0;
		}

		return m_task->ResultCapacity();
	}

	Status InferenceInstance::ValidateOptions(const InferenceOptions& options) const noexcept
	{
		if (!IsOpen())
		{
			return Status::ModelNotOpen;
		}

		return m_task->ValidateOptions(options);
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

		resources.runtime.reset(nvinfer1::createInferRuntime(GetTensorRTLogger()));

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

	Status InferenceInstance::UploadSourceImage(
		const cv::Mat& image,
		TensorRTResources& resources,
		std::size_t& deviceStrideBytes) noexcept
	{
		deviceStrideBytes = 0;

		if (image.empty() ||
			image.dims != 2 ||
			image.type() != CV_8UC3 ||
			image.cols <= 0 ||
			image.rows <= 0 ||
			image.step[1] != 3)
		{
			return Status::InvalidArgument;
		}

		if (resources.deviceId < 0 ||
			resources.stream.Get() == nullptr ||
			resources.executionFailed)
		{
			return Status::ExecutionFailed;
		}

		constexpr std::size_t maxSize = (std::numeric_limits<std::size_t>::max)();

		const auto width = static_cast<std::size_t>(image.cols);
		const auto height = static_cast<std::size_t>(image.rows);

		if (width > maxSize / 3)
		{
			return Status::InvalidArgument;
		}

		const std::size_t rowBytes = width * 3;
		const std::size_t sourceStrideBytes = image.step[0];

		if (sourceStrideBytes < rowBytes ||
			rowBytes > maxSize / height ||
			sourceStrideBytes > maxSize / height)
		{
			return Status::InvalidArgument;
		}

		const std::size_t requiredBytes = rowBytes * height;

		if (!CheckCuda(
			cudaSetDevice(resources.deviceId),
			"cudaSetDevice during source upload"))
		{
			resources.executionFailed = true;
			return Status::ExecutionFailed;
		}

		// 호출 시점에는 이전 요청의 GPU 작업이 완료되어 있어야 한다.
		if (!resources.sourceImage.EnsureCapacity(
			requiredBytes,
			resources.deviceId))
		{
			return Status::ResourcePreparationFailed;
		}

		cudaError_t copyStatus = cudaSuccess;

		if (sourceStrideBytes == rowBytes)
		{
			// 원본과 대상 모두 행 사이에 패딩이 없어 전체를 한 번에 복사한다.
			copyStatus = cudaMemcpyAsync(
				resources.sourceImage.Data(),
				image.data,
				requiredBytes,
				cudaMemcpyHostToDevice,
				resources.stream.Get());
		}
		else
		{
			// 원본의 패딩을 제외한 유효 픽셀만 연속된 GPU 버퍼로 복사한다.
			copyStatus = cudaMemcpy2DAsync(
				resources.sourceImage.Data(),
				rowBytes,
				image.data,
				sourceStrideBytes,
				rowBytes,
				height,
				cudaMemcpyHostToDevice,
				resources.stream.Get());
		}

		if (!CheckCuda(copyStatus, "source image upload"))
		{
			resources.executionFailed = true;
			static_cast<void>(resources.stream.Synchronize());
			return Status::ExecutionFailed;
		}

		deviceStrideBytes = rowBytes;

		return Status::Ok;
	}

	Status InferenceInstance::PrepareBatch(TensorRTResources& resources, const char* inputName) noexcept
	{
		auto shape = resources.engine->getTensorShape(inputName);
		if (shape.nbDims != 4)
		{
			return Status::UnsupportedModel;
		}

		// 공간 크기와 채널 수는 고정하고 첫 번째 차원만 변경한다.
		for (int axis = 1; axis < shape.nbDims; ++axis)
		{
			if (shape.d[axis] <= 0)
			{
				return Status::UnsupportedModel;
			}
		}

		if (shape.d[0] == 1)
		{
			return resources.maxBatchSize == 1 ? Status::Ok : Status::UnsupportedOption;
		}

		if (shape.d[0] != -1 || resources.engine->getNbOptimizationProfiles() < 1)
		{
			return Status::UnsupportedModel;
		}

		// 최초 Context에 할당된 프로파일 0을 사용한다.
		constexpr int profile = 0;
		using Selector = nvinfer1::OptProfileSelector;
		const auto minShape = resources.engine->getProfileShape(inputName, profile, Selector::kMIN);
		const auto optShape = resources.engine->getProfileShape(inputName, profile, Selector::kOPT);
		const auto maxShape = resources.engine->getProfileShape(inputName, profile, Selector::kMAX);

		if (minShape.nbDims != shape.nbDims || optShape.nbDims != shape.nbDims ||
			maxShape.nbDims != shape.nbDims || minShape.d[0] != 1 ||
			optShape.d[0] < 1 || maxShape.d[0] < optShape.d[0])
		{
			return Status::UnsupportedModel;
		}

		// 하나의 Graph를 서로 다른 실행 크기에 재사용할 수 없다.
		if (std::cmp_greater(resources.maxBatchSize, maxShape.d[0]) ||
			(resources.maxBatchSize > 1 && resources.useCudaGraph))
		{
			return Status::UnsupportedOption;
		}

		shape.d[0] = 1;
		if (resources.context->getOptimizationProfile() != profile ||
			!resources.context->setInputShape(inputName, shape))
		{
			return Status::ResourcePreparationFailed;
		}

		resources.dynamicBatch = true;

		return Status::Ok;
	}

	Status InferenceInstance::SetBatchSize(TensorRTResources& resources, std::size_t batchSize) noexcept
	{
		if (batchSize == 0 || batchSize > resources.maxBatchSize)
		{
			return Status::InvalidArgument;
		}

		if (resources.executionFailed)
		{
			return Status::ExecutionFailed;
		}

		if (batchSize == resources.currentBatchSize)
		{
			return Status::Ok;
		}

		if (!resources.dynamicBatch || resources.inferenceGraph != nullptr)
		{
			return Status::UnsupportedOption;
		}

		auto& input = resources.inputs.front();
		auto shape = input.Shape();
		shape.d[0] = static_cast<std::int64_t>(batchSize);

		// 변경 도중 실패하면 Context와 버퍼 상태가 달라질 수 있어 재실행을 막는다.
		resources.executionFailed = true;
		if (!resources.context->setInputShape(input.Name().c_str(), shape))
		{
			return Status::ExecutionFailed;
		}

		for (auto& output : resources.outputs)
		{
			const auto actual = resources.context->getTensorShape(output.Name().c_str());
			const auto& expected = output.Shape();
			if (actual.nbDims != expected.nbDims || actual.d[0] != shape.d[0])
			{
				return Status::UnsupportedModel;
			}

			for (int axis = 1; axis < actual.nbDims; ++axis)
			{
				if (actual.d[axis] != expected.d[axis])
				{
					return Status::UnsupportedModel;
				}
			}

			if (!output.SetBatchSize(batchSize))
			{
				return Status::InternalError;
			}
		}

		if (!input.SetBatchSize(batchSize))
		{
			return Status::InternalError;
		}

		resources.currentBatchSize = batchSize;
		resources.executionFailed = false;

		return Status::Ok;
	}

	Status InferenceInstance::PrepareTensorInfo(TensorRTResources& resources)
	{
		if (!resources.engine ||
			!resources.context ||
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

		const char* inputName = nullptr;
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
				inputName = name;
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

		if (inputCount != 1 || outputCount == 0)
		{
			return Status::UnsupportedModel;
		}

		const Status batchStatus = PrepareBatch(resources, inputName);
		if (batchStatus != Status::Ok)
		{
			return batchStatus;
		}

		std::vector<TensorBuffer> inputs(inputCount);
		std::vector<TensorBuffer> outputs(outputCount);

		std::size_t inputIndex = 0;
		std::size_t outputIndex = 0;

		// Batch 1 기준으로 Task가 사용할 이미지 한 장의 크기를 확정한다.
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

			const auto shape = resources.context->getTensorShape(name);
			if (shape.nbDims <= 0 || shape.d[0] != 1 ||
				!buffer->SetInfo(name, shape, resources.engine->getTensorDataType(name)))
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

	Status InferenceInstance::PrepareExecution(TensorRTResources& resources, HostMemoryMode hostMemoryMode)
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

#if VI_ENABLE_GPU_TIMING
		if (!resources.transferStart.Create(resources.deviceId) ||
			!resources.sourceReady.Create(resources.deviceId) ||
			!resources.inputReady.Create(resources.deviceId) ||
			!resources.inferenceFinished.Create(resources.deviceId) ||
            !resources.postprocessFinished.Create(resources.deviceId) ||
			!resources.outputReady.Create(resources.deviceId))
		{
			return Status::ResourcePreparationFailed;
		}
#endif

		for (auto& input : resources.inputs)
		{
			if (!input.Allocate(resources.deviceId, hostMemoryMode, resources.maxBatchSize))
			{
				return Status::ResourcePreparationFailed;
			}
		}

		for (auto& output : resources.outputs)
		{
			if (!output.Allocate(resources.deviceId, hostMemoryMode, resources.maxBatchSize))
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

	Status InferenceInstance::WarmupExecution(TensorRTResources& resources) noexcept
	{
		if (!resources.context ||
			resources.deviceId < 0 ||
			resources.stream.Get() == nullptr ||
			resources.inputs.empty() ||
			resources.outputs.empty() ||
			resources.inferenceGraph != nullptr)
		{
			return Status::ResourcePreparationFailed;
		}

		if (!CheckCuda(
			cudaSetDevice(resources.deviceId),
			"cudaSetDevice during warmup"))
		{
			return Status::ResourcePreparationFailed;
		}

		const auto stream = resources.stream.Get();

		const auto failPreparation = [&resources]() noexcept
			{
				static_cast<void>(resources.stream.Synchronize());
				return Status::ResourcePreparationFailed;
			};

		for (auto& input : resources.inputs)
		{
			if (input.DeviceData() == nullptr || input.SizeBytes() == 0)
			{
				return failPreparation();
			}

			// 0 으로 채운 입력 텐서로 워밍업
			if (!CheckCuda(
				cudaMemsetAsync(
					input.DeviceData(),
					0,
					input.SizeBytes(),
					stream),
				"cudaMemsetAsync during warmup"))
			{
				return failPreparation();
			}
		}

		// 초기 실행 준비는 Graph 캡처 밖에서 수행
		if (!resources.context->enqueueV3(stream))
		{
			std::fprintf(
				stderr,
				"[VisionInference] TensorRT warmup enqueueV3 failed.\n");

			return failPreparation();
		}

		if (!resources.stream.Synchronize())
		{
			return Status::ResourcePreparationFailed;
		}

		return Status::Ok;
	}

	Status InferenceInstance::PrepareCudaGraph(TensorRTResources& resources) noexcept
	{
		const Status warmupStatus = WarmupExecution(resources);

		if (warmupStatus != Status::Ok)
		{
			return warmupStatus;
		}

		const auto stream = resources.stream.Get();
		cudaGraph_t graph = nullptr;

		const auto failPreparation = [&resources, &graph]() noexcept
			{
				static_cast<void>(resources.stream.Synchronize());

				if (graph != nullptr)
				{
					static_cast<void>(CheckCuda(
						cudaGraphDestroy(graph),
						"cudaGraphDestroy during preparation failure"));

					graph = nullptr;
				}

				static_cast<void>(resources.ResetGraph());
				return Status::ResourcePreparationFailed;
			};

		if (!CheckCuda(
			cudaStreamBeginCapture(
				stream,
				cudaStreamCaptureModeThreadLocal),
			"cudaStreamBeginCapture"))
		{
			return failPreparation();
		}

		// TensorRT가 등록하는 GPU 작업 기록
		const bool enqueued = resources.context->enqueueV3(stream);

		const auto captureStatus = cudaStreamEndCapture(stream, &graph);
		const bool captured = CheckCuda(captureStatus, "cudaStreamEndCapture");

		if (!enqueued)
		{
			std::fprintf(
				stderr,
				"[VisionInference] TensorRT enqueueV3 during capture failed.\n");
		}

		if (!enqueued || !captured || graph == nullptr)
		{
			return failPreparation();
		}

		// 캡처한 작업 구조로 반복 실행 가능한 Graph 를 만든다.
		if (!CheckCuda(
			cudaGraphInstantiate(
				&resources.inferenceGraph,
				graph,
				0),
			"cudaGraphInstantiate"))
		{
			return failPreparation();
		}

		// Graph 가 생성되었으므로 캡처 원본은 삭제
		if (!CheckCuda(
			cudaGraphDestroy(graph),
			"cudaGraphDestroy"))
		{
			return failPreparation();
		}

		graph = nullptr;

		// 그래프 업로드
		if (!CheckCuda(
			cudaGraphUpload(resources.inferenceGraph, stream),
			"cudaGraphUpload"))
		{
			return failPreparation();
		}

		if (!resources.stream.Synchronize())
		{
			return failPreparation();
		}

		return Status::Ok;
	}
}
