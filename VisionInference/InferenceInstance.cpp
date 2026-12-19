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

#include <algorithm> // for std::max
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
		// GPU에는 원본의 행 패딩을 제외한 BGR 픽셀만 저장한다.
		std::size_t SourceImageBytes(const cv::Mat& image) noexcept
		{
			if (image.empty() ||
				image.dims != 2 ||
				image.type() != CV_8UC3 ||
				image.cols <= 0 ||
				image.rows <= 0 ||
				image.step[1] != 3)
			{
				return 0;
			}

			constexpr std::size_t maxSize = (std::numeric_limits<std::size_t>::max)();

			const auto width = static_cast<std::size_t>(image.cols);
			const auto height = static_cast<std::size_t>(image.rows);

			if (width > maxSize / 3)
			{
				return 0;
			}

			const std::size_t rowBytes = width * 3;
			const std::size_t sourceStrideBytes = image.step[0];

			if (sourceStrideBytes < rowBytes ||
				rowBytes > maxSize / height ||
				sourceStrideBytes > maxSize / height)
			{
				return 0;
			}

			return rowBytes * height;
		}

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
		bool dynamicBatch = false; // 엔진 입력의 첫 차원이 동적인지 여부
		BatchMode batchMode = BatchMode::Dynamic;
		bool useInputStream = false;
		bool useOutputStream = false;
		std::size_t maxBatchSize = 1;     // 세션이 허용하는 이미지 수 상한
		std::size_t currentBatchSize = 1; // Context와 텐서에 적용된 이미지 수

		std::unique_ptr<nvinfer1::IRuntime> runtime;
		std::unique_ptr<nvinfer1::ICudaEngine> engine;

		CudaStream inputStream;
		CudaStream inferenceStream;
		CudaStream outputStream;

		[[nodiscard]] bool SynchronizeStreams() const noexcept
		{
			// 한 스트림이 실패해도 나머지 스트림의 완료를 확인한다.
			const bool inputDone = inputStream.Synchronize();
			const bool computeDone = inferenceStream.Synchronize();
			const bool outputDone = outputStream.Synchronize();

			return inputDone && computeDone && outputDone;
		}

#if VI_ENABLE_GPU_TIMING
		// GPU 실행 구간의 경계를 기록한다.
		CudaEvent transferStart;
		// 원본 업로드와 전처리가 번갈아 실행되므로 이미지마다 경계를 보관한다.
		struct ImageEvents
		{
			CudaEvent uploadStart;
			CudaEvent uploaded;
			CudaEvent preprocessStart;
			CudaEvent processed;
		};
		std::vector<ImageEvents> imageEvents;
		CudaEvent cpuInputReady;
		CudaEvent inferenceFinished;
		struct OutputEvents
		{
			CudaEvent postprocessStart;
			CudaEvent processed;
			CudaEvent downloadStart;
			CudaEvent downloaded;
		};
		std::vector<OutputEvents> outputEvents;
#endif

		// GPU 전처리에 사용할 원본 BGR 이미지 저장소
		struct InputSlot
		{
			DeviceBuffer image;	// 원본 BGR 이미지 GPU 메모리
			CudaEvent uploaded;	// H2D 복사가 완료되는 지점
			CudaEvent consumed;	// GPU 전처리가 원본 이미지 사용을 완료하는 지점
			int width = 0;	// 	업로드한 이미지 너비
			int height = 0; // 	업로드한 이미지 높이
			std::size_t strideBytes = 0; // GPU에 패딩 없이 저장한 한 행의 크기
			bool consumedRecorded = false; // 이전 전처리 완료 이벤트 등록 여부
		};
		InputSlot inputSlots[2];

		// 슬롯 수가 0이면 배치 전체를 기존 출력 텐서에서 한 번에 복사한다.
		OutputSlot outputSlots[2];
		std::size_t outputSlotCount = 0;
		std::size_t nextOutputSlot = 0;

		std::span<const cv::Mat> prefetched; // Worker가 보관하는 다음 요청에서 이미 GPU 복사를 등록한 이미지 범위
		std::size_t nextInputSlot = 0;	// 다음에 사용할 버퍼 인덱스

		cudaStream_t UploadStream() const noexcept
		{
			return useInputStream ? inputStream.Get() : inferenceStream.Get();
		}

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

		if ((options.batchMode != BatchMode::Dynamic && options.batchMode != BatchMode::Fixed) ||
			(options.preprocessBackend != ProcessingBackend::Cpu &&
			options.preprocessBackend != ProcessingBackend::Cuda) ||
			(options.postprocessBackend != ProcessingBackend::Cpu &&
            options.postprocessBackend != ProcessingBackend::Cuda))
		{
			return Status::UnsupportedOption;
		}

		if (options.pipelineMode != PipelineMode::Sequential &&
			(!options.UsesInputStream() || options.preprocessBackend != ProcessingBackend::Cuda))
		{
			return Status::UnsupportedOption;
		}

		if (options.UsesOutputStream() &&
			(options.taskKind != TaskKind::Segmentation ||
				options.postprocessBackend != ProcessingBackend::Cuda ||
				options.hostMemoryMode != HostMemoryMode::Pinned))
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
			resources->batchMode = options.batchMode;
			resources->useInputStream = options.UsesInputStream();
			resources->useOutputStream = options.UsesOutputStream();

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

			status = PrepareExecution(*resources, options.hostMemoryMode, task->OutputSlotBytes());

			if (status != Status::Ok)
			{
				return status;
			}

			// 고정 모드는 최대 크기로 설정한 Context를 그대로 워밍업하고 캡처한다.
			if (resources->maxBatchSize > 1)
			{
				status = SetBatchSize(*resources, resources->maxBatchSize);
				if (status == Status::Ok && resources->batchMode == BatchMode::Dynamic)
				{
					status = SetBatchSize(*resources, 1);
				}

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
			if (!m_resources->SynchronizeStreams())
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

	bool InferenceInstance::HasExecutionFailed() const noexcept
	{
		return m_resources && m_resources->executionFailed;
	}

	Status InferenceInstance::Inference(
		std::span<const cv::Mat> images,
		const InferenceOptions& options,
		std::span<TaskResult> results,
		GpuTiming* timing,
		std::span<const cv::Mat> nextImages) noexcept
	{
		auto status = BeginInference(images, options, results, timing, nextImages);
		if (status == Status::Ok)
		{
			status = QueueDownload(images, options, results, timing);
		}
		if (status == Status::Ok)
		{
			status = CompleteDownload(images, options, results, timing);
		}
		return status;
	}

	Status InferenceInstance::FinishWithError(Status status) noexcept
	{
		auto& resources = *m_resources;
		// 실패 후에는 부분 복사 결과를 사용하지 않고 다음 요청이 직접 업로드한다.
		resources.prefetched = {};
		if (!resources.SynchronizeStreams() || status == Status::ExecutionFailed)
		{
			resources.executionFailed = true;

			return Status::ExecutionFailed;
		}

		return status;
	}

	Status InferenceInstance::BeginInference(
		std::span<const cv::Mat> images,
		const InferenceOptions& options,
		std::span<TaskResult> results,
		GpuTiming* timing,
		std::span<const cv::Mat> nextImages) noexcept
	{
		if (timing != nullptr)
		{
			*timing = {};
		}

		if (!IsOpen())
		{
			return Status::ModelNotOpen;
		}

		auto& resources = *m_resources;

		// 정상 경로에서는 전처리 스트림의 uploaded.Wait()가 복사 완료를 보장한다.
		const auto prefetched = resources.prefetched;
		resources.prefetched = {};

		if (!prefetched.empty() && (prefetched.data() != images.data() || prefetched.size() > images.size()))
		{
			return FinishWithError(Status::InvalidArgument);
		}

		if (images.empty() || images.size() != results.size())
		{
			return FinishWithError(Status::InvalidArgument);
		}

		if (resources.executionFailed)
		{
			return FinishWithError(Status::ExecutionFailed);
		}

		const Status optionStatus = ValidateRequest(images.size(), options);

		if (optionStatus != Status::Ok)
		{
			return FinishWithError(optionStatus);
		}

		for (auto& result : results)
		{
			result.Clear();
		}

		if (!CheckCuda(cudaSetDevice(resources.deviceId), "cudaSetDevice during inference"))
		{
			resources.executionFailed = true;
			return FinishWithError(Status::ExecutionFailed);
		}

		const Status batchStatus = SetBatchSize(resources, images.size());
		if (batchStatus != Status::Ok)
		{
			return FinishWithError(batchStatus);
		}

		const bool useGpuPreprocess = resources.preprocessBackend == ProcessingBackend::Cuda;
		const bool overlap = resources.useInputStream;
		const std::size_t slotCount = overlap ? 2 : 1;

		if (!useGpuPreprocess)
		{
			for (std::size_t i = 0; i < images.size(); ++i)
			{
				const auto status = m_task->Preprocess(images[i], resources.inputs, i);
				if (status != Status::Ok)
				{
					return FinishWithError(status);
				}
			}
		}
		else
		{
			// 선행 복사 시 같은 슬롯을 쓸 나머지 이미지의 용량까지 확인해 두었다.
			std::size_t requiredBytes[2]{};
			for (std::size_t i = 0; i < images.size(); ++i)
			{
				// 원본 행 패딩을 제외한 BGR 픽셀의 바이트 수를 계산한다.
				const auto bytes = SourceImageBytes(images[i]);
				if (bytes == 0)
				{
					return FinishWithError(Status::InvalidArgument);
				}

				const auto index = (resources.nextInputSlot + i) % slotCount;
				requiredBytes[index] = (std::max)(requiredBytes[index], bytes);
			}

			for (std::size_t i = 0; i < slotCount; ++i)
			{
				// 용량이 부족한 경우에만 Device Buffer 재할당
				if (requiredBytes[i] && !resources.inputSlots[i].image.EnsureCapacity(requiredBytes[i], resources.deviceId))
				{
					return FinishWithError(Status::ResourcePreparationFailed);
				}
			}
		}

#if VI_ENABLE_GPU_TIMING
		if (timing != nullptr && !resources.transferStart.Record(resources.inferenceStream.Get()))
		{
			return FinishWithError(Status::ExecutionFailed);
		}
#endif

		if (useGpuPreprocess)
		{
			for (std::size_t i = 0; i < images.size(); ++i)
			{
				const auto index = resources.nextInputSlot;
				if (i >= prefetched.size() || timing != nullptr)
				{
					const auto upload = Upload(images[i], index, i, timing != nullptr);
					if (upload != Status::Ok)
					{
						return FinishWithError(upload);
					}
				}

				const auto preprocess = PreprocessUploadedImage(index, i, timing != nullptr);
				if (preprocess != Status::Ok)
				{
					return FinishWithError(preprocess);
				}
				resources.nextInputSlot = (index + 1) % slotCount;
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
						resources.inferenceStream.Get()),
					"input cudaMemcpyAsync"))
				{
					return FinishWithError(Status::ExecutionFailed);
				}
			}
		}

#if VI_ENABLE_GPU_TIMING
		if (timing && !useGpuPreprocess &&
			!resources.cpuInputReady.Record(resources.inferenceStream.Get()))
		{
			return FinishWithError(Status::ExecutionFailed);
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

				return FinishWithError(Status::ExecutionFailed);
			}

			// 현재 입력 텐서의 데이터로 캡처된 추론 작업을 실행한다.
			if (!CheckCuda(
				cudaGraphLaunch(
					resources.inferenceGraph,
					resources.inferenceStream.Get()),
				"cudaGraphLaunch"))
			{
				return FinishWithError(Status::ExecutionFailed);
			}
		}
		else
		{
			// Graph를 사용하지 않으면 기존 TensorRT 실행 경로를 사용한다.
			if (!resources.context->enqueueV3(resources.inferenceStream.Get()))
			{
				std::fprintf(
					stderr,
					"[VisionInference] TensorRT enqueueV3 failed.\n");

				return FinishWithError(Status::ExecutionFailed);
			}
		}

#if VI_ENABLE_GPU_TIMING
		if (timing != nullptr &&
			!resources.inferenceFinished.Record(resources.inferenceStream.Get()))
		{
			return FinishWithError(Status::ExecutionFailed);
		}
#endif
		if (overlap && !timing && nextImages.size() <= resources.maxBatchSize)
		{
			const auto status = Prefetch(nextImages);
			if (status != Status::Ok)
			{
				return FinishWithError(status);
			}
		}

		return Status::Ok;
	}

	Status InferenceInstance::QueueDownload(
		std::span<const cv::Mat> images,
		const InferenceOptions& options,
		std::span<TaskResult> results,
		[[maybe_unused]] GpuTiming* timing) noexcept
	{
		auto& resources = *m_resources;
		const bool useGpuPostprocess = resources.postprocessBackend == ProcessingBackend::Cuda;
		const auto compute = resources.inferenceStream.Get();
		const auto copy = resources.useOutputStream ? resources.outputStream.Get() : compute;

		// 이미지별 결과는 슬롯을 재사용하기 전에 복사를 등록한다.
		const bool perImageDownload = resources.outputSlotCount != 0;
		for (std::size_t i = 0; i < images.size(); ++i)
		{
			auto& slot = resources.outputSlots[resources.nextOutputSlot];
			// 첫 사용에는 기다릴 복사가 없다. 재사용은 직전 D2H가 끝난 뒤 허용한다.
			if (resources.useOutputStream && slot.downloadRecorded && !slot.downloaded.Wait(compute))
			{
				return FinishWithError(Status::ExecutionFailed);
			}
#if VI_ENABLE_GPU_TIMING
			if (timing && resources.useOutputStream && !resources.outputEvents[i].postprocessStart.Record(compute))
			{
				return FinishWithError(Status::ExecutionFailed);
			}
#endif
			if (useGpuPostprocess)
			{
				const Status status = m_task->PostprocessGpu(
					resources.outputs,
					images[i].size(),
					options,
					resources.inferenceStream.Get(),
					i, slot);

				if (status != Status::Ok)
				{
					return FinishWithError(status);
				}
			}

			if (!perImageDownload && i + 1 < images.size())
			{
				continue;
			}

			const std::size_t index = perImageDownload ? i : 0;
#if VI_ENABLE_GPU_TIMING
			auto& events = resources.outputEvents[index];
			if (timing && useGpuPostprocess && !events.processed.Record(resources.inferenceStream.Get()))
			{
				return FinishWithError(Status::ExecutionFailed);
			}
#endif
			if (resources.useOutputStream &&
				(!slot.processed.Record(compute) || !slot.processed.Wait(copy)))
			{
				return FinishWithError(Status::ExecutionFailed);
			}

#if VI_ENABLE_GPU_TIMING
			if (timing && resources.useOutputStream && !events.downloadStart.Record(copy))
			{
				return FinishWithError(Status::ExecutionFailed);
			}
#endif
			const Status status = Download(images[index], results[index], slot);
			if (status != Status::Ok)
			{
				return FinishWithError(status);
			}
#if VI_ENABLE_GPU_TIMING
			if (timing && !events.downloaded.Record(copy))
			{
				return FinishWithError(Status::ExecutionFailed);
			}
#endif
			if (resources.useOutputStream)
			{
				if (!slot.downloaded.Record(copy))
				{
					return FinishWithError(Status::ExecutionFailed);
				}
				slot.downloadRecorded = true;
			}

			if (perImageDownload && ++resources.nextOutputSlot == resources.outputSlotCount)
			{
				resources.nextOutputSlot = 0;
			}
		}

		return Status::Ok;
	}

	Status InferenceInstance::Prefetch(std::span<const cv::Mat> nextImages) noexcept
	{
		auto& resources = *m_resources;
		constexpr std::size_t slotCount = 2;
		for (std::size_t i = 0; i < slotCount && i < nextImages.size(); ++i)
		{
			const auto index = (resources.nextInputSlot + i) % slotCount;
			const auto capacity = resources.inputSlots[index].image.SizeBytes();
			bool fits = true;

			for (auto j = i; j < nextImages.size(); j += slotCount)
			{
				const auto bytes = SourceImageBytes(nextImages[j]);
				if (bytes == 0 || bytes > capacity)
				{
					fits = false;
					break;
				}
			}

			// 추론 중에는 재할당하지 않는다. 남은 이미지는 다음 요청에서 처리한다.
			if (!fits)
			{
				break;
			}

			const auto status = Upload(nextImages[i], index, i, false);
			if (status != Status::Ok)
			{
				// 선행 복사는 선택 작업이다. 모든 스트림이 정상 종료된 경우에만
				// 현재 결과를 계속 처리하고 다음 요청은 일반 업로드로 재시도한다.
				resources.prefetched = {};
				if (!resources.SynchronizeStreams())
				{
					return Status::ExecutionFailed;
				}

				break;
			}
			resources.prefetched = nextImages.first(i + 1);
		}
		return Status::Ok;
	}

	Status InferenceInstance::Download(
		const cv::Mat& image,
		TaskResult& result,
		const OutputSlot& slot) noexcept
	{
		auto& resources = *m_resources;
		const auto stream = resources.useOutputStream ? resources.outputStream.Get() : resources.inferenceStream.Get();
		return m_task->Download(resources.outputs, image.size(), result, stream, slot);
	}

	Status InferenceInstance::CompleteDownload(
		std::span<const cv::Mat> images,
		const InferenceOptions& options,
		std::span<TaskResult> results,
		[[maybe_unused]] GpuTiming* timing) noexcept
	{
		auto& resources = *m_resources;
		// 다음 요청의 추론까지 기다리지 않도록 복사를 등록한 스트림만 회수한다.
		auto& stream = resources.useOutputStream ? resources.outputStream : resources.inferenceStream;
		if (!stream.Synchronize())
		{
			return FinishWithError(Status::ExecutionFailed);
		}

		// 다음 요청 처리 중 스트림 오류가 확인되면 미완료 결과도 공개하지 않는다.
		if (resources.executionFailed)
		{
			return Status::ExecutionFailed;
		}

#if VI_ENABLE_GPU_TIMING
		const bool useGpuPreprocess = resources.preprocessBackend == ProcessingBackend::Cuda;
		const bool useGpuPostprocess = resources.postprocessBackend == ProcessingBackend::Cuda;
		const bool overlap = resources.useInputStream;
		const bool perImageDownload = resources.outputSlotCount != 0;
		GpuTiming measured;

		if (timing != nullptr)
		{
			const CudaEvent* inputReady = &resources.transferStart;
			if (useGpuPreprocess)
			{
				for (std::size_t i = 0; i < images.size(); ++i)
				{
					const auto& events = resources.imageEvents[i];
					float uploadMs = 0.0f;
					float preprocessMs = 0.0f;

					// 스트림이 다르면 구간이 겹칠 수 있으므로 각각 같은 스트림에서 측정한다.
					const auto& uploadStart = overlap ? events.uploadStart : *inputReady;
					const auto& preprocessStart = overlap ? events.preprocessStart : events.uploaded;

					if (!uploadStart.ElapsedMilliseconds(events.uploaded, uploadMs) ||
						!preprocessStart.ElapsedMilliseconds(events.processed, preprocessMs))
					{
						return FinishWithError(Status::ExecutionFailed);
					}

					measured.hostToDeviceMs += uploadMs;
					measured.preprocessMs += preprocessMs;
					inputReady = &events.processed;
				}
			}
			else
			{
				inputReady = &resources.cpuInputReady;
				if (!resources.transferStart.ElapsedMilliseconds(*inputReady, measured.hostToDeviceMs))
				{
					return FinishWithError(Status::ExecutionFailed);
				}
			}

			if (!inputReady->ElapsedMilliseconds(resources.inferenceFinished, measured.inferenceMs))
			{
				return FinishWithError(Status::ExecutionFailed);
			}

			const CudaEvent* start = &resources.inferenceFinished;
			const std::size_t downloadCount = perImageDownload ? images.size() : 1;
			for (std::size_t i = 0; i < downloadCount; ++i)
			{
				const auto& events = resources.outputEvents[i];
				float elapsed = 0.0f;
				if (useGpuPostprocess)
				{
					// 슬롯 대기와 스트림 간 의존성은 각 구간의 시작 이벤트 앞에 둔다.
					if (resources.useOutputStream)
					{
						start = &events.postprocessStart;
					}
					if (!start->ElapsedMilliseconds(events.processed, elapsed))
					{
						return FinishWithError(Status::ExecutionFailed);
					}

					measured.postprocessMs += elapsed;
					start = resources.useOutputStream ? &events.downloadStart : &events.processed;
				}

				if (!start->ElapsedMilliseconds(events.downloaded, elapsed))
				{
					return FinishWithError(Status::ExecutionFailed);
				}

				measured.deviceToHostMs += elapsed;
				start = &events.downloaded;
			}

			measured.valid = true;
		}
#endif

		for (std::size_t i = 0; i < images.size(); ++i)
		{
			const auto status = m_task->Postprocess(
				resources.outputs,
				images[i].size(),
				options,
				results[i],
				i);

			if (status != Status::Ok)
			{
				return FinishWithError(status);
			}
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

	Status InferenceInstance::ValidateRequest(std::size_t batchSize, const InferenceOptions& options) const noexcept
	{
		if (!IsOpen())
		{
			return Status::ModelNotOpen;
		}

		// 접수 스레드에서는 Worker가 변경하는 currentBatchSize를 읽지 않는다.
		if (batchSize == 0 || 
			batchSize > m_resources->maxBatchSize ||
			(m_resources->batchMode == BatchMode::Fixed && batchSize != m_resources->maxBatchSize))
		{
			return Status::InvalidArgument;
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

	Status InferenceInstance::Upload(
		const cv::Mat& image,
		std::size_t slotIndex,
		[[maybe_unused]] std::size_t imageIndex, // for timing
		[[maybe_unused]] bool measure) noexcept  // for timing
	{
		auto& resources = *m_resources;
		auto& slot = resources.inputSlots[slotIndex];
		auto& source = slot.image;
		const auto stream = resources.UploadStream();
		const bool overlap = resources.useInputStream;

		const auto height = static_cast<std::size_t>(image.rows);
		const auto rowBytes = static_cast<std::size_t>(image.cols) * 3;
		const auto sourceStrideBytes = image.step[0];
		const auto requiredBytes = rowBytes * height;

		if (!source.Data() || source.SizeBytes() < requiredBytes)
		{
			return Status::ResourcePreparationFailed;
		}

		// 같은 슬롯을 다시 쓰기 전에 마지막으로 등록한 전처리가 읽기를 끝내야 한다.
		if (overlap && slot.consumedRecorded && !slot.consumed.Wait(stream))
		{
			return Status::ExecutionFailed;
		}

#if VI_ENABLE_GPU_TIMING
		if (measure && overlap && !resources.imageEvents[imageIndex].uploadStart.Record(stream))
		{
			return Status::ExecutionFailed;
		}
#endif
		cudaError_t copyStatus = cudaSuccess;

		if (sourceStrideBytes == rowBytes)
		{
			// 원본과 대상 모두 행 사이에 패딩이 없어 전체를 한 번에 복사한다.
			copyStatus = cudaMemcpyAsync(
				source.Data(),
				image.data,
				requiredBytes,
				cudaMemcpyHostToDevice,
				stream);
		}
		else
		{
			// 원본의 패딩을 제외한 유효 픽셀만 연속된 GPU 버퍼로 복사한다.
			copyStatus = cudaMemcpy2DAsync(
				source.Data(),
				rowBytes,
				image.data,
				sourceStrideBytes,
				rowBytes,
				height,
				cudaMemcpyHostToDevice,
				stream);
		}

		if (!CheckCuda(copyStatus, "source image upload"))
		{
			return Status::ExecutionFailed;
		}

#if VI_ENABLE_GPU_TIMING
		if (measure && !resources.imageEvents[imageIndex].uploaded.Record(stream))
		{
			return Status::ExecutionFailed;
		}
#endif
		if (overlap && !slot.uploaded.Record(stream))
		{
			return Status::ExecutionFailed;
		}

		// 전처리에서는 원본 cv::Mat을 다시 참조하지 않는다.
		slot.width = image.cols;
		slot.height = image.rows;
		slot.strideBytes = rowBytes;
		return Status::Ok;
	}

	Status InferenceInstance::PreprocessUploadedImage(
		std::size_t slotIndex,
		std::size_t imageIndex,
		[[maybe_unused]] bool measure) noexcept
	{
		auto& resources = *m_resources;
		auto& slot = resources.inputSlots[slotIndex];
		const auto stream = resources.inferenceStream.Get();
		const bool overlap = resources.useInputStream;

		if (overlap && !slot.uploaded.Wait(stream))
		{
			return Status::ExecutionFailed;
		}

#if VI_ENABLE_GPU_TIMING
		if (measure && overlap && !resources.imageEvents[imageIndex].preprocessStart.Record(stream))
		{
			return Status::ExecutionFailed;
		}
#endif
		const auto status = m_task->PreprocessGpu(
			static_cast<const unsigned char*>(slot.image.Data()),
			slot.strideBytes,
			slot.width, 
			slot.height,
			resources.inputs, 
			stream, 
			imageIndex);

		if (status != Status::Ok)
		{
			return status;
		}

		if (overlap)
		{
			if (!slot.consumed.Record(stream))
			{
				return Status::ExecutionFailed;
			}
			slot.consumedRecorded = true;
		}

#if VI_ENABLE_GPU_TIMING
		if (measure && !resources.imageEvents[imageIndex].processed.Record(stream))
		{
			return Status::ExecutionFailed;
		}
#endif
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
			(resources.batchMode == BatchMode::Dynamic && resources.maxBatchSize > 1 && resources.useCudaGraph))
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

	Status InferenceInstance::PrepareExecution(
		TensorRTResources& resources,
		HostMemoryMode hostMemoryMode,
		std::size_t slotBytes)
	{
		if (!resources.context ||
			resources.deviceId < 0 ||
			resources.inputs.empty() ||
			resources.outputs.empty() ||
			resources.inferenceStream.Get() != nullptr ||
			resources.inputStream.Get() != nullptr ||
			resources.outputStream.Get() != nullptr)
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

		if (!resources.inferenceStream.Create(resources.deviceId))
		{
			return Status::ResourcePreparationFailed;
		}

		if (resources.useInputStream &&
			!resources.inputStream.Create(resources.deviceId))
		{
			return Status::ResourcePreparationFailed;
		}

		if (resources.useOutputStream && !resources.outputStream.Create(resources.deviceId))
		{
			return Status::ResourcePreparationFailed;
		}

		if (slotBytes != 0)
		{
			resources.outputSlotCount = resources.useOutputStream ? 2 : 1;
			for (std::size_t i = 0; i < resources.outputSlotCount; ++i)
			{
				if (!resources.outputSlots[i].Allocate(slotBytes, resources.deviceId, resources.useOutputStream))
				{
					return Status::ResourcePreparationFailed;
				}
			}
		}

		if (resources.useInputStream)
		{
			for (auto& source : resources.inputSlots)
			{
				if (!source.uploaded.Create(resources.deviceId, false) ||
					!source.consumed.Create(resources.deviceId, false))
				{
					return Status::ResourcePreparationFailed;
				}
			}
		}

#if VI_ENABLE_GPU_TIMING
		if (resources.preprocessBackend == ProcessingBackend::Cuda)
		{
			resources.imageEvents = std::vector<TensorRTResources::ImageEvents>(resources.maxBatchSize);
			for (auto& events : resources.imageEvents)
			{
				if (resources.useInputStream &&
					(!events.uploadStart.Create(resources.deviceId) || !events.preprocessStart.Create(resources.deviceId)))
				{
					return Status::ResourcePreparationFailed;
				}
				if (!events.uploaded.Create(resources.deviceId) || !events.processed.Create(resources.deviceId))
				{
					return Status::ResourcePreparationFailed;
				}
			}
		}

		const bool gpuPostprocess = resources.postprocessBackend == ProcessingBackend::Cuda;
		resources.outputEvents = std::vector<TensorRTResources::OutputEvents>(gpuPostprocess ? resources.maxBatchSize : 1);
		for (auto& events : resources.outputEvents)
		{
			if (!events.downloaded.Create(resources.deviceId) ||
				(gpuPostprocess && !events.processed.Create(resources.deviceId)) ||
				(resources.useOutputStream &&
					(!events.postprocessStart.Create(resources.deviceId) || !events.downloadStart.Create(resources.deviceId))))
			{
				return Status::ResourcePreparationFailed;
			}
		}

		if (!resources.transferStart.Create(resources.deviceId) ||
			!resources.cpuInputReady.Create(resources.deviceId) ||
			!resources.inferenceFinished.Create(resources.deviceId))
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
			resources.inferenceStream.Get() == nullptr ||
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

		const auto stream = resources.inferenceStream.Get();

		const auto failPreparation = [&resources]() noexcept
			{
				static_cast<void>(resources.inferenceStream.Synchronize());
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

		if (!resources.inferenceStream.Synchronize())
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

		const auto stream = resources.inferenceStream.Get();
		cudaGraph_t graph = nullptr;

		const auto failPreparation = [&resources, &graph]() noexcept
			{
				static_cast<void>(resources.inferenceStream.Synchronize());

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

		if (!resources.inferenceStream.Synchronize())
		{
			return failPreparation();
		}

		return Status::Ok;
	}
}
