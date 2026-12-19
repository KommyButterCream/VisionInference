#include "InferenceInstance.h"

#include "Buffers.h"
#include "InferenceInterface.h"
#include "ClassificationTask.h"
#include "DetectionTask.h"
#include "SegmentationTask.h"
#include "VisionInferenceConfig.h"

#include <cuda_runtime_api.h> // for cudaError_t, cudaSuccess, cudaGetDeviceCount, cudaSetDevice, cudaMemcpyAsync, cudaMemcpy2DAsync, cudaMemcpyHostToDevice, cudaMemsetAsync, cudaGraph_t, cudaGraphExec_t, cudaGraphExecDestroy, cudaStreamBeginCapture, cudaStreamCaptureModeThreadLocal, cudaStreamEndCapture, cudaGraphInstantiate, cudaGraphDestroy, cudaGraphUpload, cudaGraphLaunch
#include <NvInferRuntime.h> // for nvinfer1::ILogger, nvinfer1::IRuntime, nvinfer1::ICudaEngine, nvinfer1::IExecutionContext

#include <algorithm> // for std::max
#include <cstddef> // for std::size_t
#include <cstdint> // for std::int32_t, std::int64_t
#include <cstdio> // for std::fprintf, stderr
#include <exception> // for std::exception
#include <filesystem> // for std::filesystem::path
#include <fstream> // for std::ifstream
#include <ios> // for std::ios, std::streamoff, std::streamsize
#include <limits> // for std::numeric_limits
#include <memory> // for std::unique_ptr, std::make_unique
#include <new> // for std::bad_alloc
#include <span> // for std::span
#include <utility> // for std::cmp_greater, std::move
#include <vector> // for std::vector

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
			if (image.empty() || image.dims != 2 || image.type() != CV_8UC3 || image.cols <= 0 || image.rows <= 0 ||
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

			if (sourceStrideBytes < rowBytes || rowBytes > maxSize / height || sourceStrideBytes > maxSize / height)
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
		std::int32_t m_deviceId = -1;

		bool m_executionFailed = false;
		bool m_dynamicBatch = false; // 엔진 입력의 첫 차원이 동적인지 여부
		BatchMode m_batchMode = BatchMode::Dynamic;
		bool m_useInputStream = false;
		bool m_useOutputStream = false;
		std::size_t m_maxBatchSize = 1; // 세션이 허용하는 이미지 수 상한
		std::size_t m_currentBatchSize = 1; // Context와 텐서에 적용된 이미지 수

		std::unique_ptr<nvinfer1::IRuntime> m_runtime;
		std::unique_ptr<nvinfer1::ICudaEngine> m_engine;

		CudaStream m_inputStream;
		CudaStream m_inferenceStream;
		CudaStream m_outputStream;

		[[nodiscard]] bool SynchronizeStreams() const noexcept
		{
			// 한 스트림이 실패해도 나머지 스트림의 완료를 확인한다.
			const bool inputDone = m_inputStream.Synchronize();
			const bool computeDone = m_inferenceStream.Synchronize();
			const bool outputDone = m_outputStream.Synchronize();

			return inputDone && computeDone && outputDone;
		}

#if VI_ENABLE_GPU_TIMING
		// GPU 실행 구간의 경계를 기록한다.
		CudaEvent m_transferStart;

		// 원본 업로드와 전처리가 번갈아 실행되므로 이미지마다 경계를 보관한다.
		struct ImageEvents
		{
			CudaEvent m_uploadStart;
			CudaEvent m_uploaded;
			CudaEvent m_preprocessStart;
			CudaEvent m_processed;
		};

		std::vector<ImageEvents> m_imageEvents;
		CudaEvent m_cpuInputReady;
		CudaEvent m_inferenceFinished;

		struct OutputEvents
		{
			CudaEvent m_postprocessStart;
			CudaEvent m_processed;
			CudaEvent m_downloadStart;
			CudaEvent m_downloaded;
		};

		std::vector<OutputEvents> m_outputEvents;
#endif

		// GPU 전처리에 사용할 원본 BGR 이미지 저장소
		struct InputSlot
		{
			DeviceBuffer m_image; // 원본 BGR 이미지 GPU 메모리
			CudaEvent m_uploaded; // H2D 복사가 완료되는 지점
			CudaEvent m_consumed; // GPU 전처리가 원본 이미지 사용을 완료하는 지점
			int m_width = 0; // 	업로드한 이미지 너비
			int m_height = 0; // 	업로드한 이미지 높이
			std::size_t m_strideBytes = 0; // GPU에 패딩 없이 저장한 한 행의 크기
			bool m_consumedRecorded = false; // 이전 전처리 완료 이벤트 등록 여부
		};

		InputSlot m_inputSlots[2];

		// 슬롯 수가 0이면 배치 전체를 기존 출력 텐서에서 한 번에 복사한다.
		OutputSlot m_outputSlots[2];
		std::size_t m_outputSlotCount = 0;
		std::size_t m_nextOutputSlot = 0;

		std::span<const cv::Mat> m_prefetched; // Worker가 보관하는 다음 요청에서 이미 GPU 복사를 등록한 이미지 범위
		std::size_t m_nextInputSlot = 0; // 다음에 사용할 버퍼 인덱스

		cudaStream_t UploadStream() const noexcept
		{
			return m_useInputStream ? m_inputStream.Get() : m_inferenceStream.Get();
		}

		std::vector<TensorBuffer> m_inputs;
		std::vector<TensorBuffer> m_outputs;

		ProcessingBackend m_preprocessBackend = ProcessingBackend::Cpu;
		ProcessingBackend m_postprocessBackend = ProcessingBackend::Cpu;

		bool m_useCudaGraph = false;

		std::unique_ptr<nvinfer1::IExecutionContext> m_context;

		cudaGraphExec_t m_inferenceGraph = nullptr;

		~TensorRTResources() noexcept
		{
			// context와 입출력 버퍼가 소멸하기 전에 Graph를 해제한다.
			static_cast<void>(ResetGraph());
		}

		[[nodiscard]] bool ResetGraph() noexcept
		{
			if (m_inferenceGraph == nullptr)
			{
				return true;
			}

			if (!CheckCuda(cudaSetDevice(m_deviceId), "cudaSetDevice during graph reset"))
			{
				return false;
			}

			if (!CheckCuda(cudaGraphExecDestroy(m_inferenceGraph), "cudaGraphExecDestroy"))
			{
				return false;
			}

			m_inferenceGraph = nullptr;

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

		if (options.taskKind != TaskKind::Classification && options.taskKind != TaskKind::Detection &&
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
		    (options.taskKind != TaskKind::Segmentation || options.postprocessBackend != ProcessingBackend::Cuda ||
		        options.hostMemoryMode != HostMemoryMode::Pinned))
		{
			return Status::UnsupportedOption;
		}

		if (options.hostMemoryMode != HostMemoryMode::Pageable && options.hostMemoryMode != HostMemoryMode::Pinned)
		{
			return Status::UnsupportedOption;
		}

		try
		{
			auto resources = std::make_unique<TensorRTResources>();

			resources->m_preprocessBackend = options.preprocessBackend;
			resources->m_postprocessBackend = options.postprocessBackend;
			resources->m_useCudaGraph = options.useCudaGraph;
			resources->m_maxBatchSize = options.maxBatchSize;
			resources->m_batchMode = options.batchMode;
			resources->m_useInputStream = options.UsesInputStream();
			resources->m_useOutputStream = options.UsesOutputStream();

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

			status = task->Configure(resources->m_inputs, resources->m_outputs, options);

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
			if (resources->m_maxBatchSize > 1)
			{
				status = SetBatchSize(*resources, resources->m_maxBatchSize);
				if (status == Status::Ok && resources->m_batchMode == BatchMode::Dynamic)
				{
					status = SetBatchSize(*resources, 1);
				}

				if (status != Status::Ok)
				{
					return status;
				}
			}

			if (resources->m_useCudaGraph)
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
			std::fprintf(stderr, "[VisionInference] Open allocation failed: %s\n", exception.what());

			return Status::OutOfMemory;
		}
		catch (const std::exception& exception)
		{
			std::fprintf(stderr, "[VisionInference] Open failed: %s\n", exception.what());

			return Status::InternalError;
		}
		catch (...)
		{
			std::fprintf(stderr, "[VisionInference] Open failed: unknown exception.\n");

			return Status::InternalError;
		}
	}

	Status InferenceInstance::Close() noexcept
	{
		Status status = Status::Ok;

		if (m_resources)
		{
			if (m_resources->m_deviceId >= 0)
			{
				if (!CheckCuda(cudaSetDevice(m_resources->m_deviceId), "cudaSetDevice during model close"))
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
		return m_resources && m_resources->m_executionFailed;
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
		if (batchSize == 0 || batchSize > m_resources->m_maxBatchSize ||
		    (m_resources->m_batchMode == BatchMode::Fixed && batchSize != m_resources->m_maxBatchSize))
		{
			return Status::InvalidArgument;
		}

		return m_task->ValidateOptions(options);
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
		const auto prefetched = resources.m_prefetched;
		resources.m_prefetched = {};

		if (!prefetched.empty() && (prefetched.data() != images.data() || prefetched.size() > images.size()))
		{
			return FinishWithError(Status::InvalidArgument);
		}

		if (images.empty() || images.size() != results.size())
		{
			return FinishWithError(Status::InvalidArgument);
		}

		if (resources.m_executionFailed)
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

		if (!CheckCuda(cudaSetDevice(resources.m_deviceId), "cudaSetDevice during inference"))
		{
			resources.m_executionFailed = true;

			return FinishWithError(Status::ExecutionFailed);
		}

		const Status batchStatus = SetBatchSize(resources, images.size());
		if (batchStatus != Status::Ok)
		{
			return FinishWithError(batchStatus);
		}

		const bool useGpuPreprocess = resources.m_preprocessBackend == ProcessingBackend::Cuda;
		const bool overlap = resources.m_useInputStream;
		const std::size_t slotCount = overlap ? 2 : 1;

		if (!useGpuPreprocess)
		{
			for (std::size_t i = 0; i < images.size(); ++i)
			{
				const auto status = m_task->Preprocess(images[i], resources.m_inputs, i);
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

				const auto index = (resources.m_nextInputSlot + i) % slotCount;
				requiredBytes[index] = (std::max)(requiredBytes[index], bytes);
			}

			for (std::size_t i = 0; i < slotCount; ++i)
			{
				// 용량이 부족한 경우에만 Device Buffer 재할당
				if (requiredBytes[i] &&
				    !resources.m_inputSlots[i].m_image.EnsureCapacity(requiredBytes[i], resources.m_deviceId))
				{
					return FinishWithError(Status::ResourcePreparationFailed);
				}
			}
		}

#if VI_ENABLE_GPU_TIMING
		if (timing != nullptr && !resources.m_transferStart.Record(resources.m_inferenceStream.Get()))
		{
			return FinishWithError(Status::ExecutionFailed);
		}
#endif

		if (useGpuPreprocess)
		{
			for (std::size_t i = 0; i < images.size(); ++i)
			{
				const auto index = resources.m_nextInputSlot;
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
				resources.m_nextInputSlot = (index + 1) % slotCount;
			}
		}
		else
		{
			for (auto& input : resources.m_inputs)
			{
				if (!CheckCuda(
				        cudaMemcpyAsync(
				            input.DeviceData(),
				            input.Host().data(),
				            input.SizeBytes(),
				            cudaMemcpyHostToDevice,
				            resources.m_inferenceStream.Get()),
				        "input cudaMemcpyAsync"))
				{
					return FinishWithError(Status::ExecutionFailed);
				}
			}
		}

#if VI_ENABLE_GPU_TIMING
		if (timing && !useGpuPreprocess && !resources.m_cpuInputReady.Record(resources.m_inferenceStream.Get()))
		{
			return FinishWithError(Status::ExecutionFailed);
		}
#endif

		if (resources.m_useCudaGraph)
		{
			// Graph 사용을 요청했다면 Open에서 실행 Graph가 준비되어 있어야 한다.
			if (resources.m_inferenceGraph == nullptr)
			{
				std::fprintf(stderr, "[VisionInference] CUDA Graph is not prepared.\n");

				return FinishWithError(Status::ExecutionFailed);
			}

			// 현재 입력 텐서의 데이터로 캡처된 추론 작업을 실행한다.
			if (!CheckCuda(
			        cudaGraphLaunch(resources.m_inferenceGraph, resources.m_inferenceStream.Get()),
			        "cudaGraphLaunch"))
			{
				return FinishWithError(Status::ExecutionFailed);
			}
		}
		else
		{
			// Graph를 사용하지 않으면 기존 TensorRT 실행 경로를 사용한다.
			if (!resources.m_context->enqueueV3(resources.m_inferenceStream.Get()))
			{
				std::fprintf(stderr, "[VisionInference] TensorRT enqueueV3 failed.\n");

				return FinishWithError(Status::ExecutionFailed);
			}
		}

#if VI_ENABLE_GPU_TIMING
		if (timing != nullptr && !resources.m_inferenceFinished.Record(resources.m_inferenceStream.Get()))
		{
			return FinishWithError(Status::ExecutionFailed);
		}
#endif
		if (overlap && !timing && nextImages.size() <= resources.m_maxBatchSize)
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
		const bool useGpuPostprocess = resources.m_postprocessBackend == ProcessingBackend::Cuda;
		const auto compute = resources.m_inferenceStream.Get();
		const auto copy = resources.m_useOutputStream ? resources.m_outputStream.Get() : compute;

		// 이미지별 결과는 슬롯을 재사용하기 전에 복사를 등록한다.
		const bool perImageDownload = resources.m_outputSlotCount != 0;
		for (std::size_t i = 0; i < images.size(); ++i)
		{
			auto& slot = resources.m_outputSlots[resources.m_nextOutputSlot];
			// 첫 사용에는 기다릴 복사가 없다. 재사용은 직전 D2H가 끝난 뒤 허용한다.
			if (resources.m_useOutputStream && slot.m_downloadRecorded && !slot.m_downloaded.Wait(compute))
			{
				return FinishWithError(Status::ExecutionFailed);
			}
#if VI_ENABLE_GPU_TIMING
			if (timing && resources.m_useOutputStream &&
			    !resources.m_outputEvents[i].m_postprocessStart.Record(compute))
			{
				return FinishWithError(Status::ExecutionFailed);
			}
#endif
			if (useGpuPostprocess)
			{
				const Status status = m_task->PostprocessGpu(
				    resources.m_outputs,
				    images[i].size(),
				    options,
				    resources.m_inferenceStream.Get(),
				    i,
				    slot);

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
			auto& events = resources.m_outputEvents[index];
			if (timing && useGpuPostprocess && !events.m_processed.Record(resources.m_inferenceStream.Get()))
			{
				return FinishWithError(Status::ExecutionFailed);
			}
#endif
			if (resources.m_useOutputStream && (!slot.m_processed.Record(compute) || !slot.m_processed.Wait(copy)))
			{
				return FinishWithError(Status::ExecutionFailed);
			}

#if VI_ENABLE_GPU_TIMING
			if (timing && resources.m_useOutputStream && !events.m_downloadStart.Record(copy))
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
			if (timing && !events.m_downloaded.Record(copy))
			{
				return FinishWithError(Status::ExecutionFailed);
			}
#endif
			if (resources.m_useOutputStream)
			{
				if (!slot.m_downloaded.Record(copy))
				{
					return FinishWithError(Status::ExecutionFailed);
				}
				slot.m_downloadRecorded = true;
			}

			if (perImageDownload && ++resources.m_nextOutputSlot == resources.m_outputSlotCount)
			{
				resources.m_nextOutputSlot = 0;
			}
		}

		return Status::Ok;
	}

	Status InferenceInstance::FinishWithError(Status status) noexcept
	{
		auto& resources = *m_resources;
		// 실패 후에는 부분 복사 결과를 사용하지 않고 다음 요청이 직접 업로드한다.
		resources.m_prefetched = {};
		if (!resources.SynchronizeStreams() || status == Status::ExecutionFailed)
		{
			resources.m_executionFailed = true;

			return Status::ExecutionFailed;
		}

		return status;
	}

	Status InferenceInstance::PrepareEngine(
	    const std::filesystem::path& enginePath,
	    int deviceId,
	    TensorRTResources& resources)
	{
		if (resources.m_runtime || resources.m_engine || resources.m_context)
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

		resources.m_deviceId = deviceId;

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

		resources.m_runtime.reset(nvinfer1::createInferRuntime(GetTensorRTLogger()));

		if (!resources.m_runtime)
		{
			return Status::ResourcePreparationFailed;
		}

		resources.m_engine.reset(resources.m_runtime->deserializeCudaEngine(engineData.data(), engineData.size()));

		if (!resources.m_engine)
		{
			return Status::ModelOpenFailed;
		}

		resources.m_context.reset(resources.m_engine->createExecutionContext());

		if (!resources.m_context)
		{
			return Status::ResourcePreparationFailed;
		}

		return Status::Ok;
	}

	Status InferenceInstance::Upload(
	    const cv::Mat& image,
	    std::size_t slotIndex,
	    [[maybe_unused]] std::size_t imageIndex, // for timing
	    [[maybe_unused]] bool measure) noexcept // for timing
	{
		auto& resources = *m_resources;
		auto& slot = resources.m_inputSlots[slotIndex];
		auto& source = slot.m_image;
		const auto stream = resources.UploadStream();
		const bool overlap = resources.m_useInputStream;

		const auto height = static_cast<std::size_t>(image.rows);
		const auto rowBytes = static_cast<std::size_t>(image.cols) * 3;
		const auto sourceStrideBytes = image.step[0];
		const auto requiredBytes = rowBytes * height;

		if (!source.Data() || source.SizeBytes() < requiredBytes)
		{
			return Status::ResourcePreparationFailed;
		}

		// 같은 슬롯을 다시 쓰기 전에 마지막으로 등록한 전처리가 읽기를 끝내야 한다.
		if (overlap && slot.m_consumedRecorded && !slot.m_consumed.Wait(stream))
		{
			return Status::ExecutionFailed;
		}

#if VI_ENABLE_GPU_TIMING
		if (measure && overlap && !resources.m_imageEvents[imageIndex].m_uploadStart.Record(stream))
		{
			return Status::ExecutionFailed;
		}
#endif
		cudaError_t copyStatus = cudaSuccess;

		if (sourceStrideBytes == rowBytes)
		{
			// 원본과 대상 모두 행 사이에 패딩이 없어 전체를 한 번에 복사한다.
			copyStatus = cudaMemcpyAsync(source.Data(), image.data, requiredBytes, cudaMemcpyHostToDevice, stream);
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
		if (measure && !resources.m_imageEvents[imageIndex].m_uploaded.Record(stream))
		{
			return Status::ExecutionFailed;
		}
#endif
		if (overlap && !slot.m_uploaded.Record(stream))
		{
			return Status::ExecutionFailed;
		}

		// 전처리에서는 원본 cv::Mat을 다시 참조하지 않는다.
		slot.m_width = image.cols;
		slot.m_height = image.rows;
		slot.m_strideBytes = rowBytes;

		return Status::Ok;
	}

	Status InferenceInstance::Prefetch(std::span<const cv::Mat> nextImages) noexcept
	{
		auto& resources = *m_resources;
		constexpr std::size_t slotCount = 2;
		for (std::size_t i = 0; i < slotCount && i < nextImages.size(); ++i)
		{
			const auto index = (resources.m_nextInputSlot + i) % slotCount;
			const auto capacity = resources.m_inputSlots[index].m_image.SizeBytes();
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
				resources.m_prefetched = {};
				if (!resources.SynchronizeStreams())
				{
					return Status::ExecutionFailed;
				}

				break;
			}
			resources.m_prefetched = nextImages.first(i + 1);
		}
		return Status::Ok;
	}

	Status InferenceInstance::Download(const cv::Mat& image, TaskResult& result, const OutputSlot& slot) noexcept
	{
		auto& resources = *m_resources;
		const auto stream =
		    resources.m_useOutputStream ? resources.m_outputStream.Get() : resources.m_inferenceStream.Get();

		return m_task->Download(resources.m_outputs, image.size(), result, stream, slot);
	}

	Status InferenceInstance::CompleteDownload(
	    std::span<const cv::Mat> images,
	    const InferenceOptions& options,
	    std::span<TaskResult> results,
	    [[maybe_unused]] GpuTiming* timing) noexcept
	{
		auto& resources = *m_resources;
		// 다음 요청의 추론까지 기다리지 않도록 복사를 등록한 스트림만 회수한다.
		auto& stream = resources.m_useOutputStream ? resources.m_outputStream : resources.m_inferenceStream;
		if (!stream.Synchronize())
		{
			return FinishWithError(Status::ExecutionFailed);
		}

		// 다음 요청 처리 중 스트림 오류가 확인되면 미완료 결과도 공개하지 않는다.
		if (resources.m_executionFailed)
		{
			return Status::ExecutionFailed;
		}

#if VI_ENABLE_GPU_TIMING
		const bool useGpuPreprocess = resources.m_preprocessBackend == ProcessingBackend::Cuda;
		const bool useGpuPostprocess = resources.m_postprocessBackend == ProcessingBackend::Cuda;
		const bool overlap = resources.m_useInputStream;
		const bool perImageDownload = resources.m_outputSlotCount != 0;
		GpuTiming measured;

		if (timing != nullptr)
		{
			const CudaEvent* inputReady = &resources.m_transferStart;
			if (useGpuPreprocess)
			{
				for (std::size_t i = 0; i < images.size(); ++i)
				{
					const auto& events = resources.m_imageEvents[i];
					float uploadMs = 0.0f;
					float preprocessMs = 0.0f;

					// 스트림이 다르면 구간이 겹칠 수 있으므로 각각 같은 스트림에서 측정한다.
					const auto& uploadStart = overlap ? events.m_uploadStart : *inputReady;
					const auto& preprocessStart = overlap ? events.m_preprocessStart : events.m_uploaded;

					if (!uploadStart.ElapsedMilliseconds(events.m_uploaded, uploadMs) ||
					    !preprocessStart.ElapsedMilliseconds(events.m_processed, preprocessMs))
					{
						return FinishWithError(Status::ExecutionFailed);
					}

					measured.m_hostToDeviceMs += uploadMs;
					measured.m_preprocessMs += preprocessMs;
					inputReady = &events.m_processed;
				}
			}
			else
			{
				inputReady = &resources.m_cpuInputReady;
				if (!resources.m_transferStart.ElapsedMilliseconds(*inputReady, measured.m_hostToDeviceMs))
				{
					return FinishWithError(Status::ExecutionFailed);
				}
			}

			if (!inputReady->ElapsedMilliseconds(resources.m_inferenceFinished, measured.m_inferenceMs))
			{
				return FinishWithError(Status::ExecutionFailed);
			}

			const CudaEvent* start = &resources.m_inferenceFinished;
			const std::size_t downloadCount = perImageDownload ? images.size() : 1;
			for (std::size_t i = 0; i < downloadCount; ++i)
			{
				const auto& events = resources.m_outputEvents[i];
				float elapsed = 0.0f;
				if (useGpuPostprocess)
				{
					// 슬롯 대기와 스트림 간 의존성은 각 구간의 시작 이벤트 앞에 둔다.
					if (resources.m_useOutputStream)
					{
						start = &events.m_postprocessStart;
					}
					if (!start->ElapsedMilliseconds(events.m_processed, elapsed))
					{
						return FinishWithError(Status::ExecutionFailed);
					}

					measured.m_postprocessMs += elapsed;
					start = resources.m_useOutputStream ? &events.m_downloadStart : &events.m_processed;
				}

				if (!start->ElapsedMilliseconds(events.m_downloaded, elapsed))
				{
					return FinishWithError(Status::ExecutionFailed);
				}

				measured.m_deviceToHostMs += elapsed;
				start = &events.m_downloaded;
			}

			measured.m_valid = true;
		}
#endif

		for (std::size_t i = 0; i < images.size(); ++i)
		{
			const auto status = m_task->Postprocess(resources.m_outputs, images[i].size(), options, results[i], i);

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

	Status InferenceInstance::PreprocessUploadedImage(
	    std::size_t slotIndex,
	    std::size_t imageIndex,
	    [[maybe_unused]] bool measure) noexcept
	{
		auto& resources = *m_resources;
		auto& slot = resources.m_inputSlots[slotIndex];
		const auto stream = resources.m_inferenceStream.Get();
		const bool overlap = resources.m_useInputStream;

		if (overlap && !slot.m_uploaded.Wait(stream))
		{
			return Status::ExecutionFailed;
		}

#if VI_ENABLE_GPU_TIMING
		if (measure && overlap && !resources.m_imageEvents[imageIndex].m_preprocessStart.Record(stream))
		{
			return Status::ExecutionFailed;
		}
#endif
		const auto status = m_task->PreprocessGpu(
		    static_cast<const unsigned char*>(slot.m_image.Data()),
		    slot.m_strideBytes,
		    slot.m_width,
		    slot.m_height,
		    resources.m_inputs,
		    stream,
		    imageIndex);

		if (status != Status::Ok)
		{
			return status;
		}

		if (overlap)
		{
			if (!slot.m_consumed.Record(stream))
			{
				return Status::ExecutionFailed;
			}
			slot.m_consumedRecorded = true;
		}

#if VI_ENABLE_GPU_TIMING
		if (measure && !resources.m_imageEvents[imageIndex].m_processed.Record(stream))
		{
			return Status::ExecutionFailed;
		}
#endif
		return Status::Ok;
	}

	Status InferenceInstance::PrepareBatch(TensorRTResources& resources, const char* inputName) noexcept
	{
		auto shape = resources.m_engine->getTensorShape(inputName);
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
			return resources.m_maxBatchSize == 1 ? Status::Ok : Status::UnsupportedOption;
		}

		if (shape.d[0] != -1 || resources.m_engine->getNbOptimizationProfiles() < 1)
		{
			return Status::UnsupportedModel;
		}

		// 최초 Context에 할당된 프로파일 0을 사용한다.
		constexpr int profile = 0;
		using Selector = nvinfer1::OptProfileSelector;
		const auto minShape = resources.m_engine->getProfileShape(inputName, profile, Selector::kMIN);
		const auto optShape = resources.m_engine->getProfileShape(inputName, profile, Selector::kOPT);
		const auto maxShape = resources.m_engine->getProfileShape(inputName, profile, Selector::kMAX);

		if (minShape.nbDims != shape.nbDims || optShape.nbDims != shape.nbDims || maxShape.nbDims != shape.nbDims ||
		    minShape.d[0] != 1 || optShape.d[0] < 1 || maxShape.d[0] < optShape.d[0])
		{
			return Status::UnsupportedModel;
		}

		// 하나의 Graph를 서로 다른 실행 크기에 재사용할 수 없다.
		if (std::cmp_greater(resources.m_maxBatchSize, maxShape.d[0]) ||
		    (resources.m_batchMode == BatchMode::Dynamic && resources.m_maxBatchSize > 1 && resources.m_useCudaGraph))
		{
			return Status::UnsupportedOption;
		}

		shape.d[0] = 1;
		if (resources.m_context->getOptimizationProfile() != profile ||
		    !resources.m_context->setInputShape(inputName, shape))
		{
			return Status::ResourcePreparationFailed;
		}

		resources.m_dynamicBatch = true;

		return Status::Ok;
	}

	Status InferenceInstance::SetBatchSize(TensorRTResources& resources, std::size_t batchSize) noexcept
	{
		if (batchSize == 0 || batchSize > resources.m_maxBatchSize)
		{
			return Status::InvalidArgument;
		}

		if (resources.m_executionFailed)
		{
			return Status::ExecutionFailed;
		}

		if (batchSize == resources.m_currentBatchSize)
		{
			return Status::Ok;
		}

		if (!resources.m_dynamicBatch || resources.m_inferenceGraph != nullptr)
		{
			return Status::UnsupportedOption;
		}

		auto& input = resources.m_inputs.front();
		auto shape = input.Shape();
		shape.d[0] = static_cast<std::int64_t>(batchSize);

		// 변경 도중 실패하면 Context와 버퍼 상태가 달라질 수 있어 재실행을 막는다.
		resources.m_executionFailed = true;
		if (!resources.m_context->setInputShape(input.Name().c_str(), shape))
		{
			return Status::ExecutionFailed;
		}

		for (auto& output : resources.m_outputs)
		{
			const auto actual = resources.m_context->getTensorShape(output.Name().c_str());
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

		resources.m_currentBatchSize = batchSize;
		resources.m_executionFailed = false;

		return Status::Ok;
	}

	Status InferenceInstance::PrepareTensorInfo(TensorRTResources& resources)
	{
		if (!resources.m_engine || !resources.m_context || !resources.m_inputs.empty() || !resources.m_outputs.empty())
		{
			return Status::InvalidArgument;
		}

		const int tensorCount = resources.m_engine->getNbIOTensors();

		if (tensorCount <= 0)
		{
			return Status::UnsupportedModel;
		}

		const char* inputName = nullptr;
		std::size_t inputCount = 0;
		std::size_t outputCount = 0;

		for (int index = 0; index < tensorCount; ++index)
		{
			const char* name = resources.m_engine->getIOTensorName(index);

			if (name == nullptr || name[0] == '\0')
			{
				return Status::UnsupportedModel;
			}

			const auto mode = resources.m_engine->getTensorIOMode(name);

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
			const char* name = resources.m_engine->getIOTensorName(index);
			const auto mode = resources.m_engine->getTensorIOMode(name);

			TensorBuffer* buffer = nullptr;

			if (mode == nvinfer1::TensorIOMode::kINPUT)
			{
				buffer = &inputs[inputIndex++];
			}
			else
			{
				buffer = &outputs[outputIndex++];
			}

			if (resources.m_engine->getTensorFormat(name) != nvinfer1::TensorFormat::kLINEAR ||
			    resources.m_engine->getTensorLocation(name) != nvinfer1::TensorLocation::kDEVICE ||
			    resources.m_engine->isShapeInferenceIO(name))
			{
				std::fprintf(stderr, "[VisionInference] Unsupported tensor format: %s\n", name);

				return Status::UnsupportedModel;
			}

			const auto shape = resources.m_context->getTensorShape(name);
			if (shape.nbDims <= 0 || shape.d[0] != 1 ||
			    !buffer->SetInfo(name, shape, resources.m_engine->getTensorDataType(name)))
			{
				std::fprintf(stderr, "[VisionInference] Unsupported tensor information: %s\n", name);

				return Status::UnsupportedModel;
			}

			std::fprintf(
			    stderr,
			    "[VisionInference] %s: elements=%zu, bytes=%zu\n",
			    buffer->Name().c_str(),
			    buffer->ElementCount(),
			    buffer->SizeBytes());
		}

		resources.m_inputs.swap(inputs);
		resources.m_outputs.swap(outputs);

		return Status::Ok;
	}

	Status InferenceInstance::PrepareExecution(
	    TensorRTResources& resources,
	    HostMemoryMode hostMemoryMode,
	    std::size_t slotBytes)
	{
		if (!resources.m_context || resources.m_deviceId < 0 || resources.m_inputs.empty() ||
		    resources.m_outputs.empty() || resources.m_inferenceStream.Get() != nullptr ||
		    resources.m_inputStream.Get() != nullptr || resources.m_outputStream.Get() != nullptr)
		{
			return Status::InvalidArgument;
		}

		for (const auto& input : resources.m_inputs)
		{
			if (input.DeviceData() != nullptr || !input.Host().empty())
			{
				return Status::InvalidArgument;
			}
		}

		for (const auto& output : resources.m_outputs)
		{
			if (output.DeviceData() != nullptr || !output.Host().empty())
			{
				return Status::InvalidArgument;
			}
		}

		if (!resources.m_inferenceStream.Create(resources.m_deviceId))
		{
			return Status::ResourcePreparationFailed;
		}

		if (resources.m_useInputStream && !resources.m_inputStream.Create(resources.m_deviceId))
		{
			return Status::ResourcePreparationFailed;
		}

		if (resources.m_useOutputStream && !resources.m_outputStream.Create(resources.m_deviceId))
		{
			return Status::ResourcePreparationFailed;
		}

		if (slotBytes != 0)
		{
			resources.m_outputSlotCount = resources.m_useOutputStream ? 2 : 1;
			for (std::size_t i = 0; i < resources.m_outputSlotCount; ++i)
			{
				if (!resources.m_outputSlots[i].Allocate(slotBytes, resources.m_deviceId, resources.m_useOutputStream))
				{
					return Status::ResourcePreparationFailed;
				}
			}
		}

		if (resources.m_useInputStream)
		{
			for (auto& source : resources.m_inputSlots)
			{
				if (!source.m_uploaded.Create(resources.m_deviceId, false) ||
				    !source.m_consumed.Create(resources.m_deviceId, false))
				{
					return Status::ResourcePreparationFailed;
				}
			}
		}

#if VI_ENABLE_GPU_TIMING
		if (resources.m_preprocessBackend == ProcessingBackend::Cuda)
		{
			resources.m_imageEvents = std::vector<TensorRTResources::ImageEvents>(resources.m_maxBatchSize);
			for (auto& events : resources.m_imageEvents)
			{
				if (resources.m_useInputStream && (!events.m_uploadStart.Create(resources.m_deviceId) ||
				                                      !events.m_preprocessStart.Create(resources.m_deviceId)))
				{
					return Status::ResourcePreparationFailed;
				}
				if (!events.m_uploaded.Create(resources.m_deviceId) || !events.m_processed.Create(resources.m_deviceId))
				{
					return Status::ResourcePreparationFailed;
				}
			}
		}

		const bool gpuPostprocess = resources.m_postprocessBackend == ProcessingBackend::Cuda;
		resources.m_outputEvents =
		    std::vector<TensorRTResources::OutputEvents>(gpuPostprocess ? resources.m_maxBatchSize : 1);
		for (auto& events : resources.m_outputEvents)
		{
			if (!events.m_downloaded.Create(resources.m_deviceId) ||
			    (gpuPostprocess && !events.m_processed.Create(resources.m_deviceId)) ||
			    (resources.m_useOutputStream && (!events.m_postprocessStart.Create(resources.m_deviceId) ||
			                                        !events.m_downloadStart.Create(resources.m_deviceId))))
			{
				return Status::ResourcePreparationFailed;
			}
		}

		if (!resources.m_transferStart.Create(resources.m_deviceId) ||
		    !resources.m_cpuInputReady.Create(resources.m_deviceId) ||
		    !resources.m_inferenceFinished.Create(resources.m_deviceId))
		{
			return Status::ResourcePreparationFailed;
		}
#endif

		for (auto& input : resources.m_inputs)
		{
			if (!input.Allocate(resources.m_deviceId, hostMemoryMode, resources.m_maxBatchSize))
			{
				return Status::ResourcePreparationFailed;
			}
		}

		for (auto& output : resources.m_outputs)
		{
			if (!output.Allocate(resources.m_deviceId, hostMemoryMode, resources.m_maxBatchSize))
			{
				return Status::ResourcePreparationFailed;
			}
		}

		for (auto& input : resources.m_inputs)
		{
			if (!resources.m_context->setTensorAddress(input.Name().c_str(), input.DeviceData()))
			{
				std::fprintf(stderr, "[VisionInference] Failed to set input address: %s\n", input.Name().c_str());

				return Status::ResourcePreparationFailed;
			}
		}

		for (auto& output : resources.m_outputs)
		{
			if (!resources.m_context->setTensorAddress(output.Name().c_str(), output.DeviceData()))
			{
				std::fprintf(stderr, "[VisionInference] Failed to set output address: %s\n", output.Name().c_str());

				return Status::ResourcePreparationFailed;
			}
		}

		return Status::Ok;
	}

	Status InferenceInstance::WarmupExecution(TensorRTResources& resources) noexcept
	{
		if (!resources.m_context || resources.m_deviceId < 0 || resources.m_inferenceStream.Get() == nullptr ||
		    resources.m_inputs.empty() || resources.m_outputs.empty() || resources.m_inferenceGraph != nullptr)
		{
			return Status::ResourcePreparationFailed;
		}

		if (!CheckCuda(cudaSetDevice(resources.m_deviceId), "cudaSetDevice during warmup"))
		{
			return Status::ResourcePreparationFailed;
		}

		const auto stream = resources.m_inferenceStream.Get();

		const auto failPreparation = [&resources]() noexcept
		{
			static_cast<void>(resources.m_inferenceStream.Synchronize());

			return Status::ResourcePreparationFailed;
		};

		for (auto& input : resources.m_inputs)
		{
			if (input.DeviceData() == nullptr || input.SizeBytes() == 0)
			{
				return failPreparation();
			}

			// 0 으로 채운 입력 텐서로 워밍업
			if (!CheckCuda(
			        cudaMemsetAsync(input.DeviceData(), 0, input.SizeBytes(), stream),
			        "cudaMemsetAsync during warmup"))
			{
				return failPreparation();
			}
		}

		// 초기 실행 준비는 Graph 캡처 밖에서 수행
		if (!resources.m_context->enqueueV3(stream))
		{
			std::fprintf(stderr, "[VisionInference] TensorRT warmup enqueueV3 failed.\n");

			return failPreparation();
		}

		if (!resources.m_inferenceStream.Synchronize())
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

		const auto stream = resources.m_inferenceStream.Get();
		cudaGraph_t graph = nullptr;

		const auto failPreparation = [&resources, &graph]() noexcept
		{
			static_cast<void>(resources.m_inferenceStream.Synchronize());

			if (graph != nullptr)
			{
				static_cast<void>(CheckCuda(cudaGraphDestroy(graph), "cudaGraphDestroy during preparation failure"));

				graph = nullptr;
			}

			static_cast<void>(resources.ResetGraph());

			return Status::ResourcePreparationFailed;
		};

		if (!CheckCuda(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "cudaStreamBeginCapture"))
		{
			return failPreparation();
		}

		// TensorRT가 등록하는 GPU 작업 기록
		const bool enqueued = resources.m_context->enqueueV3(stream);

		const auto captureStatus = cudaStreamEndCapture(stream, &graph);
		const bool captured = CheckCuda(captureStatus, "cudaStreamEndCapture");

		if (!enqueued)
		{
			std::fprintf(stderr, "[VisionInference] TensorRT enqueueV3 during capture failed.\n");
		}

		if (!enqueued || !captured || graph == nullptr)
		{
			return failPreparation();
		}

		// 캡처한 작업 구조로 반복 실행 가능한 Graph 를 만든다.
		if (!CheckCuda(cudaGraphInstantiate(&resources.m_inferenceGraph, graph, 0), "cudaGraphInstantiate"))
		{
			return failPreparation();
		}

		// Graph 가 생성되었으므로 캡처 원본은 삭제
		if (!CheckCuda(cudaGraphDestroy(graph), "cudaGraphDestroy"))
		{
			return failPreparation();
		}

		graph = nullptr;

		// 그래프 업로드
		if (!CheckCuda(cudaGraphUpload(resources.m_inferenceGraph, stream), "cudaGraphUpload"))
		{
			return failPreparation();
		}

		if (!resources.m_inferenceStream.Synchronize())
		{
			return failPreparation();
		}

		return Status::Ok;
	}
}
