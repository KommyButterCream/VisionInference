#pragma once
#include "Buffers.h"
#include "InferenceTypes.h"
#include "VisionInferenceConfig.h"

#include <NvInferRuntime.h>
#include <cuda_runtime_api.h>
#include <opencv2/core/mat.hpp>

#include <array>   // for std::array
#include <cstddef> // for std::size_t
#include <cstdint> // for std::int32_t
#include <memory>  // for std::unique_ptr
#include <span>    // for std::span
#include <vector>  // for std::vector

namespace VisionInference::Detail
{
	struct TensorRTResources final
	{
		std::int32_t m_deviceId = -1;

		bool m_executionFailed = false;
		bool m_dynamicBatch = false; // 엔진 입력의 첫 차원이 동적인지 여부
		BatchMode m_batchMode = BatchMode::Dynamic;
		bool m_useInputStream = false;
		bool m_useOutputStream = false;
		std::size_t m_maxBatchSize = 1;     // 세션이 허용하는 이미지 수 상한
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
		struct TimingEvents
		{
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
		} m_timing;
#endif

		std::vector<InputSlot> m_inputSlots;
		std::size_t m_activeInputSlotCount = 0;

		// 슬롯 수가 0이면 배치 전체를 기존 출력 텐서에서 한 번에 복사한다.
		std::array<OutputSlot, 2> m_outputSlots;
		std::size_t m_outputSlotCount = 0;
		std::size_t m_nextOutputSlot = 0;

		std::span<const cv::Mat> m_prefetched; // Worker가 보관하는 다음 요청에서 이미 GPU 복사를 등록한 이미지 범위
		std::size_t m_nextInputSlot = 0;       // 다음에 사용할 버퍼 인덱스

		// 선행 업로드 전에 확장하고 실제 처리까지 같은 순환 범위를 유지한다.
		std::size_t ActivateInputSlots(std::size_t batchSize) noexcept
		{
			if (m_useInputStream && batchSize > m_activeInputSlotCount)
			{
				m_activeInputSlotCount = batchSize;
			}

			return m_activeInputSlotCount;
		}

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

}
