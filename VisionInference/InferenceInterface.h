#pragma once

#include <opencv2/core/mat.hpp> // for cv::Mat
#include <opencv2/core/types.hpp> // for cv::Size
#include <cuda_runtime_api.h> // for cudaStream_t, cudaMemcpyAsync, cudaMemcpyDeviceToHost

#include "InferenceTypes.h"
#include "InferenceOptions.h"
#include "Buffers.h"
#include "InferenceResult.h"

#include <span> // for std::span
#include <cstddef> // for std::size_t


namespace VisionInference::Detail
{
	class InferenceInterface
	{
	public:
		virtual ~InferenceInterface() noexcept = default;

		// 작업 메모리 할당 전에 모델 형식과 처리 옵션 검증
		[[nodiscard]] virtual Status Configure(
			std::span<const TensorBuffer> inputs,
			std::span<const TensorBuffer> outputs,
			const ModelOptions& options) noexcept = 0;

		// 이미지 한 장의 결과 배열에 미리 확보해야 하는 항목 개수.
		[[nodiscard]] virtual std::size_t ResultCapacity() const noexcept = 0;

		// 원본 이미지를 읽고 입력 버퍼의 CPU 작업 메모리에 기록한다.
		[[nodiscard]] virtual Status Preprocess(
			const cv::Mat& image,
			std::span<TensorBuffer> inputs,
			std::size_t imageIndex) const noexcept = 0;

		// 업로드된 BGR 이미지를 읽어 입력 텐서의 device 메모리에 기록한다.
		// GPU 작업 완료 대기는 호출자가 담당한다.
		[[nodiscard]] virtual Status PreprocessGpu(
			const unsigned char* source,
			std::size_t sourceStrideBytes,
			int sourceWidth,
			int sourceHeight,
			std::span<TensorBuffer> inputs,
			cudaStream_t stream,
			std::size_t imageIndex) const noexcept = 0;

		// 요청 접수 전에 호출하며 Task의 상태를 변경하지 않는다.
		[[nodiscard]] virtual Status ValidateOptions(
			const InferenceOptions& options) const noexcept = 0;

		// D2H 복사와 GPU 완료 대기가 끝난 뒤 호출한다.
		// result의 저장 공간은 호출자가 미리 확보한다.
		[[nodiscard]] virtual Status Postprocess(
			std::span<const TensorBuffer> outputs,
			cv::Size sourceSize,
			const InferenceOptions& options,
			TaskResult& taskResult,
			std::size_t imageIndex) const noexcept = 0;

		// 추론 출력을 같은 stream에서 GPU 후처리한다.
		// 결과는 Task 작업 버퍼 또는 기존 출력 버퍼에 기록하며 완료는 기다리지 않는다.
		[[nodiscard]] virtual Status PostprocessGpu(
			std::span<TensorBuffer>,
			cv::Size,
			const InferenceOptions&,
			cudaStream_t,
			std::size_t) const noexcept
		{
			// GPU 후처리를 구현하지 않은 Task는 명시적으로 거부
			return Status::UnsupportedOption;
		}

		// 다운로드만 등록한다. 목적지 메모리는 stream 완료까지 유지해야 한다.
		[[nodiscard]] virtual Status Download(
			std::span<TensorBuffer> outputs,
			cv::Size,
			TaskResult&,
			cudaStream_t stream) const noexcept
		{
			// 기본 경로는 기존처럼 엔진 출력을 host 버퍼로 복사한다.
			for (auto& output : outputs)
			{
				if (!CheckCuda(
					cudaMemcpyAsync(
						output.Host().data(),
						output.DeviceData(),
						output.SizeBytes(),
						cudaMemcpyDeviceToHost,
						stream),
					"output cudaMemcpyAsync"))
				{
					return Status::ExecutionFailed;
				}
			}

			return Status::Ok;
		}
	};
}
