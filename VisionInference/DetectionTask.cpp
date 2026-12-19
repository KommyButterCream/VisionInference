#include "DetectionTask.h"

#include "Preprocess.h"
#include "CudaPostprocess.cuh"

#include <NvInferRuntime.h>    // for nvinfer1::DataType
#include <opencv2/core.hpp>    // for cv::Mat, cv::Size

#include <algorithm> // for std::clamp, std::sort
#include <cmath>     // for std::isfinite, std::floor
#include <cstddef>   // for std::size_t
#include <cstdint>   // for std::int32_t, std::int64_t
#include <limits>    // for std::numeric_limits
#include <new>       // for std::bad_alloc
#include <span>      // for std::span
#include <variant>   // for std::get_if

namespace VisionInference::Detail
{
	namespace
	{
		// NCHW 입력 축 순서.
		namespace InputAxis
		{
			enum Index
			{
				Batch = 0,
				Channels,
				Height,
				Width
			};
		}


		namespace DetectionAxis
		{
			enum Index
			{
				BatchIndex = 0,
				CandidateIndex,
				FieldIndex
			};
		}

		// NMS-free 검출 출력의 한 행을 구성하는 열 순서.
		// CPU와 CUDA가 같은 출력 열 정의를 사용한다.
		using DetectionColumn = DetectionOutput::Column;
	}

	Status DetectionTask::Configure(
		std::span<const TensorBuffer> inputs,
		std::span<const TensorBuffer> outputs,
		const ModelOptions& options) noexcept
	{
		m_postprocessBackend = ProcessingBackend::Cpu;
		m_targetWidth = 0;
		m_targetHeight = 0;
		m_outputElementCount = 0;
		m_candidateCount = 0;

		if (options.taskKind != TaskKind::Detection || inputs.size() != 1 || outputs.size() != 1)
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

		if (options.hostMemoryMode != HostMemoryMode::Pageable && options.hostMemoryMode != HostMemoryMode::Pinned)
		{
			return Status::UnsupportedOption;
		}

		const auto& input = inputs.front();
		const auto& output = outputs.front();

		if (input.Name().empty() || output.Name().empty() || input.Name() == output.Name() ||
			input.DataType() != nvinfer1::DataType::kFLOAT || output.DataType() != nvinfer1::DataType::kFLOAT ||
			input.ElementCount() == 0 || output.ElementCount() == 0)
		{
			return Status::UnsupportedModel;
		}

		const auto& inputShape = input.Shape();
		const auto& outputShape = output.Shape();

		// Open 시 Batch 1로 이미지 한 장의 크기를 확정한다.
		if (inputShape.nbDims != 4 || inputShape.d[InputAxis::Batch] != 1 || inputShape.d[InputAxis::Channels] != 3 ||
			inputShape.d[InputAxis::Height] <= 0 || inputShape.d[InputAxis::Width] <= 0 ||
			inputShape.d[InputAxis::Height] > (std::numeric_limits<int>::max)() ||
			inputShape.d[InputAxis::Width] > (std::numeric_limits<int>::max)())
		{
			return Status::UnsupportedModel;
		}

		// 각 후보는 [left, top, right, bottom, score, classId].
		if (outputShape.nbDims != 3 || outputShape.d[DetectionAxis::BatchIndex] != 1 ||
			outputShape.d[DetectionAxis::CandidateIndex] <= 0 ||
			outputShape.d[DetectionAxis::CandidateIndex] > (std::numeric_limits<std::int32_t>::max)() ||
			outputShape.d[DetectionAxis::FieldIndex] != DetectionColumn::Count)
		{
			return Status::UnsupportedModel;
		}

		m_targetHeight = static_cast<int>(inputShape.d[InputAxis::Height]);
		m_targetWidth = static_cast<int>(inputShape.d[InputAxis::Width]);
		m_outputElementCount = output.ElementCount();
		m_candidateCount = static_cast<std::size_t>(outputShape.d[DetectionAxis::CandidateIndex]);
		m_postprocessBackend = options.postprocessBackend;

		return Status::Ok;
	}

	std::size_t DetectionTask::ResultCapacity() const noexcept
	{
		return m_candidateCount;
	}

	Status DetectionTask::ValidateOptions(const InferenceOptions& options) const noexcept
	{
		if (m_candidateCount == 0)
		{
			return Status::ModelNotOpen;
		}

		const auto* detection = std::get_if<DetectionOptions>(&options);

		if (detection == nullptr)
		{
			return Status::InvalidArgument;
		}

		if (!std::isfinite(detection->threshold) || detection->threshold < 0.0f || detection->threshold > 1.0f)
		{
			return Status::InvalidArgument;
		}

		if (!std::isfinite(detection->minWidth) || !std::isfinite(detection->minHeight) || detection->minWidth < 0.0f ||
			detection->minHeight < 0.0f)
		{
			return Status::InvalidArgument;
		}

		// 0은 모델이 허용하는 최대 개수까지 반환한다는 의미다.
		if (detection->maxDetections > m_candidateCount)
		{
			return Status::InvalidArgument;
		}

		return Status::Ok;
	}

	Status DetectionTask::Preprocess(const cv::Mat& image, std::span<TensorBuffer> inputs, std::size_t imageIndex)
		const noexcept
	{
		return PreprocessLetterbox(image, inputs, imageIndex, m_targetWidth, m_targetHeight);
	}

	Status DetectionTask::PreprocessGpu(
		const InputSlot& slot,
		std::span<TensorBuffer> inputs,
		cudaStream_t stream,
		std::size_t imageIndex) const noexcept
	{
		return PreprocessLetterboxGpu(slot, inputs, stream, imageIndex, m_targetWidth, m_targetHeight);
	}

	Status DetectionTask::Postprocess(
		std::span<const TensorBuffer> outputs,
		cv::Size sourceSize,
		const InferenceOptions& options,
		TaskResult& taskResult,
		std::size_t imageIndex) const noexcept
	{
		taskResult.Clear();

		const Status optionStatus = ValidateOptions(options);

		if (optionStatus != Status::Ok)
		{
			return optionStatus;
		}

		if (sourceSize.width <= 0 || sourceSize.height <= 0 || outputs.size() != 1)
		{
			return Status::InvalidArgument;
		}

		const auto& output = outputs.front();
		const auto& shape = output.Shape();
		const auto values = output.Host(imageIndex);

		if (output.DataType() != nvinfer1::DataType::kFLOAT || shape.nbDims != 3 ||
			shape.d[DetectionAxis::BatchIndex] <= 0 ||
			shape.d[DetectionAxis::CandidateIndex] != static_cast<std::int64_t>(m_candidateCount) ||
			shape.d[DetectionAxis::FieldIndex] != DetectionColumn::Count ||
			output.ElementsPerImage() != m_outputElementCount || values.size() != m_outputElementCount)
		{
			return Status::InvalidArgument;
		}

		auto& result = taskResult.m_detection;

		if (result.capacity() < m_candidateCount)
		{
			return Status::ResourcePreparationFailed;
		}

		const bool useGpuPostprocess = m_postprocessBackend == ProcessingBackend::Cuda;

		LetterboxInfo info;

		// GPU 경로의 좌표는 이미 원본 이미지 기준으로 복원되어 있다.
		if (!useGpuPostprocess &&
			!CalculateLetterbox(sourceSize.width, sourceSize.height, info, m_targetWidth, m_targetHeight))
		{
			return Status::InvalidArgument;
		}

		const auto* detection = std::get_if<DetectionOptions>(&options);

		// 결과를 쓰기 전에 모든 후보의 숫자 형식을 검증한다.
		for (std::size_t index = 0; index < m_candidateCount; ++index)
		{
			const float* row = values.data() + index * DetectionColumn::Count;

			if (useGpuPostprocess)
			{
				const float score = row[DetectionColumn::Score];
				if (score == DetectionOutput::RejectedScore)
				{
					continue;
				}

				// 잘못된 후보가 있으면 결과를 추가하기 전에 전체 요청을 실패시킨다.
				if (!std::isfinite(score) || score < 0.0f || score > 1.0f)
				{
					return Status::PostprocessFailed;
				}

				// 나머지 필드의 숫자 검증은 GPU 커널에서 완료했다.
				continue;
			}

			for (std::size_t field = 0; field < DetectionColumn::Count; ++field)
			{
				if (!std::isfinite(row[field]))
				{
					return Status::PostprocessFailed;
				}
			}

			const double classId = static_cast<double>(row[DetectionColumn::ClassId]);
			constexpr std::int32_t maxClassId = (std::numeric_limits<std::int32_t>::max)();

			if (row[DetectionColumn::Score] < 0.0f || row[DetectionColumn::Score] > 1.0f || classId < 0.0 ||
				classId > static_cast<double>(maxClassId) || std::floor(classId) != classId)
			{
				return Status::PostprocessFailed;
			}
		}

		try
		{
			for (std::size_t index = 0; index < m_candidateCount; ++index)
			{
				const float* row = values.data() + index * DetectionColumn::Count;
				const float score = row[DetectionColumn::Score];

				if (useGpuPostprocess)
				{
					if (score == DetectionOutput::RejectedScore)
					{
						continue;
					}

					// GPU가 처리한 좌표를 복사하고 CPU 좌표 복원은 건너뛴다.
					DetectionBox box;

					box.classId = static_cast<std::int32_t>(row[DetectionColumn::ClassId]);
					box.score = score;
					box.left = row[DetectionColumn::Left];
					box.top = row[DetectionColumn::Top];
					box.right = row[DetectionColumn::Right];
					box.bottom = row[DetectionColumn::Bottom];

					result.push_back(box);

					continue;
				}
				else
				{
					if (score < detection->threshold)
					{
						continue;
					}

					// 패딩을 제거하고 원본 이미지 좌표로 복원
					const double left = std::clamp(
						(static_cast<double>(row[DetectionColumn::Left]) - info.m_padLeft) / info.m_scaleX,
						0.0,
						static_cast<double>(sourceSize.width));

					const double top = std::clamp(
						(static_cast<double>(row[DetectionColumn::Top]) - info.m_padTop) / info.m_scaleY,
						0.0,
						static_cast<double>(sourceSize.height));

					const double right = std::clamp(
						(static_cast<double>(row[DetectionColumn::Right]) - info.m_padLeft) / info.m_scaleX,
						0.0,
						static_cast<double>(sourceSize.width));

					const double bottom = std::clamp(
						(static_cast<double>(row[DetectionColumn::Bottom]) - info.m_padTop) / info.m_scaleY,
						0.0,
						static_cast<double>(sourceSize.height));

					DetectionBox box;
					box.classId = static_cast<std::int32_t>(row[DetectionColumn::ClassId]);
					box.score = score;
					box.left = static_cast<float>(left);
					box.top = static_cast<float>(top);
					box.right = static_cast<float>(right);
					box.bottom = static_cast<float>(bottom);

					const float width = box.right - box.left;
					const float height = box.bottom - box.top;

					if (width <= 0.0f || height <= 0.0f || width < detection->minWidth || height < detection->minHeight)
					{
						continue;
					}

					result.push_back(box);
				}
			}

			std::sort(result.begin(), result.end(), [](const DetectionBox& left, const DetectionBox& right) noexcept {
				if (left.score != right.score)
				{
					return left.score > right.score;
				}

				// 동점일 때도 반환 순서를 일정하게 유지한다.
				if (left.classId != right.classId)
				{
					return left.classId < right.classId;
				}

				if (left.left != right.left)
				{
					return left.left < right.left;
				}

				if (left.top != right.top)
				{
					return left.top < right.top;
				}

				if (left.right != right.right)
				{
					return left.right < right.right;
				}

				return left.bottom < right.bottom;
			});

			// 정렬 후 잘라야 점수가 높은 후보가 남는다.
			if (detection->maxDetections != 0 && result.size() > detection->maxDetections)
			{
				result.resize(detection->maxDetections);
			}

			return Status::Ok;
		}
		catch (const std::bad_alloc&)
		{
			result.clear();

			return Status::OutOfMemory;
		}
		catch (...)
		{
			result.clear();

			return Status::PostprocessFailed;
		}
	}

	Status DetectionTask::PostprocessGpu(
		std::span<TensorBuffer> outputs,
		cv::Size sourceSize,
		const InferenceOptions& options,
		cudaStream_t stream,
		std::size_t imageIndex,
		OutputSlot&) const noexcept
	{
		// 모델 설정 여부와 요청별 검출 옵션을 함께 검증한다.
		const Status optionStatus = ValidateOptions(options);

		if (optionStatus != Status::Ok)
		{
			return optionStatus;
		}

		if (outputs.size() != 1 || sourceSize.width <= 0 || sourceSize.height <= 0 || stream == nullptr)
		{
			return Status::InvalidArgument;
		}

		auto& output = outputs.front();
		const auto& shape = output.Shape();

		// Configure에서 확인한 모델 출력과 같은 텐서인지 검사한다.
		if (output.DataType() != nvinfer1::DataType::kFLOAT || shape.nbDims != 3 ||
			shape.d[DetectionAxis::BatchIndex] <= 0 ||
			shape.d[DetectionAxis::CandidateIndex] != static_cast<std::int64_t>(m_candidateCount) ||
			shape.d[DetectionAxis::FieldIndex] != DetectionColumn::Count ||
			output.ElementsPerImage() != m_outputElementCount)
		{
			return Status::InvalidArgument;
		}

		if (imageIndex >= static_cast<std::size_t>(shape.d[DetectionAxis::BatchIndex]))
		{
			return Status::InvalidArgument;
		}

		float* const predictions = output.DeviceData(imageIndex);
		if (predictions == nullptr)
		{
			return Status::ResourcePreparationFailed;
		}

		LetterboxInfo info;

		// 전처리와 동일한 resize 크기와 패딩으로 원본 좌표를 복원한다.
		if (!CalculateLetterbox(sourceSize.width, sourceSize.height, info, m_targetWidth, m_targetHeight))
		{
			return Status::InvalidArgument;
		}

		// ValidateOptions가 DetectionOptions 타입임을 확인했다.
		const auto* detection = std::get_if<DetectionOptions>(&options);

		if (!CheckCuda(
		        LaunchDetectionPostprocess(
		            predictions,
		            m_candidateCount,
		            sourceSize.width,
		            sourceSize.height,
		            info.m_padLeft,
		            info.m_padTop,
		            info.m_scaleX,
		            info.m_scaleY,
		            detection->threshold,
		            detection->minWidth,
		            detection->minHeight,
		            stream),
		        "LaunchDetectionPostprocess"))
		{
			return Status::ExecutionFailed;
		}

		// 커널 등록 성공이며, 결과 복사와 완료 대기는 호출자가 담당한다.
		return Status::Ok;
	}
}
