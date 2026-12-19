#include "Preprocess.h"
#include "CudaPreprocess.cuh"
#include <opencv2/imgproc.hpp>

#include <algorithm> // for std::clamp, std::fill, std::min
#include <cmath>     // for std::floor
#include <cstddef>   // for std::size_t
#include <limits>    // for std::numeric_limits
#include <new>       // for std::bad_alloc
#include <span>      // for std::span

namespace VisionInference::Detail
{
	namespace
	{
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

		namespace BgrChannel
		{
			enum Index
			{
				Blue = 0,
				Green,
				Red
			};
		}
	}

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

	double RoundToEven(double value) noexcept
	{
		const double lower = std::floor(value);
		const double fraction = value - lower;
		const bool even = lower == 2.0 * std::floor(lower / 2.0);

		return fraction < 0.5 || (fraction == 0.5 && even) ? lower : lower + 1.0;
	}

	bool CalculateLetterbox(
		int sourceWidth,
		int sourceHeight,
		LetterboxInfo& info,
		int targetWidth,
		int targetHeight) noexcept
	{
		if (sourceWidth <= 0 || sourceHeight <= 0 || targetWidth <= 0 || targetHeight <= 0)
		{
			return false;
		}

		LetterboxInfo calculated;

		const double scale = (std::min)(static_cast<double>(targetWidth) / sourceWidth,
		                                static_cast<double>(targetHeight) / sourceHeight);

		const double resizedWidth = RoundToEven(static_cast<double>(sourceWidth) * scale);
		const double resizedHeight = RoundToEven(static_cast<double>(sourceHeight) * scale);

		calculated.m_resizedWidth = static_cast<int>(std::clamp(resizedWidth, 1.0, static_cast<double>(targetWidth)));
		calculated.m_resizedHeight =
			static_cast<int>(std::clamp(resizedHeight, 1.0, static_cast<double>(targetHeight)));

		// resize의 정수 반올림을 반영하여 실제 축별 비율로 복원한다.
		calculated.m_scaleX = static_cast<double>(calculated.m_resizedWidth) / sourceWidth;
		calculated.m_scaleY = static_cast<double>(calculated.m_resizedHeight) / sourceHeight;

		const int horizontalPadding = targetWidth - calculated.m_resizedWidth;
		const int verticalPadding = targetHeight - calculated.m_resizedHeight;

		// 홀수 패딩의 나머지 한 픽셀은 오른쪽 또는 아래쪽으로 둔다.
		calculated.m_padLeft = horizontalPadding / 2;
		calculated.m_padTop = verticalPadding / 2;

		info = calculated;

		return true;
	}

	Status PreprocessLetterbox(
		const cv::Mat& image,
		std::span<TensorBuffer> inputs,
		std::size_t imageIndex,
		int targetWidth,
		int targetHeight) noexcept
	{
		if (targetWidth <= 0 || targetHeight <= 0)
		{
			return Status::ModelNotOpen;
		}

		const auto inputElementCount = static_cast<std::size_t>(targetWidth) * targetHeight * 3;
		if (inputs.size() != 1 || !SourceImageBytes(image))
		{
			return Status::InvalidArgument;
		}

		auto& input = inputs.front();
		const auto& shape = input.Shape();
		auto host = input.Host(imageIndex);

		if (input.DataType() != nvinfer1::DataType::kFLOAT || shape.nbDims != 4 || shape.d[InputAxis::Batch] <= 0 ||
			shape.d[InputAxis::Channels] != 3 || shape.d[InputAxis::Height] != targetHeight ||
			shape.d[InputAxis::Width] != targetWidth || input.ElementsPerImage() != inputElementCount ||
			host.size() != inputElementCount)
		{
			return Status::InvalidArgument;
		}

		LetterboxInfo info;

		if (!CalculateLetterbox(image.cols, image.rows, info, targetWidth, targetHeight))
		{
			return Status::InvalidArgument;
		}

		try
		{
			cv::Mat resized;

			cv::resize(image, resized, cv::Size(info.m_resizedWidth, info.m_resizedHeight), 0.0, 0.0, cv::INTER_LINEAR);

			// 기본 패딩 값(Ultralytics의 기본 letterbox) : 114
			constexpr float normalizeScale = 1.0f / 255.0f;
			constexpr float paddingValue = 114.0f * normalizeScale;

			// 실제 이미지가 기록되지 않는 영역은 패딩으로 남는다.
			std::fill(host.begin(), host.end(), paddingValue);

			const std::size_t planeSize = inputElementCount / 3;

			float* const red = host.data();
			float* const green = red + planeSize;
			float* const blue = green + planeSize;

			for (int y = 0; y < info.m_resizedHeight; ++y)
			{
				const cv::Vec3b* row = resized.ptr<cv::Vec3b>(y);

				const std::size_t destinationRow =
					static_cast<std::size_t>(y + info.m_padTop) * static_cast<std::size_t>(targetWidth);

				for (int x = 0; x < info.m_resizedWidth; ++x)
				{
					const std::size_t index = destinationRow + static_cast<std::size_t>(x + info.m_padLeft);

					// BGR 픽셀을 RGB 각 평면에 직접 기록한다.
					red[index] = row[x][BgrChannel::Red] * normalizeScale;
					green[index] = row[x][BgrChannel::Green] * normalizeScale;
					blue[index] = row[x][BgrChannel::Blue] * normalizeScale;
				}
			}

			return Status::Ok;
		}
		catch (const std::bad_alloc&)
		{
			return Status::OutOfMemory;
		}
		catch (...)
		{
			return Status::PreprocessFailed;
		}
	}

	Status PreprocessLetterboxGpu(
		const InputSlot& slot,
		std::span<TensorBuffer> inputs,
		cudaStream_t stream,
		std::size_t imageIndex,
		int targetWidth,
		int targetHeight) noexcept
	{
		const auto inputElementCount = static_cast<std::size_t>(targetWidth) * targetHeight * 3;
		if (targetWidth <= 0 || targetHeight <= 0 || inputElementCount == 0)
		{
			return Status::ModelNotOpen;
		}

		const auto* source = static_cast<const unsigned char*>(slot.m_image.Data());
		const int sourceWidth = slot.m_width;
		const int sourceHeight = slot.m_height;
		const auto sourceStrideBytes = slot.m_strideBytes;
		if (source == nullptr || stream == nullptr || sourceWidth <= 0 || sourceHeight <= 0 || inputs.size() != 1)
		{
			return Status::InvalidArgument;
		}

		const auto width = static_cast<std::size_t>(sourceWidth);
		const auto height = static_cast<std::size_t>(sourceHeight);

		constexpr std::size_t maxSize = (std::numeric_limits<std::size_t>::max)();

		// device 원본 이미지의 행 주소 계산이 유효한지 확인한다.
		// 오버플로우 방지를 위해 나눗셈으로 이항
		if (width > maxSize / 3 || sourceStrideBytes < width * 3 || sourceStrideBytes > maxSize / height)
		{
			return Status::InvalidArgument;
		}

		auto& input = inputs.front();
		const auto& shape = input.Shape();

		if (input.DataType() != nvinfer1::DataType::kFLOAT || shape.nbDims != 4 || shape.d[InputAxis::Batch] <= 0 ||
			shape.d[InputAxis::Channels] != 3 || shape.d[InputAxis::Height] != targetHeight ||
			shape.d[InputAxis::Width] != targetWidth || input.ElementsPerImage() != inputElementCount)
		{
			return Status::InvalidArgument;
		}

		if (imageIndex >= static_cast<std::size_t>(shape.d[InputAxis::Batch]))
		{
			return Status::InvalidArgument;
		}

		float* const destination = input.DeviceData(imageIndex);
		if (destination == nullptr)
		{
			return Status::ResourcePreparationFailed;
		}

		LetterboxInfo info;

		// CPU와 GPU가 같은 resize 크기와 padding 위치를 사용한다.
		if (!CalculateLetterbox(sourceWidth, sourceHeight, info, targetWidth, targetHeight))
		{
			return Status::InvalidArgument;
		}

		if (!CheckCuda(
		        LaunchLetterboxPreprocess(
		            source,
		            sourceStrideBytes,
		            sourceWidth,
		            sourceHeight,
		            info.m_resizedWidth,
		            info.m_resizedHeight,
		            info.m_padLeft,
		            info.m_padTop,
		            targetWidth,
		            targetHeight,
		            destination,
		            stream),
		        "LaunchLetterboxPreprocess"))
		{
			return Status::ExecutionFailed;
		}

		return Status::Ok;
	}
}
