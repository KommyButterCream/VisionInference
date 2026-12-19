#pragma once
#include "Buffers.h"
#include <opencv2/core/mat.hpp>

#include <cstddef> // for std::size_t
#include <span>    // for std::span

namespace VisionInference::Detail
{
	struct LetterboxInfo
	{
		int m_resizedWidth = 0;
		int m_resizedHeight = 0;

		int m_padLeft = 0;
		int m_padTop = 0;

		// 원본 좌표를 모델 입력 좌표로 변환할 때 사용하는 비율
		double m_scaleX = 0.0;
		double m_scaleY = 0.0;
	};

	std::size_t SourceImageBytes(const cv::Mat& image) noexcept;
	double RoundToEven(double value) noexcept;
	bool CalculateLetterbox(
		int sourceWidth,
		int sourceHeight,
		LetterboxInfo& info,
		int targetWidth,
		int targetHeight) noexcept;
	Status PreprocessLetterbox(
		const cv::Mat& image,
		std::span<TensorBuffer> inputs,
		std::size_t imageIndex,
		int targetWidth,
		int targetHeight) noexcept;
	Status PreprocessLetterboxGpu(
		const InputSlot& slot,
		std::span<TensorBuffer> inputs,
		cudaStream_t stream,
		std::size_t imageIndex,
		int targetWidth,
		int targetHeight) noexcept;
}
