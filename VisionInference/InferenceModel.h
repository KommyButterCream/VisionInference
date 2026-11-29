#pragma once

#include "Export.h"
#include "InferenceOptions.h"
#include "InferenceResult.h"
#include "RequestToken.h"

#include <opencv2/core/mat.hpp> // cv::Mat

#include <filesystem> // for std::filesystem::path
#include <memory> // for std::unique_ptr

namespace VisionInference
{
	namespace Detail
	{
		class InferenceModelImpl;
	}

	class InferenceModel final
	{
	public:
		VI_API InferenceModel();
		VI_API ~InferenceModel() noexcept;

		InferenceModel(const InferenceModel&) = delete;
		InferenceModel& operator=(const InferenceModel&) = delete;

		InferenceModel(InferenceModel&&) = delete;
		InferenceModel& operator=(InferenceModel&&) = delete;

	public:
		[[nodiscard]] VI_API Status Open(
			const std::filesystem::path& enginePath,
			const ModelOptions& options) noexcept;

		[[nodiscard]] VI_API Status Close() noexcept;

		[[nodiscard]] VI_API InferenceResult Inference(
			const cv::Mat& image,
			const InferenceOptions& options = {}) noexcept;

		[[nodiscard]] VI_API RequestToken InferenceAsync(
			const cv::Mat& image,
			const InferenceOptions& options = {}) noexcept;

	private:
		std::unique_ptr<Detail::InferenceModelImpl> m_impl;
	};
}