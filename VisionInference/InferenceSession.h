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
		class InferenceSessionImpl;
	}

	class InferenceSession final
	{
	public:
		VI_API InferenceSession();
		VI_API ~InferenceSession() noexcept;

		InferenceSession(const InferenceSession&) = delete;
		InferenceSession& operator=(const InferenceSession&) = delete;

		InferenceSession(InferenceSession&&) = delete;
		InferenceSession& operator=(InferenceSession&&) = delete;

	public:
		[[nodiscard]] VI_API Status Open(const std::filesystem::path& enginePath, const ModelOptions& options) noexcept;
		[[nodiscard]] VI_API Status Close() noexcept;

		[[nodiscard]] VI_API InferenceResult Inference(const cv::Mat& image, const InferenceOptions& options = {}) noexcept;
		[[nodiscard]] VI_API RequestToken InferenceAsync(const cv::Mat& image, const InferenceOptions& options = {}) noexcept;

	private:
		std::unique_ptr<Detail::InferenceSessionImpl> m_impl;
	};
}