#include "InferenceSession.h"
#include "InferenceSessionImpl.h"

#include <filesystem> // for std::filesystem::path
#include <memory> // for std::make_unique
#include <span> // for std::span

namespace VisionInference
{
    InferenceSession::InferenceSession()
        : m_impl(std::make_unique<Detail::InferenceSessionImpl>())
    {
    }

    // Impl 소멸자가 worker 종료와 모델 자원 정리를 담당한다.
    InferenceSession::~InferenceSession() noexcept = default;

    Status InferenceSession::Open(
        const std::filesystem::path& enginePath,
        const ModelOptions& options) noexcept
    {
        return m_impl->Open(enginePath, options);
    }

    Status InferenceSession::Close() noexcept
    {
        return m_impl->Close();
    }

    InferenceResult InferenceSession::Inference(
        const cv::Mat& image,
        const InferenceOptions& options) noexcept
    {
        return Inference(std::span<const cv::Mat>{ &image, 1 }, options);
    }

    InferenceResult InferenceSession::Inference(
        std::span<const cv::Mat> images,
        const InferenceOptions& options) noexcept
    {
        // 단일 요청과 Batch 요청 모두 같은 큐와 접수 한도를 사용한다.
        return InferenceAsync(images, options).GetResult();
    }

    RequestToken InferenceSession::InferenceAsync(
        const cv::Mat& image,
        const InferenceOptions& options) noexcept
    {
        return InferenceAsync(std::span<const cv::Mat>{ &image, 1 }, options);
    }

    RequestToken InferenceSession::InferenceAsync(
        std::span<const cv::Mat> images,
        const InferenceOptions& options) noexcept
    {
        return m_impl->InferenceAsync(images, options);
    }
}
