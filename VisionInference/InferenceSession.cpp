#include "InferenceSession.h"
#include "InferenceSessionImpl.h"

#include <filesystem> // for std::filesystem::path
#include <memory> // for std::make_unique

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
        // 동기 호출도 동일한 큐와 접수 한도를 사용한다.
        return InferenceAsync(image, options).GetResult();
    }

    RequestToken InferenceSession::InferenceAsync(
        const cv::Mat& image,
        const InferenceOptions& options) noexcept
    {
        return m_impl->InferenceAsync(image, options);
    }
}