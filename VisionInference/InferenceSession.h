#pragma once

#include "Export.h"
#include "InferenceTypes.h"
#include "InferenceOptions.h"
#include "InferenceResult.h"
#include "RequestToken.h"

#include <opencv2/core/mat.hpp> // for cv::Mat

#include <filesystem> // for std::filesystem::path
#include <memory> // for std::unique_ptr
#include <span> // for std::span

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
        // 기존 모델이 열려 있으면 종료한 뒤 새 모델을 준비
        [[nodiscard]] VI_API Status Open(const std::filesystem::path& enginePath, const ModelOptions& options = {}) noexcept;

        // 접수를 중단하고, 접수된 요청을 모두 처리한 뒤 자원을 정리
        [[nodiscard]] VI_API Status Close() noexcept;

        // 내부 비동기 경로로 접수한 뒤 완료까지 대기
        [[nodiscard]] VI_API InferenceResult Inference(const cv::Mat& image, const InferenceOptions& options = {}) noexcept;

        // 입력 순서대로 이미지별 결과를 반환한다.
        [[nodiscard]] VI_API InferenceResult Inference(std::span<const cv::Mat> images, const InferenceOptions& options = {}) noexcept;

        // [주의] 원본 이미지 버퍼는 요청 완료까지 유지하고 변경하지 않아야 한다.
        [[nodiscard]] VI_API RequestToken InferenceAsync(const cv::Mat& image, const InferenceOptions& options = {}) noexcept;

        // 모든 원본 픽셀은 요청 완료까지 유지하고 변경하지 않는다.
        [[nodiscard]] VI_API RequestToken InferenceAsync(std::span<const cv::Mat> images, const InferenceOptions& options = {}) noexcept;

    private:
        std::unique_ptr<Detail::InferenceSessionImpl> m_impl;
    };
}