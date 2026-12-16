#pragma once

#include "InferenceTypes.h"
#include "InferenceOptions.h"
#include "InferenceResult.h"

#include <opencv2/core/mat.hpp> // for cv::Mat

#include <chrono> // for std::chrono::milliseconds
#include <condition_variable> // for std::condition_variable
#include <mutex> // for std::mutex
#include <vector> // for std::vector
#include <cstddef> // for std::size_t
#include <span> // for std::span

namespace VisionInference::Detail
{
    class InferenceSessionImpl;

    struct InferenceRequest final
    {
    public:
        InferenceRequest() = default;
        ~InferenceRequest() = default;

        InferenceRequest(const InferenceRequest&) = delete;
        InferenceRequest& operator=(const InferenceRequest&) = delete;

        InferenceRequest(InferenceRequest&&) = delete;
        InferenceRequest& operator=(InferenceRequest&&) = delete;

    public:
        // 접수 전에 호출, 픽셀을 복사하지 않고 참조만 하고 옵션은 값으로 보관
        [[nodiscard]] Status SetInput(
            std::span<const cv::Mat> sources,
            const InferenceOptions& requestOptions) noexcept;

        [[nodiscard]] Status Wait() const;

        [[nodiscard]] WaitStatus WaitFor(std::chrono::milliseconds timeout) const;

        void Reset() noexcept;

        // 풀에서 최대 Batch 크기만큼 준비하고 실제 사용 개수만 별도로 관리한다.
        std::vector<cv::Mat> images;

        InferenceOptions options;

        std::vector<TaskResult> results;
        std::size_t batchSize = 0;

        // SEG 이미지 한 장에 허용되는 최대 픽셀 수
        std::size_t segmentationPixelLimit = 0;

    private:
        friend class InferenceSessionImpl;

        mutable std::mutex m_mutex;
        mutable std::condition_variable m_completed;

        bool m_ready = false;
        Status m_status = Status::InvalidArgument;
    };
}