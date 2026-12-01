#pragma once

#include "InferenceTypes.h"
#include "InferenceOptions.h"
#include "InferenceResult.h"

#include <opencv2/core/mat.hpp> // for cv::Mat

#include <chrono> // for std::chrono::milliseconds
#include <condition_variable> // for std::condition_variable
#include <mutex> // for std::mutex
#include <vector> // for std::vector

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
        [[nodiscard]] Status SetInput(const cv::Mat& source, const InferenceOptions& requestOptions) noexcept;

        [[nodiscard]] Status Wait() const;

        [[nodiscard]] WaitStatus WaitFor(std::chrono::milliseconds timeout) const;

        void Reset() noexcept;

        cv::Mat image;

        InferenceOptions options;

        // 인퍼런스 결과는 worker 가 작성하고 완료 공개 후에는 읽기 전용으로 사용
        std::vector<ClassificationScore> classification;

    private:
        friend class InferenceSessionImpl;

        mutable std::mutex m_mutex;
        mutable std::condition_variable m_completed;

        bool m_ready = false;
        Status m_status = Status::InvalidArgument;
    };
}