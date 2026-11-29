#pragma once

#include "VisionInference.h"
#include "InferenceTypes.h"
#include "InferenceOptions.h"

#include <opencv2/core/mat.hpp> // cv::Mat

#include <memory> // for std::shared_ptr
#include <cstddef> // for std::size_t
#include <cstdint> // for std::uint8_t
#include <vector> // for std::vector

namespace VisionInference::Detail
{
    struct RequestState;

    struct InferenceRequest
    {
        [[nodiscard]] Status SetInput(const cv::Mat& image, const InferenceOptions& options) noexcept;

        const std::uint8_t* data = nullptr;

        int width = 0;
        int height = 0;
        std::size_t strideBytes = 0;

        InferenceOptions options;

        std::shared_ptr<RequestState> state;
    };
}

class InferenceRequest final
{
public:
    InferenceRequest() = default;
    ~InferenceRequest() = default;

    // 큰 입력 이미지가 실수로 복사되는 것을 방지한다.
    InferenceRequest(const InferenceRequest&) = delete;
    InferenceRequest& operator=(const InferenceRequest&) = delete;

    // 큐에서는 요청 객체를 unique_ptr로 전달할 예정이다.
    InferenceRequest(InferenceRequest&&) = delete;
    InferenceRequest& operator=(InferenceRequest&&) = delete;

    InferenceStatus SetInput(const VI_ImageView& image, float threshold) noexcept;

    VI_ImageView Image() const noexcept;
    float Threshold() const noexcept;

private:
    std::vector<std::uint8_t> m_pixels;

    int32_t m_width = 0;
    int32_t m_height = 0;
    std::size_t m_strideBytes = 0;

    float m_threshold = 0.0f;
};
