#pragma once

#include "InferenceOptions.h"
#include "InferenceTypes.h"

#include <opencv2/core/mat.hpp> // cv::Mat

#include <cstddef> // for std::size_t
#include <cstdint> // for std::uint8_t
#include <memory> // for std::shared_ptr

namespace VisionInference::Detail
{
    struct RequestState;
    struct ResultData;

    struct InferenceRequest
    {
        [[nodiscard]] Status SetInput(const cv::Mat& image, const InferenceOptions& options) noexcept;

        const std::uint8_t* data = nullptr;

        int width = 0;
        int height = 0;
        std::size_t strideBytes = 0;

        InferenceOptions options;

        std::shared_ptr<RequestState> state;
        std::shared_ptr<ResultData> result;
    };
}