#include "InferenceRequest.h"
#include "ImageValidation.h"

#include <cmath> // for std::isfinite

namespace VisionInference::Detail
{
    Status InferenceRequest::SetInput(const cv::Mat& image, const InferenceOptions& inputOptions) noexcept
    {
        const float threshold = inputOptions.classificationThreshold;

        if (!IsValidImage(image) ||
            !std::isfinite(threshold) ||
            threshold < 0.0f ||
            threshold > 1.0f)
        {
            return Status::InvalidArgument;
        }

        // 검증 성공 후 메타데이터만 교체한다.
        data = image.data;
        width = image.cols;
        height = image.rows;
        strideBytes = image.step[0];
        options = inputOptions;

        return Status::Ok;
    }
}