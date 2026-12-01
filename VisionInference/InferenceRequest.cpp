#include "InferenceRequest.h"
#include "ImageValidation.h"

#include <cmath> // for std::isfinite
#include <variant> // for std::get_if

namespace VisionInference::Detail
{
    Status InferenceRequest::SetInput(const cv::Mat& image, const InferenceOptions& inputOptions) noexcept
    {
        // 현재는 classification만 지원한다. 모델별 검증은 Task 정리 단계에서 옮긴다.
        const auto* classification = std::get_if<ClassificationOptions>(&inputOptions);
        if (classification == nullptr)
        {
            return Status::InvalidArgument;
        }

        const float threshold = classification->threshold;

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
        // 옵션은 값으로 보관하고 이미지 픽셀은 빌려 사용한다.
        options = inputOptions;

        return Status::Ok;
    }
}
