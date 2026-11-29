#include "InferenceRequest.h"
#include "ImageValidation.h"

#include <cmath> // for std::isfinite
#include <cstring> // for std::memcpy
#include <limits> // for std::numeric_limits
#include <new> // for std::bad_alloc

namespace VisionInference::Detail
{
    Status InferenceRequest::SetInput(const cv::Mat& image, const InferenceOptions& inputOptions) noexcept
    {
        // 현재 지원하는 입력은 2차원 BGR8 이미지다.
        if (image.empty() ||
            image.dims != 2 ||
            image.type() != CV_8UC3 ||
            image.cols <= 0 ||
            image.rows <= 0)
        {
            return Status::InvalidArgument;
        }

        const float threshold = inputOptions.classificationThreshold;

        if (!std::isfinite(threshold) || threshold < 0.0f || threshold > 1.0f)
        {
            return Status::InvalidArgument;
        }

        const auto imageWidth = static_cast<std::size_t>(image.cols);
        const auto imageHeight = static_cast<std::size_t>(image.rows);
        constexpr auto maxSize = (std::numeric_limits<std::size_t>::max)();

        if (imageWidth > maxSize / 3)
        {
            return Status::InvalidArgument;
        }

        const std::size_t rowBytes = imageWidth * 3;
        const std::size_t rowStride = image.step[0];

        if (rowStride < rowBytes)
        {
            return Status::InvalidArgument;
        }

        // 마지막 행까지 접근할 때 크기 계산이 넘치지 않아야 한다.
        if (imageHeight > 1 && rowStride > (maxSize - rowBytes) / (imageHeight - 1))
        {
            return Status::InvalidArgument;
        }

        // 모든 검증이 끝난 뒤 메타데이터만 교체한다.
        data = image.data;
        width = image.cols;
        height = image.rows;
        strideBytes = rowStride;
        options = inputOptions;

        return Status::Ok;
    }
}

InferenceStatus InferenceRequest::SetInput(const VI_ImageView& image, float threshold) noexcept
{
    if (!IsValidImageView(image) ||
        !std::isfinite(threshold) ||
        threshold < 0.0f ||
        threshold > 1.0f)
    {
        return InferenceStatus::InvalidArgument;
    }

    const auto width = static_cast<std::size_t>(image.width);
    const auto height = static_cast<std::size_t>(image.height);
    constexpr auto maxSize = (std::numeric_limits<std::size_t>::max)();

    // BGR8은 픽셀당 3바이트다.
    if (width > maxSize / 3)
    {
        return InferenceStatus::InvalidArgument;
    }

    const std::size_t rowBytes = width * 3;

    if (height > maxSize / rowBytes)
    {
        return InferenceStatus::InvalidArgument;
    }

    // 마지막 행의 시작 위치와 읽을 길이를 더해도 넘치지 않아야 한다.
    if (height > 1 && image.strideBytes > (maxSize - rowBytes) / (height - 1))
    {
        return InferenceStatus::InvalidArgument;
    }

    const std::size_t totalBytes = rowBytes * height;

    try
    {
        std::vector<std::uint8_t> pixels;

        if (totalBytes > pixels.max_size())
        {
            return InferenceStatus::InvalidArgument;
        }

        pixels.resize(totalBytes);

        for (std::size_t row = 0; row < height; ++row)
        {
            const auto* source = image.data + row * image.strideBytes;

            auto* destination = pixels.data() + row * rowBytes;

            std::memcpy(destination, source, rowBytes);
        }

        // 복사가 모두 끝난 뒤 입력을 교체한다.
        // 검증 또는 할당 실패 시 기존 입력은 유지된다.
        m_pixels.swap(pixels);

        m_width = image.width;
        m_height = image.height;
        m_strideBytes = rowBytes;
        m_threshold = threshold;

        return InferenceStatus::Ok;
    }
    catch (const std::bad_alloc&)
    {
        return InferenceStatus::OutOfMemory;
    }
    catch (...)
    {
        return InferenceStatus::InternalError;
    }
}

VI_ImageView InferenceRequest::Image() const noexcept
{
    VI_ImageView image{};

    image.data = m_pixels.empty() ? nullptr : m_pixels.data();
    image.width = m_width;
    image.height = m_height;
    image.strideBytes = m_strideBytes;
    image.pixelFormat = VI_PIXEL_FORMAT_BGR8;

    return image;
}

float InferenceRequest::Threshold() const noexcept
{
    return m_threshold;
}