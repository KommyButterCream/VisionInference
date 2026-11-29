#include "InferenceRequest.h"
#include "ImageValidation.h"

#include <cmath> // for std::isfinite
#include <cstring> // for std::memcpy
#include <limits> // for std::numeric_limits
#include <new> // for std::bad_alloc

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