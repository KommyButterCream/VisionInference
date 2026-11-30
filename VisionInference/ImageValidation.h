#pragma once

#include <opencv2/core/mat.hpp> // cv::Mat, CV_8UC3

#include <cstddef> // for std::size_t
#include <limits> // for std::numeric_limits

inline bool IsValidImage(const cv::Mat& image) noexcept
{
    if (image.empty() ||
        image.dims != 2 ||
        image.type() != CV_8UC3 ||
        image.cols <= 0 ||
        image.rows <= 0)
    {
        return false;
    }

    const auto width = static_cast<std::size_t>(image.cols);
    const auto height = static_cast<std::size_t>(image.rows);

    constexpr auto maxSize = (std::numeric_limits<std::size_t>::max)();

    if (width > maxSize / 3)
    {
        return false;
    }

    const std::size_t rowBytes = width * 3;
    const std::size_t stride = image.step[0];

    if (stride < rowBytes)
    {
        return false;
    }

    // 마지막 행까지 접근하는 크기 계산이 넘치지 않아야 한다.
    if (height > 1 && stride > (maxSize - rowBytes) / (height - 1))
    {
        return false;
    }

    return true;
}