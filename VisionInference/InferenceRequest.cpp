#include "InferenceRequest.h"

#include <opencv2/core.hpp> // for cv::Mat, CV_8UC3

#include <chrono> // for std::chrono::milliseconds
#include <cstddef> // for std::size_t
#include <limits> // for std::numeric_limits
#include <mutex> // for std::unique_lock, std::mutex
#include <new> // for std::bad_alloc
#include <utility> // for std::move
#include <variant> // for std::holds_alternative

namespace VisionInference::Detail
{
    Status InferenceRequest::SetInput(const cv::Mat& source, const InferenceOptions& requestOptions) noexcept
    {
        if (m_ready ||
            source.empty() ||
            source.dims != 2 ||
            source.type() != CV_8UC3 ||
            source.rows <= 0 ||
            source.cols <= 0 ||
            requestOptions.valueless_by_exception())
        {
            return Status::InvalidArgument;
        }

        constexpr std::size_t maxSize = (std::numeric_limits<std::size_t>::max)();

        const auto width = static_cast<std::size_t>(source.cols);
        const auto height = static_cast<std::size_t>(source.rows);
        const std::size_t rowStride = source.step[0];

        if (width > maxSize / 3)
        {
            return Status::InvalidArgument;
        }

        const std::size_t rowBytes = width * 3;

        if (source.step[1] != 3 ||
            rowStride < rowBytes ||
            rowStride > maxSize / height)
        {
            return Status::InvalidArgument;
        }

        if (std::holds_alternative<SegmentationOptions>(requestOptions))
        {
            if (width > maxSize / height)
            {
                return Status::InvalidArgument;
            }

            const std::size_t pixelCount = width * height;

            // 이 슬롯에 준비된 클래스 맵 저장 한도를 넘는 요청은 거부한다.
            if (segmentationPixelLimit == 0 ||
                pixelCount > segmentationPixelLimit)
            {
                return Status::ResourceExhausted;
            }
        }

        try
        {
            cv::Mat borrowed(source.rows, source.cols, source.type(), source.data, rowStride);

            InferenceOptions preparedOptions = requestOptions;

            options = std::move(preparedOptions);
            image = std::move(borrowed);

            return Status::Ok;
        }
        catch (const std::bad_alloc&)
        {
            return Status::OutOfMemory;
        }
        catch (...)
        {
            return Status::InvalidArgument;
        }
    }

    Status InferenceRequest::Wait() const
    {
        std::unique_lock<std::mutex> lock{ m_mutex };

        m_completed.wait(
            lock,
            [this]
            {
                return m_ready;
            });

        return m_status;
    }

    WaitStatus InferenceRequest::WaitFor(std::chrono::milliseconds timeout) const
    {
        std::unique_lock<std::mutex> lock{ m_mutex };


        if (m_ready)
        {
            return WaitStatus::Ready;
        }

        if (timeout <= std::chrono::milliseconds::zero())
        {
            return WaitStatus::Timeout;
        }

        const bool ready = m_completed.wait_for(
            lock,
            timeout,
            [this]
            {
                return m_ready;
            });

        return ready ? WaitStatus::Ready : WaitStatus::Timeout;
    }

    void InferenceRequest::Reset() noexcept
    {
        image.release();
        options = {};

        result.Clear();

        m_status = Status::InvalidArgument;
        m_ready = false;
    }
}
