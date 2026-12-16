#include "InferenceRequest.h"

#include <opencv2/core.hpp> // for cv::Mat, CV_8UC3

#include <chrono> // for std::chrono::milliseconds
#include <cstddef> // for std::size_t
#include <limits> // for std::numeric_limits
#include <mutex> // for std::unique_lock, std::mutex
#include <new> // for std::bad_alloc
#include <utility> // for std::move
#include <variant> // for std::holds_alternative
#include <span> // for std::span

namespace VisionInference::Detail
{
    Status InferenceRequest::SetInput(
        std::span<const cv::Mat> sources,
        const InferenceOptions& requestOptions) noexcept
    {
        if (m_ready || batchSize != 0 || sources.empty() ||
            sources.size() > images.size() || sources.size() > results.size() ||
            requestOptions.valueless_by_exception())
        {
            return Status::InvalidArgument;
        }

        constexpr std::size_t maxSize = (std::numeric_limits<std::size_t>::max)();
        const bool segmentation = std::holds_alternative<SegmentationOptions>(requestOptions);

        // 한 장이라도 유효하지 않으면 슬롯을 변경하지 않는다.
        for (const cv::Mat& source : sources)
        {
            if (source.empty() || source.dims != 2 || source.type() != CV_8UC3 ||
                source.rows <= 0 || source.cols <= 0)
            {
                return Status::InvalidArgument;
            }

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

            if (segmentation)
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
        }

        try
        {
            for (std::size_t i = 0; i < sources.size(); ++i)
            {
                const auto& source = sources[i];

                // 헤더만 보관하고 원본 픽셀의 수명은 호출자가 관리한다.
                cv::Mat borrowed(source.rows, source.cols, source.type(), source.data, source.step[0]);
                images[i] = std::move(borrowed);
            }

            options = requestOptions;
            batchSize = sources.size();

            return Status::Ok;
        }
        catch (const std::bad_alloc&)
        {
            Reset();
            return Status::OutOfMemory;
        }
        catch (...)
        {
            Reset();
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
        // 입력 준비 중 예외가 발생하면 batchSize가 아직 0일 수 있다.
        for (auto& image : images)
        {
            image.release();
        }

        // 슬롯별 결과 배열의 예약 용량은 유지한다.
        for (auto& result : results)
        {
            result.Clear();
        }

        batchSize = 0;
        options = {};

        m_status = Status::InvalidArgument;
        m_ready = false;
    }
}
