#include "RequestPool.h"

#include <cstddef> // for std::size_t
#include <cstdint> // for std::int32_t, std::uint8_t
#include <limits> // for std::numeric_limits
#include <memory> // for std::shared_ptr
#include <mutex> // for std::lock_guard, std::mutex
#include <utility> // for std::move

namespace VisionInference::Detail
{
    std::shared_ptr<RequestPool> RequestPool::Create(
        std::size_t capacity,
        TaskKind taskKind,
        std::size_t resultCapacity,
        std::size_t maxBatchSize,
        std::size_t resultBufferBudgetBytes) noexcept
    {
        if (capacity == 0 || resultCapacity == 0 || maxBatchSize == 0)
        {
            return nullptr;
        }

        // CLS/OBJ의 결과 인덱스 제한이며 SEG 픽셀 수에는 적용하지 않는다.
        if ((taskKind == TaskKind::Classification || taskKind == TaskKind::Detection) &&
            resultCapacity > static_cast<std::size_t>((std::numeric_limits<std::int32_t>::max)()))
        {
            return nullptr;
        }

        std::size_t elementBytes = 0;

        switch (taskKind)
        {
        case TaskKind::Classification:
            elementBytes = sizeof(ClassificationScore);
            break;

        case TaskKind::Detection:
            elementBytes = sizeof(DetectionBox);
            break;

        case TaskKind::Segmentation:
            elementBytes = sizeof(std::uint8_t);
            break;

        default:
            return nullptr;
        }

        constexpr std::size_t maxSize = (std::numeric_limits<std::size_t>::max)();

        if (resultCapacity > maxSize / elementBytes)
        {
            return nullptr;
        }

        const std::size_t bytesPerImage = resultCapacity * elementBytes;

        if (maxBatchSize > maxSize / bytesPerImage)
        {
            return nullptr;
        }

        const std::size_t bytesPerRequest = maxBatchSize * bytesPerImage;

        if (capacity > maxSize / bytesPerRequest)
        {
            return nullptr;
        }
       
        const std::size_t requiredBytes = capacity * bytesPerRequest;
        const std::size_t budget = resultBufferBudgetBytes == 0 ? requiredBytes : resultBufferBudgetBytes;

        if (requiredBytes > budget)
        {
            return nullptr;
        }

        try
        {
            auto pool = std::shared_ptr<RequestPool>(new RequestPool(capacity));

            std::size_t remainingBytes = budget;

            for (auto& request : pool->m_requests)
            {
                // 실제 요청 수량과 별개로 슬롯마다 최대 개수까지 준비한다.
                request.images.resize(maxBatchSize);
                request.results.resize(maxBatchSize);

                if (taskKind == TaskKind::Segmentation)
                {
                    request.segmentationPixelLimit = resultCapacity;
                }

                for (auto& result : request.results)
                {
                    std::size_t reservedCount = 0;

                    switch (taskKind)
                    {
                    case TaskKind::Classification:
                        result.classification.reserve(resultCapacity);
                        reservedCount = result.classification.capacity();
                        break;

                    case TaskKind::Detection:
                        result.detection.reserve(resultCapacity);
                        reservedCount = result.detection.capacity();
                        break;

                    case TaskKind::Segmentation:
                        result.segmentation.reserve(resultCapacity);
                        reservedCount = result.segmentation.capacity();
                        break;

                    default:
                        return nullptr;
                    }

                    if (reservedCount > remainingBytes / elementBytes)
                    {
                        return nullptr;
                    }

                    remainingBytes -= reservedCount * elementBytes;
                }
            }

            return pool;
        }
        catch (...)
        {
            return nullptr;
        }
    }

    RequestPool::RequestPool(std::size_t capacity)
        : m_requests(capacity)
        , m_freeIndices(capacity)
    {
        for (std::size_t index = 0; index < capacity; ++index)
        {
            m_freeIndices[index] = capacity - 1 - index;
        }
    }

    std::shared_ptr<InferenceRequest> RequestPool::Acquire()
    {
        // 풀의 수명을 유지해줄 참조를 확보
        // 인퍼런스 세션이 자신의 풀 참조를 해제해도
        // 요청을 보관한 토큰이나 결과가 남아있으면 풀은 유지되어있다.
        auto pool = shared_from_this();

        std::size_t index = 0;

        {
            std::lock_guard<std::mutex> lock{ m_mutex };

            if (m_freeIndices.empty())
            {
                return nullptr;
            }

            index = m_freeIndices.back();
            m_freeIndices.pop_back();
        }

        InferenceRequest* request = &m_requests[index];

        // Deleter 설정한 shared ptr 반환
        return std::shared_ptr<InferenceRequest>(
            request,
            [pool = std::move(pool), index](InferenceRequest*) noexcept
            {
                pool->Release(index);
            });
    }

    void RequestPool::Release(std::size_t index) noexcept
    {
        m_requests[index].Reset();

        {
            // 초기화가 끝난 슬롯만 다른 접수 스레드에 공개한다.
            std::lock_guard lock(m_mutex);
            m_freeIndices.push_back(index);
        }
    }
}
