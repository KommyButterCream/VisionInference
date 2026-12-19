#pragma once

#include "Export.h"
#include "InferenceTypes.h"

#include <cstddef> // for std::size_t
#include <cstdint> // for std::int32_t, std::uint8_t
#include <memory> // for std::shared_ptr
#include <span> // for std::span
#include <vector> // for std::vector

namespace VisionInference
{
    namespace Detail
    {
        struct InferenceRequest;
    }

    class RequestToken;

    struct ClassificationScore
    {
        std::int32_t classId = -1;
        float score = 0.0f;
    };

    struct DetectionBox
    {
        std::int32_t classId = -1;
        float score = 0.0f;

        float left = 0.0f;
        float top = 0.0f;
        float right = 0.0f;
        float bottom = 0.0f;
    };

    struct SegmentationMap
    {
        std::int32_t width = 0;
        std::int32_t height = 0;

        std::size_t strideBytes = 0;

        std::span<const std::uint8_t> pixels;
    };

    namespace Detail
    {
        struct TaskResult
        {
            // Classification
            std::vector<ClassificationScore> classification;

            // ObjectDetection
            std::vector<DetectionBox> detection;

            // Segmentation
            std::vector<std::uint8_t> segmentation; // 최종 클래스 맵 메모리 소유
            std::int32_t segmentationError = 0;     // 기존 일반 메모리 오류 상태
            std::uint8_t* registeredMap = nullptr;  // CUDA에 등록한 원본 메모리 주소 보관
            std::int32_t* pinnedError = nullptr;    // 	Pinned 메모리 오류 상태 주소
            std::int32_t segmentationWidth = 0;
            std::int32_t segmentationHeight = 0;

            [[nodiscard]] std::int32_t& SegmentationError() noexcept
            {
                return pinnedError ? *pinnedError : segmentationError;
            }

            void Clear() noexcept
            {
                classification.clear();
                detection.clear();

                segmentation.clear();
                SegmentationError() = 0;
                segmentationWidth = 0;
                segmentationHeight = 0;
            }
        };
    }

    class InferenceResult final
    {
    public:
        VI_API InferenceResult() noexcept;
        VI_API ~InferenceResult() noexcept;

        VI_API InferenceResult(const InferenceResult& other) noexcept;
        VI_API InferenceResult& operator=(const InferenceResult& other) noexcept;

        VI_API InferenceResult(InferenceResult&& other) noexcept;
        VI_API InferenceResult& operator=(InferenceResult&& other) noexcept;

    public:
        [[nodiscard]] VI_API Status GetStatus() const noexcept;
        [[nodiscard]] VI_API std::size_t BatchSize() const noexcept;

        [[nodiscard]] VI_API std::span<const ClassificationScore> Classification(std::size_t imageIndex = 0) const noexcept;
        [[nodiscard]] VI_API std::span<const DetectionBox> Detection(std::size_t imageIndex = 0) const noexcept;
        [[nodiscard]] VI_API SegmentationMap Segmentation(std::size_t imageIndex = 0) const noexcept;

    private:
        friend class RequestToken;

        Status m_status = Status::InvalidArgument;

        std::shared_ptr<const Detail::InferenceRequest> m_request;
    };
}
