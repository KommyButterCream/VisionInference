#pragma once

namespace VisionInference
{
    enum class Status
    {
        Ok,

        InvalidArgument,
        UnsupportedOption,
        ModelNotOpen,

        FileReadFailed,
        UnsupportedModel,
        ModelOpenFailed,
        ResourcePreparationFailed,
        OutOfMemory,

        PreprocessFailed,
        ExecutionFailed,
        PostprocessFailed,

        QueueStopped,
        QueueFull,
        ResourceExhausted,

        InternalError
    };

    enum class WaitStatus
    {
        Ready,
        Timeout,
        InvalidToken,
        Failed
    };

    enum class TaskKind
    {
        Classification,
        Detection,
        Segmentation
    };

    enum class BatchMode
    {
        Dynamic,
        Fixed
    };

    enum class PipelineMode
    {
        Sequential,     // 기존 단일 Stream 순차 처리
        OverlapUpload,  // 이미지 업로드 중첩
        MultiStream     // 입력·추론·출력 전체 중첩
    };

    enum class ProcessingBackend
    {
        Cpu,
        Cuda
    };

    enum class HostMemoryMode
    {
        Pageable,
        Pinned
    };
}
