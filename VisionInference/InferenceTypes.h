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
