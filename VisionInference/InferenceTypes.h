#pragma once

namespace VisionInference
{
    enum class Status
    {
        Ok,
        InvalidArgument,
        ModelNotOpen,
        PreprocessFailed,
        ExecutionFailed,
        PostprocessFailed,
        FileReadFailed,
        UnsupportedModel,
        ResourcePreparationFailed,
        ModelOpenFailed,
        OutOfMemory,
        InternalError,
        QueueStopped,

        QueueFull,
        ResourceExhausted,
        UnsupportedOption
    };

    enum class WaitStatus
    {
        Ready,
        Timeout,
        InvalidToken
    };

    enum class TaskKind
    {
        Classification,
        Detection,
        Segmentation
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
