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

// 기존 내부 코드의 단계적 이관을 위한 임시 별칭이다.
// 상태 코드 자체를 두 벌 정의하지 않는다.
using InferenceStatus = VisionInference::Status;