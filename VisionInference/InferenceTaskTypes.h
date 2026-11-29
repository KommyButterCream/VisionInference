#pragma once

#include "InferenceOptions.h"

#include <cstdint> // for std::int32_t

// 기존 내부 코드가 새 타입을 사용하도록 하는 임시 별칭이다.
using InferenceTaskKind = VisionInference::TaskKind;
using ProcessingBackend = VisionInference::ProcessingBackend;
using ModelOptions = VisionInference::ModelOptions;

// 전처리 결과를 원본 좌표로 복원할 때 사용하는 내부 정보다.
struct ImageTransform
{
    std::int32_t originalWidth = 0;
    std::int32_t originalHeight = 0;

    std::int32_t resizedWidth = 0;
    std::int32_t resizedHeight = 0;

    std::int32_t cropLeft = 0;
    std::int32_t cropTop = 0;

    std::int32_t targetWidth = 0;
    std::int32_t targetHeight = 0;
};