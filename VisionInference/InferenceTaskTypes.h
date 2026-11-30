#pragma once


#include <cstdint> // for std::int32_t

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