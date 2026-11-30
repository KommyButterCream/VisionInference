#pragma once

#include "InferenceResult.h"

#include <vector> // for std::vector

namespace VisionInference::Detail
{
    struct ResultData
    {
        // 바깥쪽은 이미지별 결과, 안쪽은 해당 이미지의 클래스 후보다.
        std::vector<std::vector<ClassificationScore>> classification;

        void Reset() noexcept
        {
            // 후보 배열의 확보 용량은 유지한다.
            for (auto& scores : classification) scores.clear();
        }
    };
}