#pragma once

#include "InferenceOptions.h"

#include "InferenceTypes.h"     // 내부 상태 타입
#include "InferenceTaskTypes.h" // 내부 Task 옵션과 변환 정보
#include "TensorTypes.h"        // 모델 입출력 텐서 정보

struct ExecutionSlot;

namespace VisionInference::Detail
{
    struct ResultData;
}

class InferenceInterface
{
public:
	virtual ~InferenceInterface() = default;

	// 분류·검출·분할 중 어떤 Task인지 반환
	virtual VisionInference::TaskKind Kind() const noexcept = 0;

    // 모델 정보와 고정 옵션을 검증한다.
    virtual VisionInference::Status Configure(const TensorCatalog& tensors, const VisionInference::ModelOptions& options) = 0;

    // 슬롯의 이미지를 읽어 입력 텐서를 만든다.
    virtual VisionInference::Status Preprocess(ExecutionSlot& slot) const = 0;

    // 필요한 GPU 후처리와 D2H 복사를 제출한다.
    // 이 함수 안에서 완료를 기다리지는 않는다.
    virtual VisionInference::Status EnqueuePostprocess(ExecutionSlot& slot) const = 0;

    // 실행기가 완료를 확인한 뒤 최종 결과를 만든다.
    virtual VisionInference::Status BuildResult(const ExecutionSlot& slot, VisionInference::Detail::ResultData& result) const = 0;
};