#pragma once


#include <stdint.h> // for int32_t, uint32_t, uint8_t
#include <stddef.h> // for size_t, wchar_t

#ifdef VISIONINFERENCE_EXPORTS
#define VI_API __declspec(dllexport)
#else
#define VI_API __declspec(dllimport)
#endif

#define VI_CALL __cdecl

#ifdef __cplusplus
#define VI_NOEXCEPT noexcept
extern "C" {
#else
#define VI_NOEXCEPT
#endif

typedef struct VI_Context* VI_Handle;
typedef struct VI_ResultContext* VI_ResultHandle;
typedef struct VI_RequestContext* VI_RequestHandle;
typedef int32_t VI_Status;

enum ENUM_VI_STATUS
{
    VI_STATUS_OK = 0,
    VI_STATUS_INVALID_ARGUMENT = 1,
    VI_STATUS_OUT_OF_MEMORY = 2,
    VI_STATUS_MODEL_OPEN_FAILED = 3,
    VI_STATUS_INTERNAL_ERROR = 4,
    VI_STATUS_MODEL_NOT_OPEN = 5,
    VI_STATUS_INFERENCE_FAILED = 6,
    VI_STATUS_PREPROCESS_FAILED = 7,
    VI_STATUS_POSTPROCESS_FAILED = 8,
    VI_STATUS_FILE_READ_FAILED = 9,
    VI_STATUS_UNSUPPORTED_MODEL = 10,
    VI_STATUS_RESOURCE_PREPARATION_FAILED = 11,
    VI_STATUS_BUFFER_TOO_SMALL = 12,
    VI_STATUS_QUEUE_STOPPED = 13,
    VI_STATUS_TIMEOUT = 14
};

enum ENUM_VI_PIXEL_FORMAT
{
    VI_PIXEL_FORMAT_BGR8 = 0
};

// 이미지 메모리를 소유하지 않고, 외부 이미지의 정보를 전달한다.
typedef struct VI_ImageView
{
    const uint8_t* data;

    int32_t width;
    int32_t height;

    size_t strideBytes;
    int32_t pixelFormat;
} VI_ImageView;

// 클래스 후보 하나의 값
typedef struct VI_ClassScore
{
    int32_t classId;
    float score;
} VI_ClassScore;

// 결과 배열을 빌려서 읽는 구조체
// items 는 ResultHandle 을 해제하기 전까지만 사용 가능
typedef struct VI_ClassificationView
{
    uint32_t structSize;
    uint32_t abiVersion;

    const VI_ClassScore* items;
    uint32_t count;
} VI_ClassificationView;

enum { VI_RESULT_ABI_VERSION = 1 };

VI_API VI_Status VI_CALL VI_Create(VI_Handle* out_handle) VI_NOEXCEPT;

// 이 핸들을 사용하는 모든 호출이 끝나고,
// 앞으로 새 호출이 시작되지 않는 상태에서만 호출한다.
VI_API void VI_CALL VI_Destroy(VI_Handle handle) VI_NOEXCEPT;

VI_API VI_Status VI_CALL VI_OpenModel(VI_Handle handle, const wchar_t* enginePath, int32_t deviceId) VI_NOEXCEPT;
VI_API VI_Status VI_CALL VI_CloseModel(VI_Handle handle) VI_NOEXCEPT;

VI_API VI_Status VI_CALL VI_InferClassification(
    VI_Handle handle,
    const VI_ImageView* image,
    float threshold,
    VI_ResultHandle* outResult) VI_NOEXCEPT;

// 접수 성공 후 원본을 해제할 수 있다. 추론 완료는 Wait로 확인한다.
VI_API VI_Status VI_CALL VI_SubmitClassification(
    VI_Handle handle, const VI_ImageView* image, float threshold,
    VI_RequestHandle* outRequest) VI_NOEXCEPT;

// 0은 완료 조회, UINT32_MAX는 무기한 대기다. 성공마다 결과 참조 하나를 반환한다.
// 같은 요청의 Wait와 Release는 caller가 순서대로 호출한다.
VI_API VI_Status VI_CALL VI_RequestWait(
    VI_RequestHandle request, uint32_t timeoutMs,
    VI_ResultHandle* outResult) VI_NOEXCEPT;

// 요청 해제는 작업 취소가 아니다.
VI_API void VI_CALL VI_RequestRelease(VI_RequestHandle request) VI_NOEXCEPT;

// sampleIndex는 batch 안의 이미지 번호다. 현재는 0만 가능하다.
VI_API VI_Status VI_CALL VI_ResultGetClassificationView(
    VI_ResultHandle result,
    uint32_t sampleIndex,
    VI_ClassificationView* outView) VI_NOEXCEPT;

// destination=NULL, capacity=0이면 필요한 항목 개수만 조회한다.
VI_API VI_Status VI_CALL VI_ResultCopyClassification(
    VI_ResultHandle result,
    uint32_t sampleIndex,
    VI_ClassScore* destination,
    uint32_t capacity,
    uint32_t* requiredCount) VI_NOEXCEPT;

// 유효한 결과의 소유 참조를 하나 추가한다. nullptr은 허용한다.
VI_API void VI_CALL VI_ResultRetain(VI_ResultHandle result) VI_NOEXCEPT;

// 소유 참조 하나를 반환한다. 마지막 참조가 반환되면 결과를 해제한다.
// 마지막 해제 이후에는 빌린 items도 사용할 수 없다.
VI_API void VI_CALL VI_ResultRelease(VI_ResultHandle result) VI_NOEXCEPT;

#ifdef __cplusplus
}
#endif
