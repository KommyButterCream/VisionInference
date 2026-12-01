#pragma once

#include "Export.h"
#include "InferenceTypes.h"
#include "InferenceResult.h"

#include <chrono> // for std::chrono::milliseconds
#include <memory> // for std::shared_ptr

namespace VisionInference
{
    namespace Detail
    {
        struct InferenceRequest;
        class InferenceSessionImpl;
    }
    
    class RequestToken final
    {
    public:
        VI_API RequestToken() noexcept;
        VI_API ~RequestToken() noexcept;

        VI_API RequestToken(const RequestToken& other) noexcept;
        VI_API RequestToken& operator=(const RequestToken& other) noexcept;

        VI_API RequestToken(RequestToken&& other) noexcept;
        VI_API RequestToken& operator=(RequestToken&& other) noexcept;

    public:
        // 요청 접수의 성공 여부
        [[nodiscard]] VI_API Status SubmitStatus() const noexcept;

        // 정상적으로 접수된 요청을 보유하는지 확인
        [[nodiscard]] VI_API explicit operator bool() const noexcept;

        // 타임아웃은 요청을 취소하지 않음
        [[nodiscard]] VI_API WaitStatus WaitFor(std::chrono::milliseconds timeout) const noexcept;

        // 완료까지 기다린 뒤 결과 저장소를 공유하는 객체 반환
        [[nodiscard]] VI_API InferenceResult GetResult() const noexcept;

    private:
        friend class Detail::InferenceSessionImpl;

        Status m_submitStatus = Status::InvalidArgument;

        std::shared_ptr<Detail::InferenceRequest> m_request;
    };

}
