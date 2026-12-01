#pragma once

#include "Export.h"
#include "InferenceResult.h"
#include "InferenceTypes.h"

#include <chrono> // for std::chrono::milliseconds
#include <memory> // for std::shared_ptr

namespace VisionInference
{
    namespace Detail
    {
        struct RequestState;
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
        [[nodiscard]] VI_API VisionInference::Status SubmitStatus() const noexcept;

        [[nodiscard]] VI_API explicit operator bool() const noexcept;

        [[nodiscard]] VI_API WaitStatus WaitFor(std::chrono::milliseconds timeout) const noexcept;

        [[nodiscard]] VI_API InferenceResult GetResult() const noexcept;

    private:
        friend class Detail::InferenceSessionImpl;

        VisionInference::Status m_submitStatus = VisionInference::Status::InvalidArgument;

        std::shared_ptr<Detail::RequestState> m_state;
    };
}