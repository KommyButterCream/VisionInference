#include "RequestToken.h"
#include "InferenceRequest.h"

#include <chrono> // for std::chrono::milliseconds
#include <utility> // for std::exchange, std::move

namespace VisionInference
{
    RequestToken::RequestToken() noexcept = default;
    RequestToken::~RequestToken() noexcept = default;

    RequestToken::RequestToken(const RequestToken& other) noexcept = default;
    RequestToken& RequestToken::operator=(const RequestToken& other) noexcept = default;

    RequestToken::RequestToken(RequestToken&& other) noexcept
        : m_submitStatus(std::exchange(other.m_submitStatus, Status::InvalidArgument))
        , m_request(std::move(other.m_request))
    {
    }

    RequestToken& RequestToken::operator=(RequestToken&& other) noexcept
    {
        if (this != &other)
        {
            m_submitStatus = std::exchange(other.m_submitStatus, Status::InvalidArgument);

            m_request = std::move(other.m_request);
        }

        return *this;
    }

    Status RequestToken::SubmitStatus() const noexcept
    {
        return m_submitStatus;
    }

    RequestToken::operator bool() const noexcept
    {
        return m_submitStatus == Status::Ok && m_request != nullptr;
    }

    WaitStatus RequestToken::WaitFor(std::chrono::milliseconds timeout) const noexcept
    {
        if (m_submitStatus != Status::Ok || !m_request)
        {
            return WaitStatus::InvalidToken;
        }

        try
        {
            return m_request->WaitFor(timeout);
        }
        catch (...)
        {
            // 대기 도구의 오류를 타임아웃과 구분한다.
            return WaitStatus::Failed;
        }
    }

    InferenceResult RequestToken::GetResult() const noexcept
    {
        InferenceResult result;

        if (m_submitStatus != Status::Ok)
        {
            result.m_status = m_submitStatus;
            return result;
        }

        if (!m_request)
        {
            result.m_status = Status::InternalError;
            return result;
        }

        try
        {
            // 완료 상태를 확인한 뒤에만 결과 저장소를 공개한다.
            result.m_status = m_request->Wait();
            result.m_request = m_request;
        }
        catch (...)
        {
            result.m_status = Status::InternalError;
        }

        return result;
    }
}
