#include "RequestToken.h"
#include "RequestState.h"

#include <chrono> // for std::chrono::milliseconds
#include <utility> // for std::exchange, std::move

namespace VisionInference
{
    RequestToken::RequestToken() noexcept = default;
    RequestToken::~RequestToken() noexcept = default;

    RequestToken::RequestToken(const RequestToken& other) noexcept = default;
    RequestToken& RequestToken::operator=(const RequestToken& other) noexcept = default;

    RequestToken::RequestToken(RequestToken&& other) noexcept
        : m_submitStatus(std::exchange(other.m_submitStatus, VisionInference::Status::InvalidArgument))
        , m_state(std::move(other.m_state))
    {
    }

    RequestToken& RequestToken::operator=(RequestToken&& other) noexcept
    {
        if (this == &other)
        {
            return *this;
        }

        m_submitStatus = std::exchange(other.m_submitStatus, VisionInference::Status::InvalidArgument);

        m_state = std::move(other.m_state);

        return *this;
    }

    VisionInference::Status RequestToken::SubmitStatus() const noexcept
    {
        return m_submitStatus;
    }

    RequestToken::operator bool() const noexcept
    {
        // 접수 성공과 유효한 완료 저장소를 함께 확인한다.
        return m_submitStatus == VisionInference::Status::Ok && m_state != nullptr;
    }

    WaitStatus RequestToken::WaitFor(std::chrono::milliseconds timeout) const noexcept
    {
        if (!static_cast<bool>(*this))
        {
            return WaitStatus::InvalidToken;
        }

        return m_state->WaitFor(timeout);
    }

    InferenceResult RequestToken::GetResult() const noexcept
    {
        if (!static_cast<bool>(*this))
        {
            InferenceResult result;

            // 접수 실패는 기다리지 않고 그대로 반환한다.
            // 성공 상태인데 저장소가 없다면 내부 불일치다.
            result.m_status =
                m_submitStatus == VisionInference::Status::Ok
                ? VisionInference::Status::InternalError
                : m_submitStatus;

            return result;
        }

        // 완료까지 기다린 뒤 같은 결과 저장소를 공유한다.
        return m_state->GetResult();
    }
}