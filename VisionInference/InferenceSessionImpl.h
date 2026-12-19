#pragma once

#include "InferenceInstance.h"
#include "InferenceOptions.h"
#include "InferenceTypes.h"
#include "RequestToken.h"

#include <condition_variable> // for std::condition_variable
#include <cstddef> // for std::size_t
#include <filesystem> // for std::filesystem::path
#include <memory> // for std::shared_ptr
#include <mutex> // for std::mutex
#include <thread> // for std::thread
#include <vector> // for std::vector
#include <span> // for std::span

namespace VisionInference::Detail
{
    struct InferenceRequest;
    class RequestPool;

    class InferenceSessionImpl final
    {
    public:
        InferenceSessionImpl() = default;
        ~InferenceSessionImpl() noexcept;

        InferenceSessionImpl(const InferenceSessionImpl&) = delete;
        InferenceSessionImpl& operator=(const InferenceSessionImpl&) = delete;

        InferenceSessionImpl(InferenceSessionImpl&&) = delete;
        InferenceSessionImpl& operator=(InferenceSessionImpl&&) = delete;

    public:
        [[nodiscard]] Status Open(
            const std::filesystem::path& enginePath,
            const ModelOptions& options) noexcept;

        [[nodiscard]] Status Close() noexcept;

        [[nodiscard]] RequestToken InferenceAsync(
            std::span<const cv::Mat> images,
            const InferenceOptions& options) noexcept;

    private:
        [[nodiscard]] Status CloseLocked() noexcept;

        void WorkerLoop(bool overlapUpload, bool overlapDownload) noexcept;
        void CompleteRequest(InferenceRequest& request, Status status) noexcept;
        void FinishDownload(InferenceRequest& request) noexcept;

        // Open과 Close의 전체 절차를 보호한다.
        std::mutex m_lifecycleMutex;

        // 접수 상태와 큐, 풀 참조, 미완료 개수를 보호한다.
        std::mutex m_queueMutex;
        std::condition_variable m_workAvailable;

        InferenceInstance m_instance;
        std::shared_ptr<RequestPool> m_pool;

        std::vector<std::shared_ptr<InferenceRequest>> m_queue;

        std::size_t m_head = 0;
        std::size_t m_tail = 0;

        // 큐에서 실행을 기다리는 요청 개수
        std::size_t m_queued = 0;

        // 대기 중과 실행 중 요청을 합친 개수
        std::size_t m_pending = 0;

        // 치명적인 GPU 오류 이후에는 재Open까지 신규 접수를 거부한다.
        bool m_failed = false;
        bool m_accepting = false;
        bool m_stopping = false;

        std::thread m_worker;
    };
}
