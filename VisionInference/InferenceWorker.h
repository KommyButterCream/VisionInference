#pragma once

#include "InferenceRequest.h"
#include "InferenceResult.h"

#include <condition_variable> // for std::condition_variable
#include <deque> // for std::deque
#include <future> // for std::future, std::promise
#include <memory> // for std::unique_ptr
#include <mutex> // for std::mutex
#include <thread> // for std::thread

class InferenceInstance;

// 비동기 작업 하나의 완료 상태와 결과다.
struct InferenceCompletion
{
    InferenceStatus status = InferenceStatus::InternalError;
    ResultBuilder result;
};

namespace VisionInference::Detail
{
    class RequestQueue;

    class InferenceWorker final
    {
    public:
        [[nodiscard]] static std::unique_ptr<InferenceWorker> Create(
            ::InferenceInstance& instance,
            RequestQueue& queue) noexcept;

        ~InferenceWorker() noexcept;

        void Stop() noexcept;

    private:
        InferenceWorker(::InferenceInstance& instance, RequestQueue& queue) noexcept;

        void Run() noexcept;

    private:
        ::InferenceInstance& m_instance;
        RequestQueue& m_queue;

        std::mutex m_stopMutex;
        std::thread m_thread;
    };
}

class InferenceWorker final
{
public:
    InferenceWorker(InferenceInstance& instance, std::mutex& modelMutex);

    ~InferenceWorker() noexcept;

    InferenceWorker(const InferenceWorker&) = delete;
    InferenceWorker& operator=(const InferenceWorker&) = delete;

    InferenceWorker(InferenceWorker&&) = delete;
    InferenceWorker& operator=(InferenceWorker&&) = delete;

    InferenceStatus Submit(
        const VI_ImageView& image,
        float threshold,
        std::future<InferenceCompletion>& completion) noexcept;

    // 외부 스레드에서 모델 잠금을 잡지 않고 호출한다. 접수된 작업을 모두 처리한다.
    void Stop();

private:
    struct WorkItem
    {
        InferenceRequest input;
        std::promise<InferenceCompletion> completion;
    };

    void Run();

private:
    InferenceInstance& m_instance;
    std::mutex& m_modelMutex;

    std::mutex m_queueMutex;
    std::condition_variable m_ready;
    std::deque<std::unique_ptr<WorkItem>> m_queue;

    bool m_stopping = false;

    std::mutex m_stopMutex;

    std::thread m_thread;
};

