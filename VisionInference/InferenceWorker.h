#pragma once

#include <memory> // for std::unique_ptr
#include <mutex> // for std::mutex
#include <thread> // for std::thread

class InferenceInstance;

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