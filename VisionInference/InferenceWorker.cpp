#include "InferenceWorker.h"
#include "InferenceInstance.h"

#include <memory> // for std::make_unique
#include <mutex> // for std::lock_guard, std::unique_lock
#include <new> // for std::bad_alloc
#include <utility> // for std::move

InferenceWorker::InferenceWorker(
    InferenceInstance& instance,
    std::mutex& modelMutex)
    : m_instance(instance),
    m_modelMutex(modelMutex),
    m_thread(&InferenceWorker::Run, this)
{

}

InferenceWorker::~InferenceWorker() noexcept
{
    Stop();
}


InferenceStatus InferenceWorker::Submit(
    const VI_ImageView& image,
    float threshold,
    std::future<InferenceCompletion>& completion) noexcept
{
    if (completion.valid())
    {
        return InferenceStatus::InvalidArgument;
    }

    try
    {
        {
            const std::lock_guard<std::mutex> lock{ m_queueMutex };

            if (m_stopping)
            {
                return InferenceStatus::QueueStopped;
            }
        }

        auto work = std::make_unique<WorkItem>();

        const InferenceStatus inputStatus = work->input.SetInput(image, threshold);

        if (inputStatus != InferenceStatus::Ok)
        {
            return inputStatus;
        }

        auto future = work->completion.get_future();
        {
            const std::lock_guard<std::mutex> lock{ m_queueMutex };

            if (m_stopping)
            {
                return InferenceStatus::QueueStopped;
            }

            m_queue.push_back(std::move(work));

            completion = std::move(future);
        }

        m_ready.notify_one();

        return InferenceStatus::Ok;
    }
    catch (const std::bad_alloc&)
    {
        return InferenceStatus::OutOfMemory;
    }
    catch (...)
    {
        return InferenceStatus::InternalError;
    }
}

void InferenceWorker::Run()
{
    for (;;)
    {
        std::unique_ptr<WorkItem> work;

        {
            std::unique_lock<std::mutex> lock(m_queueMutex);
            m_ready.wait(lock, [this]
            {
                return m_stopping || !m_queue.empty();
            });

            // 종료 요청 후에도 접수된 작업을 모두 처리한다.
            if (m_queue.empty())
            {
                return;
            }

            work = std::move(m_queue.front());
            m_queue.pop_front();
        }

        // 추론 중에는 큐 잠금을 풀어 다른 요청을 접수할 수 있게 한다.
        InferenceCompletion completed;

        try
        {
            const VI_ImageView image = work->input.Image();

            {
                const std::lock_guard<std::mutex> lock{ m_modelMutex };

                completed.status = m_instance.Infer(image, work->input.Threshold(), completed.result);
            }
        }
        catch (const std::bad_alloc&)
        {
            completed.result.Reset();
            completed.status = InferenceStatus::OutOfMemory;
        }
        catch (...)
        {
            completed.result.Reset();
            completed.status = InferenceStatus::InternalError;
        }

        work->completion.set_value(std::move(completed));
    }
}

void InferenceWorker::Stop()
{
    const std::lock_guard<std::mutex> stopLock(m_stopMutex);

    {
        const std::lock_guard<std::mutex> queueLock(m_queueMutex);
        m_stopping = true;
    }

    m_ready.notify_all();

    if (m_thread.joinable())
    {
        m_thread.join();
    }
}