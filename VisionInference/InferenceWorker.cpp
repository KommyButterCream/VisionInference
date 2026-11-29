#include "InferenceWorker.h"
#include "InferenceInstance.h"
#include "RequestQueue.h"
#include "ResultData.h"

#include <exception> // for std::terminate
#include <thread> // for std::thread, std::this_thread::get_id
#include <memory> // for std::make_unique, std::unique_ptr, std::shared_ptr, std::make_shared
#include <mutex> // for std::lock_guard, std::unique_lock
#include <new> // for std::bad_alloc
#include <utility> // for std::move


namespace VisionInference::Detail
{
    InferenceWorker::InferenceWorker(::InferenceInstance& instance, RequestQueue& queue) noexcept
        : m_instance(instance)
        , m_queue(queue)
    {
    }

    std::unique_ptr<InferenceWorker> InferenceWorker::Create(::InferenceInstance& instance, RequestQueue& queue) noexcept
    {
        if (!instance.IsOpen())
        {
            return nullptr;
        }

        try
        {
            auto worker = std::unique_ptr<InferenceWorker>(new InferenceWorker(instance, queue));

            worker->m_thread = std::thread(&InferenceWorker::Run, worker.get());

            return worker;
        }
        catch (...)
        {
            return nullptr;
        }
    }

    InferenceWorker::~InferenceWorker() noexcept
    {
        Stop();
    }

    void InferenceWorker::Stop() noexcept
    {
        std::lock_guard<std::mutex> lock(m_stopMutex);

        if (!m_thread.joinable())
        {
            return;
        }

        // 자기 스레드를 join하는 잘못된 호출은 허용하지 않는다.
        if (m_thread.get_id() == std::this_thread::get_id())
        {
            std::terminate();
        }

        m_queue.StopAccepting();
        m_thread.join();
    }

    void InferenceWorker::Run() noexcept
    {
        while (auto request = m_queue.WaitPop())
        {
            Status status = Status::InternalError;
            std::shared_ptr<ResultData> data;

            try
            {
                VI_ImageView image{};

                image.data = request->data;
                image.width = request->width;
                image.height = request->height;
                image.strideBytes = request->strideBytes;
                image.pixelFormat = VI_PIXEL_FORMAT_BGR8;

                ::ResultBuilder result;

                status = m_instance.Infer(
                    image,
                    request->options.classificationThreshold,
                    result);

                if (status == Status::Ok)
                {
                    const auto classification = result.Classification();

                    if (classification.size() != 1)
                    {
                        status = Status::PostprocessFailed;
                    }
                    else
                    {
                        data = std::make_shared<ResultData>();

                        data->classification.resize(1);

                        auto& destination = data->classification[0];
                        const auto& source = classification[0].scores;

                        destination.reserve(source.size());

                        for (const auto& score : source)
                        {
                            destination.push_back(ClassificationScore{ score.classId, score.score });
                        }
                    }
                }
            }
            catch (const std::bad_alloc&)
            {
                status = Status::OutOfMemory;
            }
            catch (...)
            {
                status = Status::InternalError;
            }

            if (status != Status::Ok)
            {
                data.reset();
            }

            // 현재 Infer는 필요한 GPU 동기화와 CPU 후처리까지
            // 수행한 뒤 반환하므로 여기서 요청을 완료할 수 있다.
            if (!m_queue.Finish(
                *request,
                status,
                std::move(data)))
            {
                // worker와 큐의 요청 대응이 깨진 내부 오류다.
                std::terminate();
            }
        }
    }
}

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
