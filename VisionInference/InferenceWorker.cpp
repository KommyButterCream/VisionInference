#include "InferenceWorker.h"
#include "InferenceInstance.h"
#include "RequestQueue.h"
#include "ResultData.h"

#include <opencv2/core/mat.hpp> // cv::Mat, CV_8UC3

#include <cstdint> // for std::uint8_t
#include <exception> // for std::terminate
#include <memory> // for std::unique_ptr
#include <mutex> // for std::lock_guard
#include <new> // for std::bad_alloc
#include <thread> // for std::thread, std::this_thread::get_id
#include <utility> // for std::move
#include <variant> // for std::get_if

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
            auto data = std::move(request->result);

            try
            {
                // 외부 픽셀을 소유하지 않는 헤더다. 픽셀은 수정하지 않는다.
                const cv::Mat image(request->height, request->width, CV_8UC3,
                    const_cast<std::uint8_t*>(request->data), request->strideBytes);


                const auto* classification = std::get_if<ClassificationOptions>(&request->options);

                if (classification == nullptr)
                {
                    status = Status::InvalidArgument;
                }
                else
                {
                    status = m_instance.Infer(image, classification->threshold, *data);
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
