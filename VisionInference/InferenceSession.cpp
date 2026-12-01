#include "InferenceSession.h"
#include "InferenceInstance.h"
#include "InferenceRequest.h"
#include "InferenceWorker.h"
#include "RequestQueue.h"
#include "RequestState.h"
#include "RequestStatePool.h"
#include "ResultDataPool.h"

#include <cstddef> // for std::size_t
#include <limits> // for std::numeric_limits

#include <filesystem> // for std::filesystem::path
#include <memory> // for std::unique_ptr, std::shared_ptr, std::make_unique
#include <mutex> // for std::mutex, std::lock_guard
#include <new> // for std::bad_alloc
#include <utility> // for std::move

namespace VisionInference::Detail
{
	class InferenceSessionImpl final
	{
	public:
		~InferenceSessionImpl() noexcept
		{
			Close();
		}

		Status Open(const std::filesystem::path& enginePath, const ModelOptions& options) noexcept;

		Status Close() noexcept;

		RequestToken InferenceAsync(const cv::Mat& image, const InferenceOptions& options) noexcept;

	private:
		void CloseResources() noexcept;

	private:
		std::mutex m_lifecycleMutex;

		std::mutex m_submitMutex;
		Status m_acceptStatus = Status::ModelNotOpen;

		::InferenceInstance m_instance;

		std::shared_ptr<RequestStatePool> m_statePool;
        std::shared_ptr<ResultDataPool> m_resultPool;
		std::unique_ptr<RequestQueue> m_queue;
		std::unique_ptr<InferenceWorker> m_worker;
	};

	void InferenceSessionImpl::CloseResources() noexcept
	{
		{
			std::lock_guard<std::mutex> lock{ m_submitMutex };

			m_acceptStatus = Status::QueueStopped;
		}

		if (m_worker)
		{
			m_worker->Stop();
		}

		m_worker.reset();

		{
			std::lock_guard<std::mutex> lock{ m_submitMutex };

			m_queue.reset();

			m_statePool.reset();
            m_resultPool.reset();

			m_acceptStatus = Status::ModelNotOpen;
		}

		m_instance.Close();
	}
	
	Status InferenceSessionImpl::Open(const std::filesystem::path& enginePath, const ModelOptions& options) noexcept
	{
		std::lock_guard<std::mutex> lock(m_lifecycleMutex);

		CloseResources();

		if (enginePath.empty() || options.deviceId < 0)
		{
			return Status::InvalidArgument;
		}

		if (options.executionSlotCount == 0 ||
			options.maxBatchSize == 0)
		{
			return Status::InvalidArgument;
		}

		if (options.taskKind != TaskKind::Classification ||
			options.preprocessBackend != ProcessingBackend::Cpu ||
			options.postprocessBackend != ProcessingBackend::Cpu ||
			options.hostMemoryMode != HostMemoryMode::Pageable ||
			options.executionSlotCount != 1 ||
			options.maxBatchSize != 1)
		{
			return Status::UnsupportedOption;
		}

		auto queue = RequestQueue::Create(options.maxPendingRequests);

		if (!queue)
		{
			return Status::ResourcePreparationFailed;
		}

		const auto stateCapacity =
			options.requestStateCapacity == 0
			? options.maxPendingRequests
			: options.requestStateCapacity;

		// 실행 한도보다 작은 상태 풀을 설정하지 않도록 한다.
		if (stateCapacity < options.maxPendingRequests)
		{
			return Status::InvalidArgument;
		}

		auto statePool = RequestStatePool::Create(stateCapacity);

		if (!statePool)
		{
			return Status::ResourcePreparationFailed;
		}

		const Status openStatus = m_instance.Open(enginePath, options.deviceId);

		if (openStatus != Status::Ok)
		{
			m_instance.Close();
			return openStatus;
		}

        const std::size_t classCount = m_instance.ClassificationClassCount();
        constexpr auto maxSize = (std::numeric_limits<std::size_t>::max)();
        if (classCount == 0 || classCount > maxSize / sizeof(ClassificationScore))
        {
            m_instance.Close();
            return Status::ResourcePreparationFailed;
        }
        const auto bytesPerResult = classCount * sizeof(ClassificationScore);
        auto resultBudget = options.resultBufferBudgetBytes;
        if (resultBudget == 0)
        {
            if (stateCapacity > maxSize / bytesPerResult)
            {
                m_instance.Close();
                return Status::ResourcePreparationFailed;
            }
            resultBudget = stateCapacity * bytesPerResult;
        }
        auto resultPool = ResultDataPool::Create(classCount, resultBudget);
        if (!resultPool)
        {
            m_instance.Close();
            return Status::ResourcePreparationFailed;
        }

		auto worker = InferenceWorker::Create(m_instance, *queue);

		if (!worker)
		{
			m_instance.Close();
			return Status::ResourcePreparationFailed;
		}

		{
			std::lock_guard<std::mutex> submitLock(m_submitMutex);

			m_statePool = std::move(statePool);
            m_resultPool = std::move(resultPool);
			m_queue = std::move(queue);
			m_worker = std::move(worker);

			m_acceptStatus = Status::Ok;
		}
		return Status::Ok;
	}

	Status InferenceSessionImpl::Close() noexcept
	{
		std::lock_guard<std::mutex> lock(m_lifecycleMutex);

		CloseResources();

		return Status::Ok;
	}

	RequestToken InferenceSessionImpl::InferenceAsync(const cv::Mat& image, const InferenceOptions& options) noexcept
	{
		RequestToken token;

		std::lock_guard<std::mutex> lock{ m_submitMutex };

		if (m_acceptStatus != Status::Ok)
		{
			token.m_submitStatus = m_acceptStatus;
			return token;
		}

		InferenceRequest request;

		const Status inputStatus = request.SetInput(image, options);

		if (inputStatus != Status::Ok)
		{
			token.m_submitStatus = inputStatus;
			return token;
		}

		try
		{
			const Status admissionStatus = m_queue->CheckAdmission();

			if (admissionStatus != Status::Ok)
			{
				token.m_submitStatus = admissionStatus;
				return token;
			}

			auto state = m_statePool->Acquire();

			if (!state)
			{
				token.m_submitStatus = Status::ResourceExhausted;
				return token;
			}

            auto data = m_resultPool->Acquire();
            if (!data)
            {
                token.m_submitStatus = Status::ResourceExhausted;
                return token;
            }
            request.result = std::move(data);
            request.state = state;

			const Status submitStatus = m_queue->TryPush(std::move(request));

			token.m_submitStatus = submitStatus;

			if (submitStatus == Status::Ok)
			{
				// 큐의 요청과 토큰이 같은 완료 상태를 소유한다.
				token.m_state = std::move(state);
			}
		}
		catch (const std::bad_alloc&)
		{
			token.m_submitStatus = Status::OutOfMemory;
		}
		catch (...)
		{
			token.m_submitStatus = Status::InternalError;
		}

		return token;
	}
}

namespace VisionInference
{
	InferenceSession::InferenceSession()
		: m_impl(std::make_unique<Detail::InferenceSessionImpl>())
	{
	}

	InferenceSession::~InferenceSession() noexcept = default;

	Status InferenceSession::Open(const std::filesystem::path& enginePath, const ModelOptions& options) noexcept
	{
		return m_impl->Open(enginePath, options);
	}

	Status InferenceSession::Close() noexcept
	{
		return m_impl->Close();
	}

	RequestToken InferenceSession::InferenceAsync(const cv::Mat& image, const InferenceOptions& options) noexcept
	{
		return m_impl->InferenceAsync(image, options);
	}

	InferenceResult InferenceSession::Inference(const cv::Mat& image, const InferenceOptions& options) noexcept
	{
		// 비동기와 동일한 접수 한도·순서·실패 경로를 사용한다.
		return InferenceAsync(image, options).GetResult();
	}
}
