#include "InferenceModel.h"
#include "InferenceInstance.h"
#include "InferenceRequest.h"
#include "InferenceWorker.h"
#include "RequestQueue.h"
#include "RequestState.h"

#include <filesystem> // for std::filesystem::path
#include <memory> // for std::unique_ptr, std::make_unique, std::make_shared
#include <mutex> // for std::mutex, std::lock_guard
#include <new> // for std::bad_alloc
#include <utility> // for std::move

namespace VisionInference::Detail
{
	class InferenceModelImpl final
	{
	public:
		~InferenceModelImpl() noexcept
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
		std::unique_ptr<RequestQueue> m_queue;
		std::unique_ptr<InferenceWorker> m_worker;
	};

	void InferenceModelImpl::CloseResources() noexcept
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
			m_acceptStatus = Status::ModelNotOpen;
		}

		m_instance.Close();
	}
	
	Status InferenceModelImpl::Open(const std::filesystem::path& enginePath, const ModelOptions& options) noexcept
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

		const Status openStatus = m_instance.Open(enginePath, options.deviceId);

		if (openStatus != Status::Ok)
		{
			m_instance.Close();
			return openStatus;
		}

		auto worker = InferenceWorker::Create(m_instance, *queue);

		if (!worker)
		{
			m_instance.Close();
			return Status::ResourcePreparationFailed;
		}

		{
			std::lock_guard<std::mutex> submitLock{ m_submitMutex };

			m_queue = std::move(queue);
			m_worker = std::move(worker);

			m_acceptStatus = Status::Ok;
		}

		return Status::Ok;
	}

	Status InferenceModelImpl::Close() noexcept
	{
		std::lock_guard<std::mutex> lock(m_lifecycleMutex);

		CloseResources();

		return Status::Ok;
	}

	RequestToken InferenceModelImpl::InferenceAsync(const cv::Mat& image, const InferenceOptions& options) noexcept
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
			auto state = std::make_shared<RequestState>();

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
	InferenceModel::InferenceModel()
		: m_impl(std::make_unique<Detail::InferenceModelImpl>())
	{
	}

	InferenceModel::~InferenceModel() noexcept = default;

	Status InferenceModel::Open(const std::filesystem::path& enginePath, const ModelOptions& options) noexcept
	{
		return m_impl->Open(enginePath, options);
	}

	Status InferenceModel::Close() noexcept
	{
		return m_impl->Close();
	}

	RequestToken InferenceModel::InferenceAsync(const cv::Mat& image, const InferenceOptions& options) noexcept
	{
		return m_impl->InferenceAsync(image, options);
	}

	InferenceResult InferenceModel::Inference(const cv::Mat& image, const InferenceOptions& options) noexcept
	{
		// 비동기와 동일한 접수 한도·순서·실패 경로를 사용한다.
		return InferenceAsync(image, options).GetResult();
	}
}
