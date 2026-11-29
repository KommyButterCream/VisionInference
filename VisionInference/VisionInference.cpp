#include "VisionInference.h"  // for public C API declarations, VI_Status

#include "InferenceInstance.h" // for InferenceInstance
#include "InferenceTypes.h"
#include "InferenceResult.h" // 결과 저장소의 실제 정의

#include <algorithm> // for std::copy_n
#include <utility> // for std::move
#include <new>        // for std::nothrow, std::bad_alloc
#include <filesystem> // for std::filesystem::path
#include <atomic> // for std::atomic, std::memory_order_relaxed, std::memory_order_acq_rel
#include <mutex> // for std::mutex, std::lock_guard

namespace
{
	VI_Status ToPublicStatus(InferenceStatus status) noexcept
	{
		switch (status)
		{
		case InferenceStatus::Ok:
			return VI_STATUS_OK;

		case InferenceStatus::InvalidArgument:
			return VI_STATUS_INVALID_ARGUMENT;

		case InferenceStatus::ModelNotOpen:
			return VI_STATUS_MODEL_NOT_OPEN;

		case InferenceStatus::PreprocessFailed:
			return VI_STATUS_PREPROCESS_FAILED;

		case InferenceStatus::ExecutionFailed:
			return VI_STATUS_INFERENCE_FAILED;

		case InferenceStatus::PostprocessFailed:
			return VI_STATUS_POSTPROCESS_FAILED;

		case InferenceStatus::FileReadFailed:
			return VI_STATUS_FILE_READ_FAILED;

		case InferenceStatus::UnsupportedModel:
			return VI_STATUS_UNSUPPORTED_MODEL;

		case InferenceStatus::ResourcePreparationFailed:
			return VI_STATUS_RESOURCE_PREPARATION_FAILED;

		case InferenceStatus::ModelOpenFailed:
			return VI_STATUS_MODEL_OPEN_FAILED;

		case InferenceStatus::OutOfMemory:
			return VI_STATUS_OUT_OF_MEMORY;

		case InferenceStatus::InternalError:
			return VI_STATUS_INTERNAL_ERROR;
		}

		return VI_STATUS_INTERNAL_ERROR;
	}
}

// 실제 정의는 DLL 내부에서만 공개
struct VI_Context final
{
	std::mutex mutex;
    InferenceInstance instance;

	VI_Context() noexcept = default;
	~VI_Context() noexcept = default;

	VI_Context(const VI_Context&) = delete;
	VI_Context& operator=(const VI_Context&) = delete;
};

// 실제 결과 데이터는 DLL 내부에만 공개한다.
// 모델이나 실행 슬롯을 소유하지 않으므로 모델 Close 이후에도 유지된다.
struct VI_ResultContext final
{
	explicit VI_ResultContext(ResultBuilder&& source) noexcept
		: data(std::move(source))
	{
	}

	std::atomic<uint32_t> references{ 1 };

	// caller에게 공개한 뒤에는 내용을 변경하지 않는다.
	const ResultBuilder data;
};

VI_Status VI_CALL VI_Create(VI_Handle* out_handle) noexcept
{
	if (out_handle == nullptr)
	{
		return VI_STATUS_INVALID_ARGUMENT;
	}

	*out_handle = nullptr;

	VI_Context* context = new (std::nothrow) VI_Context{};

	if (context == nullptr)
	{
		return VI_STATUS_OUT_OF_MEMORY;
	}
	
	*out_handle = context;

	return VI_STATUS_OK;
}

void VI_CALL VI_Destroy(VI_Handle handle) noexcept
{
	delete handle;
}

VI_Status VI_CALL VI_OpenModel(VI_Handle handle, const wchar_t* enginePath, int32_t deviceId) noexcept
{
	if (handle == nullptr || enginePath == nullptr || enginePath[0] == L'\0' || deviceId < 0)
	{
		return VI_STATUS_INVALID_ARGUMENT;
	}

	try
	{
		const std::filesystem::path path(enginePath);

		const std::lock_guard<std::mutex> lock(handle->mutex);

		const InferenceStatus status = handle->instance.Open(path, deviceId);

		return ToPublicStatus(status);
	}
	catch (const std::bad_alloc&)
	{
		return VI_STATUS_OUT_OF_MEMORY;
	}
	catch (...)
	{
		return VI_STATUS_INTERNAL_ERROR;
	}
}

VI_Status VI_CALL VI_CloseModel(VI_Handle handle) noexcept
{
	if (handle == nullptr)
	{
		return VI_STATUS_OK;
	}

	try
	{
		const std::lock_guard<std::mutex> lock(handle->mutex);

		// 같은 모델에서 진행 중인 추론이 끝난 뒤 자원을 정리한다.
		handle->instance.Close();

		return VI_STATUS_OK;
	}
	catch (...)
	{
		return VI_STATUS_INTERNAL_ERROR;
	}
}

VI_Status VI_CALL VI_InferClassification(VI_Handle handle, const VI_ImageView* image, float threshold, VI_ResultHandle* outResult) noexcept
{
	if (outResult == nullptr)
	{
		return VI_STATUS_INVALID_ARGUMENT;
	}

	// 실패 시 출력은 nullptr이다. 기존 핸들을 재사용하려면 caller가 먼저 해제해야 한다.
	*outResult = nullptr;

	if (handle == nullptr || image == nullptr)
	{
		return VI_STATUS_INVALID_ARGUMENT;
	}

	try
	{
		ResultBuilder builder;
		InferenceStatus status = InferenceStatus::InternalError;

		{
			const std::lock_guard<std::mutex> lock(handle->mutex);

			status = handle->instance.Infer(*image, threshold, builder);
		}

		if (status != InferenceStatus::Ok)
		{
			return ToPublicStatus(status);
		}

		// 결과 생성이 성공한 경우에만 공개 핸들을 만든다.
		// 할당 실패 시 builder의 결과는 자동으로 정리된다.
		*outResult = new VI_ResultContext(std::move(builder));

		return VI_STATUS_OK;
	}
	catch (const std::bad_alloc&)
	{
		return VI_STATUS_OUT_OF_MEMORY;
	}
	catch (...)
	{
		return VI_STATUS_INTERNAL_ERROR;
	}
}

VI_Status VI_CALL VI_ResultGetClassificationView(VI_ResultHandle result, uint32_t sampleIndex, VI_ClassificationView* outView) noexcept
{
	if (outView == nullptr)
	{
		return VI_STATUS_INVALID_ARGUMENT;
	}

	// caller가 같은 구조체 규약을 사용하는지 확인한다.
	if (outView->structSize != sizeof(VI_ClassificationView) ||
		outView->abiVersion != VI_RESULT_ABI_VERSION)
	{
		return VI_STATUS_INVALID_ARGUMENT;
	}

	outView->items = nullptr;
	outView->count = 0;

	if (result == nullptr)
	{
		return VI_STATUS_INVALID_ARGUMENT;
	}

	const auto images = result->data.Classification();

	if (sampleIndex >= images.size())
	{
		return VI_STATUS_INVALID_ARGUMENT;
	}

	const auto& scores = images[sampleIndex].scores;

	// 배열을 복사하지 않고 저장소의 주소를 빌려준다.
	// 현재 classCount는 Configure에서 int32_t 범위로 제한된다.
	outView->items = scores.empty() ? nullptr : scores.data();
	outView->count = static_cast<uint32_t>(scores.size());

	return VI_STATUS_OK;
}

VI_Status VI_CALL VI_ResultCopyClassification(VI_ResultHandle result, uint32_t sampleIndex, VI_ClassScore* destination, uint32_t capacity, uint32_t* requiredCount) noexcept
{
	if (requiredCount == nullptr)
	{
		return VI_STATUS_INVALID_ARGUMENT;
	}

	*requiredCount = 0;

	VI_ClassificationView view{};
	view.structSize = static_cast<uint32_t>(sizeof(VI_ClassificationView));
	view.abiVersion = VI_RESULT_ABI_VERSION;

	const VI_Status status = VI_ResultGetClassificationView(result, sampleIndex, &view);

	if (status != VI_STATUS_OK)
	{
		return status;
	}

	*requiredCount = view.count;

	// 메모리를 준비하기 전에 필요한 개수만 물어보는 호출이다.
	if (destination == nullptr && capacity == 0)
	{
		return VI_STATUS_OK;
	}

	if (destination == nullptr)
	{
		return VI_STATUS_INVALID_ARGUMENT;
	}

	// 공간이 부족하면 일부만 복사하지 않는다.
	if (capacity < view.count)
	{
		return VI_STATUS_BUFFER_TOO_SMALL;
	}

	if (view.count != 0)
	{
		std::copy_n(view.items, view.count, destination);
	}

	return VI_STATUS_OK;
}

void VI_CALL VI_ResultRetain(VI_ResultHandle result) noexcept
{
	if (result == nullptr)
	{
		return;
	}

	result->references.fetch_add(1, std::memory_order_relaxed);
}

void VI_CALL VI_ResultRelease(VI_ResultHandle result) noexcept
{

	if (result == nullptr)
	{
		return;
	}

	if (result->references.fetch_sub(1, std::memory_order_acq_rel) == 1)
	{
		delete result;
	}
}