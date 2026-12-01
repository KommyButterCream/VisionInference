#pragma once

#include "InferenceTypes.h"
#include "InferenceOptions.h"
#include "Buffers.h"

#include <span> // for std::span

namespace VisionInference::Detail
{
	class InferenceInterface
	{
	public:
		virtual ~InferenceInterface() noexcept = default;

		// 작업 메모리 할당 전에 모델 형식과 처리 옵션 검증
		[[nodiscard]] virtual Status Configure(
			std::span<const TensorBuffer> inputs,
			std::span<const TensorBuffer> outputs,
			const ModelOptions& options) noexcept = 0;
	};
}