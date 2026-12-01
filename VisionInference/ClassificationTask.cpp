#include "ClassificationTask.h"

#include <cstdint> // for std::int32_t
#include <limits> // for std::numeric_limits
#include <span> // for std::span

namespace VisionInference::Detail
{
    Status ClassificationTask::Configure(
        std::span<const TensorBuffer> inputs,
        std::span<const TensorBuffer> outputs,
        const ModelOptions& options) noexcept
    {
        m_targetSize = 0;
        m_inputElementCount = 0;
        m_classCount = 0;

        if (options.taskKind != TaskKind::Classification ||
            inputs.size() != 1 ||
            outputs.size() != 1)
        {
            return Status::UnsupportedModel;
        }

        // 구현되지 않은 처리 방식을 조용히 CPU로 대체하지 않는다.
        if (options.preprocessBackend != ProcessingBackend::Cpu ||
            options.postprocessBackend != ProcessingBackend::Cpu ||
            options.hostMemoryMode != HostMemoryMode::Pageable)
        {
            return Status::UnsupportedOption;
        }

        const auto& input = inputs[0];
        const auto& output = outputs[0];

        if (input.Name().empty() ||
            output.Name().empty() ||
            input.Name() == output.Name() ||
            input.DataType() != nvinfer1::DataType::kFLOAT ||
            output.DataType() != nvinfer1::DataType::kFLOAT ||
            input.ElementCount() == 0 ||
            output.ElementCount() == 0)
        {
            return Status::UnsupportedModel;
        }

        const auto& inputShape = input.Shape();
        const auto& outputShape = output.Shape();

        // 현재 전처리는 단일 이미지의 [1, 3, S, S] 입력을 지원한다.
        if (inputShape.nbDims != 4 ||
            inputShape.d[0] != 1 ||
            inputShape.d[1] != 3 ||
            inputShape.d[2] <= 0 ||
            inputShape.d[2] != inputShape.d[3] ||
            inputShape.d[2] > (std::numeric_limits<int>::max)())
        {
            return Status::UnsupportedModel;
        }

        // 현재 후처리는 이미지 하나에 대한 [1, C] 점수를 읽는다.
        if (outputShape.nbDims != 2 ||
            outputShape.d[0] != 1 ||
            outputShape.d[1] <= 0 ||
            outputShape.d[1] >
            (std::numeric_limits<std::int32_t>::max)())
        {
            return Status::UnsupportedModel;
        }

        // 원소 수와 바이트 수의 계산은 TensorBuffer::SetInfo가 담당한다.
        m_targetSize = static_cast<int>(inputShape.d[2]);
        m_inputElementCount = input.ElementCount();
        m_classCount = output.ElementCount();

        return Status::Ok;
    }
}