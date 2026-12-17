#include "ClassificationTask.h"

#include <opencv2/core.hpp> // for cv::Mat, cv::Rect, cv::Size, cv::Point, cv::Vec3b, CV_8UC3
#include <opencv2/imgproc.hpp> // for cv::resize, cv::INTER_LINEAR

#include "CudaPreprocess.cuh"

#include <cstddef> // for std::size_t
#include <new> // for std::bad_alloc
#include <cstdint> // for std::int32_t, std::int64_t
#include <limits> // for std::numeric_limits
#include <span> // for std::span
#include <algorithm> // for std::min, std::sort
#include <cmath> // for std::isfinite
#include <variant> // for std::get_if

namespace VisionInference::Detail
{
    namespace
    {
        // NCHW 입력 축과 OpenCV BGR 채널의 고정 순서.
        enum InputAxis { Batch = 0, Channels, Height, Width };
        enum BgrChannel { Blue = 0, Green, Red };
        enum ClassificationAxis { BatchIndex = 0, ClassIndex };
    }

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

        if ((options.preprocessBackend != ProcessingBackend::Cpu &&
            options.preprocessBackend != ProcessingBackend::Cuda) ||
            options.postprocessBackend != ProcessingBackend::Cpu)
        {
            return Status::UnsupportedOption;
        }

        if (options.hostMemoryMode != HostMemoryMode::Pageable &&
            options.hostMemoryMode != HostMemoryMode::Pinned)
        {
            return Status::UnsupportedOption;
        }

        const auto& input = inputs.front();
        const auto& output = outputs.front();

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
            inputShape.d[InputAxis::Batch] != 1 ||
            inputShape.d[InputAxis::Channels] != 3 ||
            inputShape.d[InputAxis::Height] <= 0 ||
            inputShape.d[InputAxis::Height] != inputShape.d[InputAxis::Width] ||
            inputShape.d[InputAxis::Height] > (std::numeric_limits<int>::max)())
        {
            return Status::UnsupportedModel;
        }

        // 현재 후처리는 이미지 하나에 대한 [1, C] 점수를 읽는다.
        if (outputShape.nbDims != 2 ||
            outputShape.d[ClassificationAxis::BatchIndex] != 1 ||
            outputShape.d[ClassificationAxis::ClassIndex] <= 0 ||
            outputShape.d[ClassificationAxis::ClassIndex] >
            (std::numeric_limits<std::int32_t>::max)())
        {
            return Status::UnsupportedModel;
        }

        // 원소 수와 바이트 수의 계산은 TensorBuffer::SetInfo가 담당한다.
        m_targetSize = static_cast<int>(inputShape.d[InputAxis::Height]);
        m_inputElementCount = input.ElementCount();
        m_classCount = output.ElementCount();

        return Status::Ok;
    }

    std::size_t ClassificationTask::ResultCapacity() const noexcept
    {
        return m_classCount;
    }

    bool ClassificationTask::CalculateResizeAndCrop(
        int sourceWidth,
        int sourceHeight,
        cv::Size& resizedSize,
        cv::Point& cropOrigin) const noexcept
    {
        if (sourceWidth <= 0 || sourceHeight <= 0 || m_targetSize <= 0)
        {
            return false;
        }

        // 짧은 변을 목표 크기에 맞추고 종횡비를 유지한다.
        const int shortSide = (std::min)(sourceWidth, sourceHeight);

        // 곱셈부터 64비트로 계산하고, 기존 정수 나눗셈 규칙을 유지한다.
        const std::int64_t width = static_cast<std::int64_t>(sourceWidth) * m_targetSize / shortSide;
        const std::int64_t height = static_cast<std::int64_t>(sourceHeight) * m_targetSize / shortSide;

        if (width > (std::numeric_limits<int>::max)() || height > (std::numeric_limits<int>::max)())
        {
            return false;
        }

        const auto centerOffset = [](int difference) noexcept
            {
                const int half = difference / 2;

                // .5인 경우 가까운 짝수 정수로 반올림한다.
                return half + ((difference % 2 != 0 && half % 2 != 0) ? 1 : 0);
            };

        const int resizedWidth = static_cast<int>(width);
        const int resizedHeight = static_cast<int>(height);

        // 검증이 끝난 뒤 출력값을 함께 설정한다.
        resizedSize = cv::Size(resizedWidth, resizedHeight);

        cropOrigin = cv::Point(
            centerOffset(resizedWidth - m_targetSize),
            centerOffset(resizedHeight - m_targetSize));

        return true;
    }

    Status ClassificationTask::Preprocess(
        const cv::Mat& image,
        std::span<TensorBuffer> inputs,
        std::size_t imageIndex) const noexcept
    {
        if (m_targetSize <= 0 || m_inputElementCount == 0)
        {
            return Status::ModelNotOpen;
        }

        if (image.empty() ||
            image.dims != 2 ||
            image.type() != CV_8UC3 ||
            image.rows <= 0 ||
            image.cols <= 0 ||
            image.step[0] < static_cast<std::size_t>(image.cols) * 3)
        {
            return Status::InvalidArgument;
        }

        if (inputs.size() != 1)
        {
            return Status::InvalidArgument;
        }

        auto& input = inputs.front();
        const auto& shape = input.Shape();

        if (input.DataType() != nvinfer1::DataType::kFLOAT ||
            shape.nbDims != 4 ||
            shape.d[InputAxis::Batch] <= 0 ||
            shape.d[InputAxis::Channels] != 3 ||
            shape.d[InputAxis::Height] != m_targetSize ||
            shape.d[InputAxis::Width] != m_targetSize ||
            input.ElementsPerImage() != m_inputElementCount)
        {
            return Status::InvalidArgument;
        }

        // 한 장의 RGB 평면만 기록하도록 쓰기 범위를 제한한다.
        auto host = input.Host(imageIndex);
        if (host.size() != m_inputElementCount)
        {
            return Status::InvalidArgument;
        }

        try
        {
            cv::Size resizedSize;
            cv::Point cropOrigin;

            if (!CalculateResizeAndCrop(image.cols, image.rows, resizedSize, cropOrigin))
            {
                return Status::InvalidArgument;
            }

            cv::Mat resized;

            cv::resize(image, resized, resizedSize, 0.0, 0.0, cv::INTER_LINEAR);

            const cv::Mat cropped = resized(
                cv::Rect(cropOrigin.x, cropOrigin.y, m_targetSize, m_targetSize));

            const std::size_t planeSize = m_inputElementCount / 3;

            float* const red = host.data();
            float* const green = red + planeSize;
            float* const blue = green + planeSize;

            constexpr float scale = 1.0f / 255.0f;

            for (int y = 0; y < m_targetSize; ++y)
            {
                const cv::Vec3b* row = cropped.ptr<cv::Vec3b>(y);

                for (int x = 0; x < m_targetSize; ++x)
                {
                    const std::size_t index = static_cast<std::size_t>(y) * m_targetSize + x;

                    // BGR uint8 픽셀을 RGB 채널별 float 배열로 변환한다.
                    red[index] = row[x][BgrChannel::Red] * scale;
                    green[index] = row[x][BgrChannel::Green] * scale;
                    blue[index] = row[x][BgrChannel::Blue] * scale;
                }
            }

            return Status::Ok;
        }
        catch (const std::bad_alloc&)
        {
            return Status::OutOfMemory;
        }
        catch (...)
        {
            return Status::PreprocessFailed;
        }
    }

    Status ClassificationTask::PreprocessGpu(
        const unsigned char* source,
        std::size_t sourceStrideBytes,
        int sourceWidth,
        int sourceHeight,
        std::span<TensorBuffer> inputs,
        cudaStream_t stream,
        std::size_t imageIndex) const noexcept
    {
        if (m_targetSize <= 0 || m_inputElementCount == 0)
        {
            return Status::ModelNotOpen;
        }

        if (source == nullptr ||
            stream == nullptr ||
            sourceWidth <= 0 ||
            sourceHeight <= 0 ||
            inputs.size() != 1)
        {
            return Status::InvalidArgument;
        }

        auto& input = inputs.front();
        const auto& shape = input.Shape();

        if (input.DataType() != nvinfer1::DataType::kFLOAT ||
            shape.nbDims != 4 ||
            shape.d[InputAxis::Batch] <= 0 ||
            shape.d[InputAxis::Channels] != 3 ||
            shape.d[InputAxis::Height] != m_targetSize ||
            shape.d[InputAxis::Width] != m_targetSize ||
            input.ElementsPerImage() != m_inputElementCount)
        {
            return Status::InvalidArgument;
        }

        if (imageIndex >= static_cast<std::size_t>(shape.d[InputAxis::Batch]))
        {
            return Status::InvalidArgument;
        }

        // 커널은 전달받은 시작 주소부터 한 장만 처리한다.
        float* const destination = input.DeviceData(imageIndex);
        if (destination == nullptr)
        {
            return Status::ResourcePreparationFailed;
        }

        cv::Size resizedSize;
        cv::Point cropOrigin;

        // CPU 경로와 같은 resize 크기와 중앙 crop 위치를 사용
        if (!CalculateResizeAndCrop(
            sourceWidth,
            sourceHeight,
            resizedSize,
            cropOrigin))
        {
            return Status::InvalidArgument;
        }

        if (!CheckCuda(
            LaunchClassificationPreprocess(
                source,
                sourceStrideBytes,
                sourceWidth,
                sourceHeight,
                resizedSize.width,
                resizedSize.height,
                cropOrigin.x,
                cropOrigin.y,
                m_targetSize,
                destination,
                stream),
            "LaunchClassificationPreprocess"))
        {
            return Status::ExecutionFailed;
        }

        // 실행 요청 성공이며, GPU 작업 완료를 의미하지 않는다.
        return Status::Ok;
    }

    Status ClassificationTask::ValidateOptions(const InferenceOptions& options) const noexcept
    {
        if (m_targetSize <= 0 || m_classCount == 0)
        {
            return Status::ModelNotOpen;
        }

        const auto* classification = std::get_if<ClassificationOptions>(&options);

        if (classification == nullptr)
        {
            return Status::InvalidArgument;
        }

        const float threshold = classification->threshold;

        if (!std::isfinite(threshold) ||
            threshold < 0.0f ||
            threshold > 1.0f)
        {
            return Status::InvalidArgument;
        }

        return Status::Ok;
    }

    Status ClassificationTask::Postprocess(
        std::span<const TensorBuffer> outputs,
        cv::Size sourceSize,
        const InferenceOptions& options,
        TaskResult& taskResult,
        std::size_t imageIndex) const noexcept
    {
        taskResult.Clear();

        if (sourceSize.width <= 0 || sourceSize.height <= 0)
        {
            return Status::InvalidArgument;
        }

        auto& result = taskResult.classification;

        const Status optionStatus = ValidateOptions(options);

        if (optionStatus != Status::Ok)
        {
            return optionStatus;
        }

        if (outputs.size() != 1)
        {
            return Status::InvalidArgument;
        }

        const auto& output = outputs.front();
        const auto& shape = output.Shape();

        if (output.DataType() != nvinfer1::DataType::kFLOAT ||
            shape.nbDims != 2 ||
            shape.d[ClassificationAxis::BatchIndex] <= 0 ||
            shape.d[ClassificationAxis::ClassIndex] != static_cast<std::int64_t>(m_classCount) ||
            output.ElementsPerImage() != m_classCount)
        {
            return Status::InvalidArgument;
        }

        // 이미지별 점수 범위를 사용하면 인덱스가 그대로 클래스 ID가 된다.
        const auto scores = output.Host(imageIndex);
        if (scores.size() != m_classCount)
        {
            return Status::InvalidArgument;
        }

        for (const float score : scores)
        {
            if (!std::isfinite(score) || score < 0.0f || score > 1.0f)
            {
                return Status::PostprocessFailed;
            }
        }

        if (result.capacity() < m_classCount)
        {
            return Status::ResourcePreparationFailed;
        }

        const auto* classification = std::get_if<ClassificationOptions>(&options);
        const float threshold = classification->threshold;

        try
        {
            for (std::size_t index = 0; index < scores.size(); ++index)
            {
                if (scores[index] >= threshold)
                {
                    result.push_back(ClassificationScore{ static_cast<std::int32_t>(index), scores[index] });
                }
            }

            std::sort(
                result.begin(),
                result.end(),
                [](const ClassificationScore& left,
                    const ClassificationScore& right) noexcept
                {
                    if (left.score != right.score)
                    {
                        return left.score > right.score;
                    }

                    // 동점이면 classId가 작은 후보를 먼저 둔다.
                    return left.classId < right.classId;
                });

            return Status::Ok;
        }
        catch (const std::bad_alloc&)
        {
            result.clear();
            return Status::OutOfMemory;
        }
        catch (...)
        {
            result.clear();
            return Status::PostprocessFailed;
        }
    }
}
