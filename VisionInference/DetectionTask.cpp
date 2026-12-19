#include "DetectionTask.h"

#include <NvInferRuntime.h> // for nvinfer1::DataType
#include <opencv2/core.hpp> // for cv::Mat, cv::Size, cv::Vec3b, CV_8UC3
#include <opencv2/imgproc.hpp> // for cv::resize, cv::INTER_LINEAR

#include "CudaPreprocess.cuh"
#include "CudaPostprocess.cuh"

#include <algorithm> // for std::min, std::clamp, std::fill, std::sort
#include <cmath> // for std::isfinite, std::floor
#include <cstddef> // for std::size_t
#include <cstdint> // for std::int32_t, std::int64_t
#include <limits> // for std::numeric_limits
#include <span> // for std::span
#include <variant> // for std::get_if
#include <new> // for std::bad_alloc

namespace VisionInference::Detail
{
    namespace
    {
        // NCHW 입력 축과 OpenCV BGR 채널의 고정 순서.
        namespace InputAxis
        {
            enum Index { Batch = 0, Channels, Height, Width };
        }
        namespace BgrChannel
        {
            enum Index { Blue = 0, Green, Red };
        }
        namespace DetectionAxis
        {
            enum Index { BatchIndex = 0, CandidateIndex, FieldIndex };
        }

        // NMS-free 검출 출력의 한 행을 구성하는 열 순서.
        // CPU와 CUDA가 같은 출력 열 정의를 사용한다.
        using DetectionColumn = DetectionOutput::Column;
    }
    Status DetectionTask::Configure(
        std::span<const TensorBuffer> inputs,
        std::span<const TensorBuffer> outputs,
        const ModelOptions& options) noexcept
    {
        m_postprocessBackend = ProcessingBackend::Cpu;
        m_targetWidth = 0;
        m_targetHeight = 0;
        m_inputElementCount = 0;
        m_outputElementCount = 0;
        m_candidateCount = 0;

        if (options.taskKind != TaskKind::Detection ||
            inputs.size() != 1 ||
            outputs.size() != 1)
        {
            return Status::UnsupportedModel;
        }

        if ((options.preprocessBackend != ProcessingBackend::Cpu &&
             options.preprocessBackend != ProcessingBackend::Cuda) ||
            (options.postprocessBackend != ProcessingBackend::Cpu &&
             options.postprocessBackend != ProcessingBackend::Cuda))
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

        // Open 시 Batch 1로 이미지 한 장의 크기를 확정한다.
        if (inputShape.nbDims != 4 ||
            inputShape.d[InputAxis::Batch] != 1 ||
            inputShape.d[InputAxis::Channels] != 3 ||
            inputShape.d[InputAxis::Height] <= 0 ||
            inputShape.d[InputAxis::Width] <= 0 ||
            inputShape.d[InputAxis::Height] > (std::numeric_limits<int>::max)() ||
            inputShape.d[InputAxis::Width] > (std::numeric_limits<int>::max)())
        {
            return Status::UnsupportedModel;
        }

        // 각 후보는 [left, top, right, bottom, score, classId].
        if (outputShape.nbDims != 3 ||
            outputShape.d[DetectionAxis::BatchIndex] != 1 ||
            outputShape.d[DetectionAxis::CandidateIndex] <= 0 ||
            outputShape.d[DetectionAxis::CandidateIndex] >
            (std::numeric_limits<std::int32_t>::max)() ||
            outputShape.d[DetectionAxis::FieldIndex] != DetectionColumn::Count)
        {
            return Status::UnsupportedModel;
        }

        m_targetHeight = static_cast<int>(inputShape.d[InputAxis::Height]);
        m_targetWidth = static_cast<int>(inputShape.d[InputAxis::Width]);
        m_inputElementCount = input.ElementCount();
        m_outputElementCount = output.ElementCount();
        m_candidateCount = static_cast<std::size_t>(outputShape.d[DetectionAxis::CandidateIndex]);
        m_postprocessBackend = options.postprocessBackend;

        return Status::Ok;
    }

    std::size_t DetectionTask::ResultCapacity() const noexcept
    {
        return m_candidateCount;
    }

    Status DetectionTask::ValidateOptions(const InferenceOptions& options) const noexcept
    {
        if (m_candidateCount == 0)
        {
            return Status::ModelNotOpen;
        }

        const auto* detection = std::get_if<DetectionOptions>(&options);

        if (detection == nullptr)
        {
            return Status::InvalidArgument;
        }

        if (!std::isfinite(detection->threshold) ||
            detection->threshold < 0.0f ||
            detection->threshold > 1.0f)
        {
            return Status::InvalidArgument;
        }

        if (!std::isfinite(detection->minWidth) ||
            !std::isfinite(detection->minHeight) ||
            detection->minWidth < 0.0f ||
            detection->minHeight < 0.0f)
        {
            return Status::InvalidArgument;
        }

        // 0은 모델이 허용하는 최대 개수까지 반환한다는 의미다.
        if (detection->maxDetections > m_candidateCount)
        {
            return Status::InvalidArgument;
        }

        return Status::Ok;
    }

    Status DetectionTask::Preprocess(
        const cv::Mat& image,
        std::span<TensorBuffer> inputs,
        std::size_t imageIndex) const noexcept
    {
        if (m_targetWidth <= 0 ||
            m_targetHeight <= 0 ||
            m_inputElementCount == 0)
        {
            return Status::ModelNotOpen;
        }

        if (image.empty() ||
            image.dims != 2 ||
            image.type() != CV_8UC3 ||
            image.rows <= 0 ||
            image.cols <= 0 ||
            image.step[1] != 3)
        {
            return Status::InvalidArgument;
        }

        const auto sourceWidth = static_cast<std::size_t>(image.cols);
        const auto sourceHeight = static_cast<std::size_t>(image.rows);

        constexpr std::size_t maxSize = (std::numeric_limits<std::size_t>::max)();

        // ROI와 행 패딩을 허용하되 잘못된 stride는 거부한다.
        if (sourceWidth > maxSize / 3 ||
            image.step[0] < sourceWidth * 3 ||
            image.step[0] > maxSize / sourceHeight)
        {
            return Status::InvalidArgument;
        }

        if (inputs.size() != 1)
        {
            return Status::InvalidArgument;
        }

        auto& input = inputs.front();
        const auto& shape = input.Shape();
        auto host = input.Host(imageIndex);

        if (input.DataType() != nvinfer1::DataType::kFLOAT ||
            shape.nbDims != 4 ||
            shape.d[InputAxis::Batch] <= 0 ||
            shape.d[InputAxis::Channels] != 3 ||
            shape.d[InputAxis::Height] != m_targetHeight ||
            shape.d[InputAxis::Width] != m_targetWidth ||
            input.ElementsPerImage() != m_inputElementCount ||
            host.size() != m_inputElementCount)
        {
            return Status::InvalidArgument;
        }

        LetterboxInfo info;

        if (!CalculateLetterbox(image.cols, image.rows, info))
        {
            return Status::InvalidArgument;
        }

        try
        {
            cv::Mat resized;

            cv::resize(image, resized, cv::Size(info.resizedWidth, info.resizedHeight), 0.0, 0.0, cv::INTER_LINEAR);

            // 기본 패딩 값(Ultralytics의 기본 letterbox) : 114
            constexpr float normalizeScale = 1.0f / 255.0f;
            constexpr float paddingValue = 114.0f * normalizeScale;

            // 실제 이미지가 기록되지 않는 영역은 패딩으로 남는다.
            std::fill(host.begin(), host.end(), paddingValue);

            const std::size_t planeSize = m_inputElementCount / 3;

            float* const red = host.data();
            float* const green = red + planeSize;
            float* const blue = green + planeSize;

            for (int y = 0; y < info.resizedHeight; ++y)
            {
                const cv::Vec3b* row = resized.ptr<cv::Vec3b>(y);

                const std::size_t destinationRow =
                    static_cast<std::size_t>(y + info.padTop) *
                    static_cast<std::size_t>(m_targetWidth);

                for (int x = 0; x < info.resizedWidth; ++x)
                {
                    const std::size_t index = destinationRow + static_cast<std::size_t>(x + info.padLeft);

                    // BGR 픽셀을 RGB 각 평면에 직접 기록한다.
                    red[index] = row[x][BgrChannel::Red] * normalizeScale;
                    green[index] = row[x][BgrChannel::Green] * normalizeScale;
                    blue[index] = row[x][BgrChannel::Blue] * normalizeScale;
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

    Status DetectionTask::PreprocessGpu(
        const unsigned char* source,
        std::size_t sourceStrideBytes,
        int sourceWidth,
        int sourceHeight,
        std::span<TensorBuffer> inputs,
        cudaStream_t stream,
        std::size_t imageIndex) const noexcept
    {
        if (m_targetWidth <= 0 || m_targetHeight <= 0 || m_inputElementCount == 0)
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

        const auto width = static_cast<std::size_t>(sourceWidth);
        const auto height = static_cast<std::size_t>(sourceHeight);

        constexpr std::size_t maxSize = (std::numeric_limits<std::size_t>::max)();

        // device 원본 이미지의 행 주소 계산이 유효한지 확인한다.
        // 오버플로우 방지를 위해 나눗셈으로 이항
        if (width > maxSize / 3 ||
            sourceStrideBytes < width * 3 ||
            sourceStrideBytes > maxSize / height)
        {
            return Status::InvalidArgument;
        }

        auto& input = inputs.front();
        const auto& shape = input.Shape();

        if (input.DataType() != nvinfer1::DataType::kFLOAT ||
            shape.nbDims != 4 ||
            shape.d[InputAxis::Batch] <= 0 ||
            shape.d[InputAxis::Channels] != 3 ||
            shape.d[InputAxis::Height] != m_targetHeight ||
            shape.d[InputAxis::Width] != m_targetWidth ||
            input.ElementsPerImage() != m_inputElementCount)
        {
            return Status::InvalidArgument;
        }

        if (imageIndex >= static_cast<std::size_t>(shape.d[InputAxis::Batch]))
        {
            return Status::InvalidArgument;
        }

        float* const destination = input.DeviceData(imageIndex);
        if (destination == nullptr)
        {
            return Status::ResourcePreparationFailed;
        }

        LetterboxInfo info;

        // CPU와 GPU가 같은 resize 크기와 padding 위치를 사용한다.
        if (!CalculateLetterbox(sourceWidth, sourceHeight, info))
        {
            return Status::InvalidArgument;
        }

        if (!CheckCuda(
            LaunchDetectionPreprocess(
                source,
                sourceStrideBytes,
                sourceWidth,
                sourceHeight,
                info.resizedWidth,
                info.resizedHeight,
                info.padLeft,
                info.padTop,
                m_targetWidth,
                m_targetHeight,
                destination,
                stream),
            "LaunchDetectionPreprocess"))
        {
            return Status::ExecutionFailed;
        }

        return Status::Ok;
    }

    Status DetectionTask::Postprocess(
        std::span<const TensorBuffer> outputs,
        cv::Size sourceSize,
        const InferenceOptions& options,
        TaskResult& taskResult,
        std::size_t imageIndex) const noexcept
    {
        taskResult.Clear();

        const Status optionStatus = ValidateOptions(options);

        if (optionStatus != Status::Ok)
        {
            return optionStatus;
        }

        if (sourceSize.width <= 0 ||
            sourceSize.height <= 0 ||
            outputs.size() != 1)
        {
            return Status::InvalidArgument;
        }

        const auto& output = outputs.front();
        const auto& shape = output.Shape();
        const auto values = output.Host(imageIndex);

        if (output.DataType() != nvinfer1::DataType::kFLOAT ||
            shape.nbDims != 3 ||
            shape.d[DetectionAxis::BatchIndex] <= 0 ||
            shape.d[DetectionAxis::CandidateIndex] != static_cast<std::int64_t>(m_candidateCount) ||
            shape.d[DetectionAxis::FieldIndex] != DetectionColumn::Count ||
            output.ElementsPerImage() != m_outputElementCount ||
            values.size() != m_outputElementCount)
        {
            return Status::InvalidArgument;
        }

        auto& result = taskResult.detection;

        if (result.capacity() < m_candidateCount)
        {
            return Status::ResourcePreparationFailed;
        }

        const bool useGpuPostprocess =
            m_postprocessBackend == ProcessingBackend::Cuda;

        LetterboxInfo info;

        // GPU 경로의 좌표는 이미 원본 이미지 기준으로 복원되어 있다.
        if (!useGpuPostprocess &&
            !CalculateLetterbox(sourceSize.width, sourceSize.height, info))
        {
            return Status::InvalidArgument;
        }

        const auto* detection = std::get_if<DetectionOptions>(&options);

        // 결과를 쓰기 전에 모든 후보의 숫자 형식을 검증한다.
        for (std::size_t index = 0; index < m_candidateCount; ++index)
        {
            const float* row = values.data() + index * DetectionColumn::Count;

            if (useGpuPostprocess)
            {
                const float score = row[DetectionColumn::Score];
                if (score == DetectionOutput::RejectedScore)
                {
                    continue;
                }

                // 잘못된 후보가 있으면 결과를 추가하기 전에 전체 요청을 실패시킨다.
                if (!std::isfinite(score) || score < 0.0f || score > 1.0f)
                {
                    return Status::PostprocessFailed;
                }

                // 나머지 필드의 숫자 검증은 GPU 커널에서 완료했다.
                continue;
            }

            for (std::size_t field = 0; field < DetectionColumn::Count; ++field)
            {
                if (!std::isfinite(row[field]))
                {
                    return Status::PostprocessFailed;
                }
            }

            const double classId = static_cast<double>(row[DetectionColumn::ClassId]);
            constexpr std::int32_t maxClassId = (std::numeric_limits<std::int32_t>::max)();

            if (row[DetectionColumn::Score] < 0.0f || row[DetectionColumn::Score] > 1.0f ||
                classId < 0.0 || classId > static_cast<double>(maxClassId) ||
                std::floor(classId) != classId)
            {
                return Status::PostprocessFailed;
            }
        }

        try
        {
            for (std::size_t index = 0; index < m_candidateCount; ++index)
            {
                const float* row = values.data() + index * DetectionColumn::Count;
                const float score = row[DetectionColumn::Score];

                if (useGpuPostprocess)
                {
                    if (score == DetectionOutput::RejectedScore)
                    {
                        continue;
                    }

                    // GPU가 처리한 좌표를 복사하고 CPU 좌표 복원은 건너뛴다.
                    DetectionBox box;

                    box.classId = static_cast<std::int32_t>(row[DetectionColumn::ClassId]);
                    box.score = score;
                    box.left = row[DetectionColumn::Left];
                    box.top = row[DetectionColumn::Top];
                    box.right = row[DetectionColumn::Right];
                    box.bottom = row[DetectionColumn::Bottom];

                    result.push_back(box);

                    continue;
                }
                else
                {
                    if (score < detection->threshold)
                    {
                        continue;
                    }

                    // 패딩을 제거하고 원본 이미지 좌표로 복원
                    const double left = std::clamp(
                        (static_cast<double>(row[DetectionColumn::Left]) - info.padLeft) / info.scaleX,
                        0.0,
                        static_cast<double>(sourceSize.width));

                    const double top = std::clamp(
                        (static_cast<double>(row[DetectionColumn::Top]) - info.padTop) / info.scaleY,
                        0.0,
                        static_cast<double>(sourceSize.height));

                    const double right = std::clamp(
                        (static_cast<double>(row[DetectionColumn::Right]) - info.padLeft) / info.scaleX,
                        0.0,
                        static_cast<double>(sourceSize.width));

                    const double bottom = std::clamp(
                        (static_cast<double>(row[DetectionColumn::Bottom]) - info.padTop) / info.scaleY,
                        0.0,
                        static_cast<double>(sourceSize.height));

                    DetectionBox box;
                    box.classId = static_cast<std::int32_t>(row[DetectionColumn::ClassId]);
                    box.score = score;
                    box.left = static_cast<float>(left);
                    box.top = static_cast<float>(top);
                    box.right = static_cast<float>(right);
                    box.bottom = static_cast<float>(bottom);

                    const float width = box.right - box.left;
                    const float height = box.bottom - box.top;

                    if (width <= 0.0f || height <= 0.0f ||
                        width < detection->minWidth || height < detection->minHeight)
                    {
                        continue;
                    }

                    result.push_back(box);
                }
            }

            std::sort(
                result.begin(),
                result.end(),
                [](const DetectionBox& left,
                    const DetectionBox& right) noexcept
                {
                    if (left.score != right.score)
                    {
                        return left.score > right.score;
                    }

                    // 동점일 때도 반환 순서를 일정하게 유지한다.
                    if (left.classId != right.classId)
                    {
                        return left.classId < right.classId;
                    }

                    if (left.left != right.left)
                    {
                        return left.left < right.left;
                    }

                    if (left.top != right.top)
                    {
                        return left.top < right.top;
                    }

                    if (left.right != right.right)
                    {
                        return left.right < right.right;
                    }

                    return left.bottom < right.bottom;
                });

            // 정렬 후 잘라야 점수가 높은 후보가 남는다.
            if (detection->maxDetections != 0 && result.size() > detection->maxDetections)
            {
                result.resize(detection->maxDetections);
            }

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

    Status DetectionTask::PostprocessGpu(
        std::span<TensorBuffer> outputs,
        cv::Size sourceSize,
        const InferenceOptions& options,
        cudaStream_t stream,
        std::size_t imageIndex,
        OutputSlot&) const noexcept
    {
        // 모델 설정 여부와 요청별 검출 옵션을 함께 검증한다.
        const Status optionStatus = ValidateOptions(options);

        if (optionStatus != Status::Ok)
        {
            return optionStatus;
        }

        if (outputs.size() != 1 ||
            sourceSize.width <= 0 ||
            sourceSize.height <= 0 ||
            stream == nullptr)
        {
            return Status::InvalidArgument;
        }

        auto& output = outputs.front();
        const auto& shape = output.Shape();

        // Configure에서 확인한 모델 출력과 같은 텐서인지 검사한다.
        if (output.DataType() != nvinfer1::DataType::kFLOAT ||
            shape.nbDims != 3 ||
            shape.d[DetectionAxis::BatchIndex] <= 0 ||
            shape.d[DetectionAxis::CandidateIndex] !=
            static_cast<std::int64_t>(m_candidateCount) ||
            shape.d[DetectionAxis::FieldIndex] != DetectionColumn::Count ||
            output.ElementsPerImage() != m_outputElementCount)
        {
            return Status::InvalidArgument;
        }

        if (imageIndex >= static_cast<std::size_t>(shape.d[DetectionAxis::BatchIndex]))
        {
            return Status::InvalidArgument;
        }

        float* const predictions = output.DeviceData(imageIndex);
        if (predictions == nullptr)
        {
            return Status::ResourcePreparationFailed;
        }

        LetterboxInfo info;

        // 전처리와 동일한 resize 크기와 패딩으로 원본 좌표를 복원한다.
        if (!CalculateLetterbox(
            sourceSize.width,
            sourceSize.height,
            info))
        {
            return Status::InvalidArgument;
        }

        // ValidateOptions가 DetectionOptions 타입임을 확인했다.
        const auto* detection = std::get_if<DetectionOptions>(&options);

        if (!CheckCuda(
            LaunchDetectionPostprocess(
                predictions,
                m_candidateCount,
                sourceSize.width,
                sourceSize.height,
                info.padLeft,
                info.padTop,
                info.scaleX,
                info.scaleY,
                detection->threshold,
                detection->minWidth,
                detection->minHeight,
                stream),
            "LaunchDetectionPostprocess"))
        {
            return Status::ExecutionFailed;
        }

        // 커널 등록 성공이며, 결과 복사와 완료 대기는 호출자가 담당한다.
        return Status::Ok;
    }

    bool DetectionTask::CalculateLetterbox(
        int sourceWidth,
        int sourceHeight,
        LetterboxInfo& info) const noexcept
    {
        if (sourceWidth <= 0 ||
            sourceHeight <= 0 ||
            m_targetWidth <= 0 ||
            m_targetHeight <= 0)
        {
            return false;
        }

        LetterboxInfo calculated;

        const double scale = (std::min)(
            static_cast<double>(m_targetWidth) / sourceWidth,
            static_cast<double>(m_targetHeight) / sourceHeight);

        // 정확히 절반이면 짝수 쪽으로 반올림
        const auto roundToEven = [](double value) noexcept
            {
                // 실수 내림 계산
                // 2.5 -> 2.0, 2.3 -> 2.0, 2.7->2.0
                const double lower = std::floor(value);

                // 소수점 부분
                const double fraction = value - lower;

                if (fraction < 0.5)
                {
                    return lower;
                }

                if (fraction > 0.5)
                {
                    return lower + 1.0;
                }

                // lower 가 짝수이면 아래쪽 짝수, 홀수이면 위쪽 짝수 반환
                // 2.5 -> lower = 2.0 -> 2.0 반환
                // 3.5 -> lower = 3.0 -> 4.0 반환
                const bool lowerIsEven = lower == 2.0 * std::floor(lower / 2.0);

                return lowerIsEven ? lower : lower + 1.0;
            };

        const double resizedWidth = roundToEven(static_cast<double>(sourceWidth) * scale);
        const double resizedHeight = roundToEven(static_cast<double>(sourceHeight) * scale);

        calculated.resizedWidth = static_cast<int>(std::clamp(resizedWidth, 1.0, static_cast<double>(m_targetWidth)));
        calculated.resizedHeight = static_cast<int>(std::clamp(resizedHeight, 1.0, static_cast<double>(m_targetHeight)));

        // resize의 정수 반올림을 반영하여 실제 축별 비율로 복원한다.
        calculated.scaleX = static_cast<double>(calculated.resizedWidth) / sourceWidth;
        calculated.scaleY = static_cast<double>(calculated.resizedHeight) / sourceHeight;

        const int horizontalPadding = m_targetWidth - calculated.resizedWidth;
        const int verticalPadding = m_targetHeight - calculated.resizedHeight;

        // 홀수 패딩의 나머지 한 픽셀은 오른쪽 또는 아래쪽으로 둔다.
        calculated.padLeft = horizontalPadding / 2;
        calculated.padTop = verticalPadding / 2;

        info = calculated;

        return true;
    }
}
