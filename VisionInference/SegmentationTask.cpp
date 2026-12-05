#include "SegmentationTask.h"

#include "CudaPreprocess.cuh"

#include <NvInferRuntime.h> // for nvinfer1::DataType
#include <opencv2/imgproc.hpp> // for cv::resize, cv::INTER_LINEAR
#include <opencv2/core.hpp> // for cv::Mat, cv::Size, cv::Rect, cv::Vec3b, CV_8UC3, CV_32FC1

#include <algorithm> // for std::min, std::clamp, std::fill, std::sort
#include <new> // for std::bad_alloc
#include <numeric> // for std::gcd
#include <cstddef> // for std::size_t
#include <cstdint> // for std::int64_t, std::uint8_t
#include <limits> // for std::numeric_limits
#include <span> // for std::span
#include <cmath> // for std::isfinite, std::floor, std::ceil, std::log
#include <variant> // for std::get_if
#include <vector> // for std::vector

namespace VisionInference::Detail
{
    namespace
    {
        namespace BgrChannel
        {
            enum Index { Blue = 0, Green, Red };
        }

        // 이미지 입력과 prototype 출력 모두 NCHW 구조다.
        namespace TensorAxis
        {
            enum Index { Batch = 0, Channels, Height, Width };
        }

        namespace PredictionAxis
        {
            enum Index { Batch = 0, Candidates, Fields };
        }

        namespace PredictionColumn
        {
            enum Index { Left = 0, Top, Right, Bottom, Score, ClassId, MaskBegin };
        }
    }

    Status SegmentationTask::Configure(
        std::span<const TensorBuffer> inputs,
        std::span<const TensorBuffer> outputs,
        const ModelOptions& options) noexcept
    {
        // 재설정 실패 시 이전 모델 정보가 남지 않도록 초기화한다.
        m_targetWidth = 0;
        m_targetHeight = 0;
        m_predictionIndex = 0;
        m_prototypeIndex = 0;
        m_candidateCount = 0;
        m_maskChannels = 0;
        m_maskWidth = 0;
        m_maskHeight = 0;
        m_classCount = 0;
        m_maxPixels = 0;

        if (options.taskKind != TaskKind::Segmentation ||
            inputs.size() != 1 || outputs.size() != 2)
        {
            return Status::UnsupportedModel;
        }

        if (options.segmentationClassCount <= 0 ||
            options.segmentationClassCount > 255 ||
            options.segmentationMaxPixels == 0)
        {
            return Status::InvalidArgument;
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
        const auto& inputShape = input.Shape();

        if (input.Name().empty() ||
            input.DataType() != nvinfer1::DataType::kFLOAT ||
            input.ElementCount() == 0)
        {
            return Status::UnsupportedModel;
        }

        constexpr int maxInt = (std::numeric_limits<int>::max)();

        if (inputShape.nbDims != 4 ||
            inputShape.d[TensorAxis::Batch] != 1 ||
            inputShape.d[TensorAxis::Channels] != 3 ||
            inputShape.d[TensorAxis::Height] <= 0 ||
            inputShape.d[TensorAxis::Width] <= 0 ||
            inputShape.d[TensorAxis::Height] > maxInt ||
            inputShape.d[TensorAxis::Width] > maxInt)
        {
            return Status::UnsupportedModel;
        }

        // outputs.size 는 유효 인덱스가 아니므로 미발견 표시로 사용
        std::size_t predictionIndex = outputs.size();
        std::size_t prototypeIndex = outputs.size();

        for (std::size_t index = 0; index < outputs.size(); ++index)
        {
            const auto& output = outputs[index];

            if (output.Name().empty() ||
                output.Name() == input.Name() ||
                output.DataType() != nvinfer1::DataType::kFLOAT ||
                output.ElementCount() == 0)
            {
                return Status::UnsupportedModel;
            }

            if (output.Shape().nbDims == 3 &&
                predictionIndex == outputs.size())
            {
                predictionIndex = index;
            }
            else if (output.Shape().nbDims == 4 &&
                prototypeIndex == outputs.size())
            {
                prototypeIndex = index;
            }
            else
            {
                return Status::UnsupportedModel;
            }
        }

        if (predictionIndex == outputs.size() ||
            prototypeIndex == outputs.size())
        {
            return Status::UnsupportedModel;
        }

        const auto& prediction = outputs[predictionIndex];
        const auto& prototype = outputs[prototypeIndex];

        if (prediction.Name() == prototype.Name())
        {
            return Status::UnsupportedModel;
        }

        const auto& predictionShape = prediction.Shape();
        const auto& prototypeShape = prototype.Shape();

        // Prototype: [1, M, maskHeight, maskWidth].
        if (prototypeShape.d[TensorAxis::Batch] != 1 ||
            prototypeShape.d[TensorAxis::Channels] <= 0 ||
            prototypeShape.d[TensorAxis::Height] <= 0 ||
            prototypeShape.d[TensorAxis::Width] <= 0 ||
            prototypeShape.d[TensorAxis::Channels] > maxInt ||
            prototypeShape.d[TensorAxis::Height] > maxInt ||
            prototypeShape.d[TensorAxis::Width] > maxInt)
        {
            return Status::UnsupportedModel;
        }

        const std::int64_t maskChannels = prototypeShape.d[TensorAxis::Channels];

        // Prediction: [1, N, 6 + M].
        // 후보의 계수 개수와 prototype 채널 수가 일치해야 한다.
        if (predictionShape.d[PredictionAxis::Batch] != 1 ||
            predictionShape.d[PredictionAxis::Candidates] <= 0 ||
            predictionShape.d[PredictionAxis::Candidates] > maxInt ||
            predictionShape.d[PredictionAxis::Fields] !=
            PredictionColumn::MaskBegin + maskChannels)
        {
            return Status::UnsupportedModel;
        }

        m_targetWidth = static_cast<int>(inputShape.d[TensorAxis::Width]);
        m_targetHeight = static_cast<int>(inputShape.d[TensorAxis::Height]);

        m_predictionIndex = predictionIndex;
        m_prototypeIndex = prototypeIndex;

        m_candidateCount = static_cast<std::size_t>(predictionShape.d[PredictionAxis::Candidates]);

        m_maskChannels = static_cast<int>(maskChannels);
        m_maskWidth = static_cast<int>(prototypeShape.d[TensorAxis::Width]);
        m_maskHeight = static_cast<int>(prototypeShape.d[TensorAxis::Height]);

        m_classCount = options.segmentationClassCount;
        m_maxPixels = options.segmentationMaxPixels;

        return Status::Ok;
    }

    std::size_t SegmentationTask::ResultCapacity() const noexcept
    {
        return m_maxPixels;
    }

    Status SegmentationTask::ValidateOptions(const InferenceOptions& options) const noexcept
    {
        if (m_candidateCount == 0 ||
            m_classCount == 0 ||
            m_maxPixels == 0)
        {
            return Status::ModelNotOpen;
        }

        const auto* segmentation = std::get_if<SegmentationOptions>(&options);

        if (segmentation == nullptr)
        {
            return Status::InvalidArgument;
        }

        // 객체 점수 기준은 0과 1을 포함한다.
        if (!std::isfinite(segmentation->scoreThreshold) ||
            segmentation->scoreThreshold < 0.0f ||
            segmentation->scoreThreshold > 1.0f)
        {
            return Status::InvalidArgument;
        }

        // 마스크 확률 기준은 0과 1 사이의 유한값으로 제한한다.
        if (!std::isfinite(segmentation->maskThreshold) ||
            segmentation->maskThreshold <= 0.0f ||
            segmentation->maskThreshold >= 1.0f)
        {
            return Status::InvalidArgument;
        }

        // 0은 모델이 제공하는 후보 한도까지 처리한다는 의미다.
        if (segmentation->maxInstances > m_candidateCount)
        {
            return Status::InvalidArgument;
        }

        return Status::Ok;
    }

    Status SegmentationTask::Preprocess(const cv::Mat& image, std::span<TensorBuffer> inputs) const noexcept
    {
        if (m_targetWidth <= 0 ||
            m_targetHeight <= 0 ||
            m_maxPixels == 0)
        {
            return Status::ModelNotOpen;
        }

        if (image.empty() ||
            image.dims != 2 ||
            image.type() != CV_8UC3 ||
            image.rows <= 0 ||
            image.cols <= 0 ||
            image.step[1] != 3 ||
            inputs.size() != 1)
        {
            return Status::InvalidArgument;
        }

        const auto sourceWidth = static_cast<std::size_t>(image.cols);
        const auto sourceHeight = static_cast<std::size_t>(image.rows);

        constexpr std::size_t maxSize = (std::numeric_limits<std::size_t>::max)();

        // ROI와 행 패딩은 허용하되 잘못된 stride와 크기 계산은 거부한다.
        if (sourceWidth > maxSize / 3 ||
            image.step[0] < sourceWidth * 3 ||
            image.step[0] > maxSize / sourceHeight ||
            sourceWidth > maxSize / sourceHeight)
        {
            return Status::InvalidArgument;
        }

        // 결과 클래스 맵은 원본 이미지 크기이므로 결과 슬롯 한도를 확인한다.
        if (sourceWidth * sourceHeight > m_maxPixels)
        {
            return Status::ResourceExhausted;
        }

        auto& input = inputs.front();
        const auto& shape = input.Shape();
        auto host = input.Host();

        if (input.DataType() != nvinfer1::DataType::kFLOAT ||
            shape.nbDims != 4 ||
            shape.d[TensorAxis::Batch] != 1 ||
            shape.d[TensorAxis::Channels] != 3 ||
            shape.d[TensorAxis::Height] != m_targetHeight ||
            shape.d[TensorAxis::Width] != m_targetWidth)
        {
            return Status::InvalidArgument;
        }

        const auto targetWidth = static_cast<std::size_t>(m_targetWidth);
        const auto targetHeight = static_cast<std::size_t>(m_targetHeight);

        if (targetWidth > maxSize / targetHeight)
        {
            return Status::InvalidArgument;
        }

        // 한 채널이 차지하는 원소 수다.
        const std::size_t planeSize = targetWidth * targetHeight;

        if (planeSize > maxSize / 3 || input.ElementCount() != planeSize * 3)
        {
            return Status::InvalidArgument;
        }

        if (host.size() != input.ElementCount())
        {
            return Status::ResourcePreparationFailed;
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

            constexpr float normalizeScale = 1.0f / 255.0f;
            constexpr float paddingValue = 114.0f * normalizeScale;

            // 전체를 패딩으로 채운 뒤 실제 이미지 영역만 덮어쓴다.
            std::fill(host.begin(), host.end(), paddingValue);

            float* const red = host.data();
            float* const green = red + planeSize;
            float* const blue = green + planeSize;

            for (int y = 0; y < info.resizedHeight; ++y)
            {
                const cv::Vec3b* row = resized.ptr<cv::Vec3b>(y);

                const std::size_t destinationRow = static_cast<std::size_t>(y + info.padTop) * targetWidth;

                for (int x = 0; x < info.resizedWidth; ++x)
                {
                    const std::size_t index = destinationRow + static_cast<std::size_t>(x + info.padLeft);

                    // BGR를 RGB 평면으로 분리하면서 0~1로 정규화한다.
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

    Status SegmentationTask::PreprocessGpu(
        const unsigned char* source,
        std::size_t sourceStrideBytes,
        int sourceWidth,
        int sourceHeight,
        std::span<TensorBuffer> inputs,
        cudaStream_t stream) const noexcept
    {
        if (m_targetWidth <= 0 ||
            m_targetHeight <= 0 ||
            m_maxPixels == 0)
        {
            return Status::ModelNotOpen;
        }

        // source는 이미 GPU로 업로드된 BGR 이미지다.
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

        // 행 패딩을 허용하되 주소와 픽셀 수 계산의 오버플로우를 방지한다.
        if (width > maxSize / 3 ||
            sourceStrideBytes < width * 3 ||
            sourceStrideBytes > maxSize / height ||
            width > maxSize / height)
        {
            return Status::InvalidArgument;
        }

        if (width * height > m_maxPixels)
        {
            return Status::ResourceExhausted;
        }

        auto& input = inputs.front();
        const auto& shape = input.Shape();

        if (input.DataType() != nvinfer1::DataType::kFLOAT ||
            shape.nbDims != 4 ||
            shape.d[TensorAxis::Batch] != 1 ||
            shape.d[TensorAxis::Channels] != 3 ||
            shape.d[TensorAxis::Height] != m_targetHeight ||
            shape.d[TensorAxis::Width] != m_targetWidth)
        {
            return Status::InvalidArgument;
        }

        const auto targetWidth = static_cast<std::size_t>(m_targetWidth);
        const auto targetHeight = static_cast<std::size_t>(m_targetHeight);

        if (targetWidth > maxSize / targetHeight)
        {
            return Status::InvalidArgument;
        }

        const std::size_t planeSize = targetWidth * targetHeight;

        if (planeSize > maxSize / 3 || input.ElementCount() != planeSize * 3)
        {
            return Status::InvalidArgument;
        }

        if (input.DeviceData() == nullptr)
        {
            return Status::ResourcePreparationFailed;
        }

        LetterboxInfo info;

        // CPU 경로와 동일한 resize 크기와 패딩 위치를 사용한다.
        if (!CalculateLetterbox(sourceWidth, sourceHeight, info))
        {
            return Status::InvalidArgument;
        }

        // OBJ와 SEG의 입력 전처리가 같으므로 기존 커널을 재사용한다.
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
                static_cast<float*>(input.DeviceData()),
                stream),
            "LaunchDetectionPreprocess"))
        {
            return Status::ExecutionFailed;
        }

        // 커널 등록 성공이며, GPU 작업 완료 대기는 호출자가 담당한다.
        return Status::Ok;
    }

    Status SegmentationTask::Postprocess(
        std::span<const TensorBuffer> outputs,
        cv::Size sourceSize,
        const InferenceOptions& options,
        TaskResult& result) const noexcept
    {
        result.Clear();

        const Status optionStatus = ValidateOptions(options);

        if (optionStatus != Status::Ok)
        {
            return optionStatus;
        }

        if (sourceSize.width <= 0 || sourceSize.height <= 0)
        {
            return Status::InvalidArgument;
        }

        const auto width = static_cast<std::size_t>(sourceSize.width);
        const auto height = static_cast<std::size_t>(sourceSize.height);

        constexpr std::size_t maxSize = (std::numeric_limits<std::size_t>::max)();

        if (width > maxSize / height)
        {
            return Status::InvalidArgument;
        }

        const std::size_t pixelCount = width * height;

        if (pixelCount > m_maxPixels)
        {
            return Status::ResourceExhausted;
        }

        // 결과는 접수 시 확보한 슬롯의 용량 안에서 생성한다.
        if (result.segmentation.capacity() < pixelCount)
        {
            return Status::ResourcePreparationFailed;
        }

        std::vector<std::size_t> selected;

        const Status selectStatus = SelectCandidates(outputs, options, selected);

        if (selectStatus != Status::Ok)
        {
            return selectStatus;
        }

        LetterboxInfo info;

        if (!CalculateLetterbox(sourceSize.width, sourceSize.height, info))
        {
            return Status::InvalidArgument;
        }

        const auto predictions = outputs[m_predictionIndex].Host();
        const auto prototypes = outputs[m_prototypeIndex].Host();

        const std::size_t rowSize = static_cast<std::size_t>(PredictionColumn::MaskBegin) + static_cast<std::size_t>(m_maskChannels);

        const auto* segmentation = std::get_if<SegmentationOptions>(&options);

        // sigmoid를 픽셀마다 계산하는 대신 확률 임계값을 logit으로 변환한다.
        const double threshold = segmentation->maskThreshold;
        const double logitThreshold = std::log(threshold / (1.0 - threshold));

        try
        {
            // 후보가 없을 때도 원본 크기의 배경 맵을 반환한다.
            result.segmentation.resize(pixelCount);
            std::fill(result.segmentation.begin(), result.segmentation.end(), std::uint8_t{ 0 });

            // 요청 안에서 모든 후보가 두 작업 버퍼를 재사용한다.
            cv::Mat mask;
            cv::Mat restored;

            for (const std::size_t candidate : selected)
            {
                const float* row = predictions.data() + candidate * rowSize;

                // 모델 입력 좌표에서 패딩을 제거하고 원본 좌표로 복원한다.
                const double left = std::clamp(
                    (static_cast<double>(row[PredictionColumn::Left]) -
                        info.padLeft) / info.scaleX,
                    0.0,
                    static_cast<double>(sourceSize.width));

                const double top = std::clamp(
                    (static_cast<double>(row[PredictionColumn::Top]) -
                        info.padTop) / info.scaleY,
                    0.0,
                    static_cast<double>(sourceSize.height));

                const double right = std::clamp(
                    (static_cast<double>(row[PredictionColumn::Right]) -
                        info.padLeft) / info.scaleX,
                    0.0,
                    static_cast<double>(sourceSize.width));

                const double bottom = std::clamp(
                    (static_cast<double>(row[PredictionColumn::Bottom]) -
                        info.padTop) / info.scaleY,
                    0.0,
                    static_cast<double>(sourceSize.height));

                // 정수 픽셀 좌표에 left <= x < right 조건을 적용한다.
                const int beginX = static_cast<int>(std::ceil(left));
                const int beginY = static_cast<int>(std::ceil(top));
                const int endX = static_cast<int>(std::ceil(right));
                const int endY = static_cast<int>(std::ceil(bottom));

                if (beginX >= endX || beginY >= endY)
                {
                    continue;
                }

                const std::span<const float> coefficients(
                    row + PredictionColumn::MaskBegin,
                    static_cast<std::size_t>(m_maskChannels));

                Status status = CalculateMask(coefficients, prototypes, mask);

                if (status != Status::Ok)
                {
                    result.Clear();
                    return status;
                }

                status = RestoreMask(mask, sourceSize, restored);

                if (status != Status::Ok)
                {
                    result.Clear();
                    return status;
                }

                // 0은 배경이므로 모델의 클래스 ID에 1을 더한다.
                const auto label = static_cast<std::uint8_t>(static_cast<int>(row[PredictionColumn::ClassId]) + 1);

                for (int y = beginY; y < endY; ++y)
                {
                    const float* maskRow = restored.ptr<float>(y);

                    std::uint8_t* destination =
                        result.segmentation.data() +
                        static_cast<std::size_t>(y) * width;

                    for (int x = beginX; x < endX; ++x)
                    {
                        const float value = maskRow[x];

                        if (!std::isfinite(value))
                        {
                            result.Clear();
                            return Status::PostprocessFailed;
                        }

                        // 높은 점수 후보가 이미 차지한 픽셀은 유지한다.
                        if (destination[x] == 0 &&
                            static_cast<double>(value) > logitThreshold)
                        {
                            destination[x] = label;
                        }
                    }
                }
            }

            // 모든 후보 처리가 성공한 뒤에만 결과 크기를 확정한다.
            result.segmentationWidth = sourceSize.width;
            result.segmentationHeight = sourceSize.height;

            return Status::Ok;
        }
        catch (const std::bad_alloc&)
        {
            result.Clear();
            return Status::OutOfMemory;
        }
        catch (...)
        {
            result.Clear();
            return Status::PostprocessFailed;
        }
    }

    bool SegmentationTask::CalculateLetterbox(int sourceWidth, int sourceHeight, LetterboxInfo& info) const noexcept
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

    Status SegmentationTask::SelectCandidates(
        std::span<const TensorBuffer> outputs,
        const InferenceOptions& options,
        std::vector<std::size_t>& selected) const noexcept
    {
        selected.clear();

        const Status optionStatus = ValidateOptions(options);

        if (optionStatus != Status::Ok)
        {
            return optionStatus;
        }

        if (outputs.size() != 2 ||
            m_predictionIndex >= outputs.size() ||
            m_prototypeIndex >= outputs.size() ||
            m_predictionIndex == m_prototypeIndex)
        {
            return Status::InvalidArgument;
        }

        const auto& prediction = outputs[m_predictionIndex];
        const auto& prototype = outputs[m_prototypeIndex];

        const auto& predictionShape = prediction.Shape();
        const auto& prototypeShape = prototype.Shape();

        const std::int64_t fieldCount = static_cast<std::int64_t>(PredictionColumn::MaskBegin) + m_maskChannels;

        // Configure에서 확인한 prediction 구조와 일치하는지 검사한다.
        if (prediction.DataType() != nvinfer1::DataType::kFLOAT ||
            predictionShape.nbDims != 3 ||
            predictionShape.d[PredictionAxis::Batch] != 1 ||
            predictionShape.d[PredictionAxis::Candidates] !=
            static_cast<std::int64_t>(m_candidateCount) ||
            predictionShape.d[PredictionAxis::Fields] != fieldCount)
        {
            return Status::InvalidArgument;
        }

        // Prototype은 [1, maskChannels, maskHeight, maskWidth]다.
        if (prototype.DataType() != nvinfer1::DataType::kFLOAT ||
            prototypeShape.nbDims != 4 ||
            prototypeShape.d[TensorAxis::Batch] != 1 ||
            prototypeShape.d[TensorAxis::Channels] != m_maskChannels ||
            prototypeShape.d[TensorAxis::Height] != m_maskHeight ||
            prototypeShape.d[TensorAxis::Width] != m_maskWidth)
        {
            return Status::InvalidArgument;
        }

        const auto predictions = prediction.Host();
        const auto prototypes = prototype.Host();

        // 원소 수는 TensorBuffer::SetInfo에서 shape를 기준으로 계산한다.
        if (predictions.empty() ||
            prototypes.empty() ||
            predictions.size() != prediction.ElementCount() ||
            prototypes.size() != prototype.ElementCount())
        {
            return Status::ResourcePreparationFailed;
        }

        const auto rowSize = static_cast<std::size_t>(fieldCount);
        const auto* segmentation = std::get_if<SegmentationOptions>(&options);

        // 후보를 선택하기 전에 전체 출력의 숫자 유효성을 확인
        for (std::size_t index = 0; index < m_candidateCount; ++index)
        {
            const float* row = predictions.data() + index * rowSize;

            // 좌표, 점수, 클래스 ID, 마스크 계수를 모두 확인한다.
            for (std::size_t field = 0; field < rowSize; ++field)
            {
                if (!std::isfinite(row[field]))
                {
                    return Status::PostprocessFailed;
                }
            }

            const float score = row[PredictionColumn::Score];
            const float classId = row[PredictionColumn::ClassId];

            if (score < 0.0f || score > 1.0f ||
                classId < 0.0f ||
                classId >= static_cast<float>(m_classCount) ||
                std::floor(classId) != classId)
            {
                return Status::PostprocessFailed;
            }
        }

        // Prototype 하나의 비정상 값도 여러 객체의 마스크에 영향을 준다.
        for (const float value : prototypes)
        {
            if (!std::isfinite(value))
            {
                return Status::PostprocessFailed;
            }
        }

        try
        {
            selected.reserve(m_candidateCount);

            for (std::size_t index = 0; index < m_candidateCount; ++index)
            {
                const float* row = predictions.data() + index * rowSize;

                // threshold와 같은 점수도 포함한다.
                if (row[PredictionColumn::Score] < segmentation->scoreThreshold)
                {
                    continue;
                }

                // 넓이나 높이가 없는 후보는 마스크를 만들지 않는다.
                if (row[PredictionColumn::Right] <= row[PredictionColumn::Left] ||
                    row[PredictionColumn::Bottom] <= row[PredictionColumn::Top])
                {
                    continue;
                }

                selected.push_back(index);
            }

            std::sort(
                selected.begin(),
                selected.end(),
                [predictions, rowSize](
                    std::size_t left,
                    std::size_t right) noexcept
                {
                    const float leftScore = predictions[left * rowSize + PredictionColumn::Score];
                    const float rightScore = predictions[right * rowSize + PredictionColumn::Score];

                    if (leftScore != rightScore)
                    {
                        return leftScore > rightScore;
                    }

                    // 동점이면 모델 출력의 원래 후보 순서를 유지한다.
                    return left < right;
                });

            // 높은 점수부터 정렬한 다음 요청한 개수로 제한한다.
            if (segmentation->maxInstances != 0 && selected.size() > segmentation->maxInstances)
            {
                selected.resize(segmentation->maxInstances);
            }

            return Status::Ok;
        }
        catch (const std::bad_alloc&)
        {
            selected.clear();
            return Status::OutOfMemory;
        }
        catch (...)
        {
            selected.clear();
            return Status::PostprocessFailed;
        }
    }

    Status SegmentationTask::CalculateMask(
        std::span<const float> coefficients,
        std::span<const float> prototypes,
        cv::Mat& mask) const noexcept
    {
        if (m_maskChannels <= 0 ||
            m_maskWidth <= 0 ||
            m_maskHeight <= 0)
        {
            return Status::ModelNotOpen;
        }

        const auto channels = static_cast<std::size_t>(m_maskChannels);
        const auto width = static_cast<std::size_t>(m_maskWidth);
        const auto height = static_cast<std::size_t>(m_maskHeight);

        constexpr std::size_t maxSize = (std::numeric_limits<std::size_t>::max)();

        if (width > maxSize / height)
        {
            return Status::InvalidArgument;
        }

        const std::size_t planeSize = width * height;

        if (planeSize > maxSize / channels ||
            coefficients.size() != channels ||
            prototypes.size() != planeSize * channels)
        {
            return Status::InvalidArgument;
        }

        try
        {
            mask.create(m_maskHeight, m_maskWidth, CV_32FC1);

            for (int y = 0; y < m_maskHeight; ++y)
            {
                float* destination = mask.ptr<float>(y);

                const std::size_t rowOffset = static_cast<std::size_t>(y) * width;

                std::fill(destination, destination + m_maskWidth, 0.0f);

                for (std::size_t channel = 0; channel < channels; ++channel)
                {
                    const float coefficient = coefficients[channel];
                    const float* source = prototypes.data() + channel * planeSize + rowOffset;

                    for (int x = 0; x < m_maskWidth; ++x)
                    {
                        destination[x] += coefficient * source[x];
                    }
                }

                for (int x = 0; x < m_maskWidth; ++x)
                {
                    if (!std::isfinite(destination[x]))
                    {
                        return Status::PostprocessFailed;
                    }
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
            return Status::PostprocessFailed;
        }
    }

    Status SegmentationTask::RestoreMask(
        const cv::Mat& mask,
        cv::Size sourceSize,
        cv::Mat& restored) const noexcept
    {
        if (m_maskWidth <= 0 ||
            m_maskHeight <= 0 ||
            m_maxPixels == 0)
        {
            return Status::ModelNotOpen;
        }

        if (mask.empty() ||
            mask.dims != 2 ||
            mask.type() != CV_32FC1 ||
            mask.cols != m_maskWidth ||
            mask.rows != m_maskHeight ||
            sourceSize.width <= 0 ||
            sourceSize.height <= 0)
        {
            return Status::InvalidArgument;
        }

        const auto width = static_cast<std::size_t>(sourceSize.width);
        const auto height = static_cast<std::size_t>(sourceSize.height);

        constexpr std::size_t maxSize = (std::numeric_limits<std::size_t>::max)();

        if (width > maxSize / height)
        {
            return Status::InvalidArgument;
        }

        if (width * height > m_maxPixels)
        {
            return Status::ResourceExhausted;
        }

        // 패딩 경계가 prototype의 정수 픽셀에 놓이도록 필요한 만큼만 확대한다.
        // 입력/prototype 비율을 엔진 정보로 계산하며 고정 배율 4를 가정하지 않는다.
        int factor = 1;
        if (m_targetWidth % m_maskWidth == 0 &&
            m_targetHeight % m_maskHeight == 0)
        {
            const int stride = m_targetWidth / m_maskWidth;
            if (stride > 0 && stride == m_targetHeight / m_maskHeight)
            {
                LetterboxInfo info;
                if (!CalculateLetterbox(sourceSize.width, sourceSize.height, info))
                {
                    return Status::InvalidArgument;
                }

                const int horizontalPadding = m_targetWidth - info.resizedWidth;
                const int verticalPadding = m_targetHeight - info.resizedHeight;
                int divisor = std::gcd(stride, horizontalPadding);
                divisor = std::gcd(divisor, verticalPadding);
                divisor = std::gcd(divisor, info.padLeft);
                divisor = std::gcd(divisor, info.padTop);
                factor = stride / divisor;
            }
        }

        const int workingWidth = m_maskWidth * factor;
        const int workingHeight = m_maskHeight * factor;

        // 원본 이미지가 prototype 해상도에서 차지하는 영역을 계산
        const double scale = (std::min)(
            static_cast<double>(workingWidth) / sourceSize.width,
            static_cast<double>(workingHeight) / sourceSize.height);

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

        const int contentWidth = static_cast<int>(std::clamp(
            roundToEven(static_cast<double>(sourceSize.width) * scale),
            1.0,
            static_cast<double>(workingWidth)));

        const int contentHeight = static_cast<int>(std::clamp(
            roundToEven(static_cast<double>(sourceSize.height) * scale),
            1.0,
            static_cast<double>(workingHeight)));

        // 홀수 패딩의 나머지는 오른쪽과 아래쪽에 둔다.
        const int left = (workingWidth - contentWidth) / 2;
        const int top = (workingHeight - contentHeight) / 2;

        try
        {
            cv::Mat working = mask;
            if (factor > 1)
            {
                cv::resize(mask, working, cv::Size(workingWidth, workingHeight),
                    0.0, 0.0, cv::INTER_LINEAR);
            }

            // ROI는 픽셀을 복사하지 않고 작업 마스크의 일부를 참조한다.
            const cv::Mat content = working(cv::Rect(left, top, contentWidth, contentHeight));

            // 이진화 전에 실수 값을 보간하여 마스크 경계를 복원한다.
            cv::resize(content, restored, sourceSize, 0.0, 0.0, cv::INTER_LINEAR);

            return Status::Ok;
        }
        catch (const std::bad_alloc&)
        {
            return Status::OutOfMemory;
        }
        catch (...)
        {
            return Status::PostprocessFailed;
        }
    }
}
