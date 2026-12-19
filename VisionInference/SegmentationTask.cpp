#include "SegmentationTask.h"

#include "CudaPreprocess.cuh"
#include "CudaPostprocess.cuh"

#include <cuda_runtime_api.h> // for cudaStream_t, cudaMemsetAsync, cudaMemcpyAsync, cudaMemcpyDeviceToHost, cudaStreamSynchronize

#include <NvInferRuntime.h> // for nvinfer1::DataType
#include <opencv2/imgproc.hpp> // for cv::resize, cv::INTER_LINEAR
#include <opencv2/core.hpp> // for cv::Mat, cv::Size, cv::Rect, cv::Vec3b, CV_8UC3, CV_32FC1

#include <algorithm> // for std::min, std::clamp, std::fill, std::sort
#include <new> // for std::bad_alloc
#include <numeric> // for std::gcd
#include <cstddef> // for std::size_t
#include <cstdint> // for std::int32_t, std::int64_t, std::uint8_t
#include <limits> // for std::numeric_limits
#include <span> // for std::span
#include <cmath> // for std::isfinite, std::floor, std::ceil, std::log
#include <variant> // for std::get_if
#include <vector> // for std::vector
#include <memory> // for std::make_unique
#include <utility> // for std::move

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

        using PredictionColumn = SegmentationOutput::Column;
    }

    Status SegmentationTask::Configure(
        std::span<const TensorBuffer> inputs,
        std::span<const TensorBuffer> outputs,
        const ModelOptions& options) noexcept
    {
        m_gpu.reset();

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
            static_cast<std::int64_t>(PredictionColumn::MaskBegin) + maskChannels)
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

        if (options.postprocessBackend == ProcessingBackend::Cuda)
        {
            const Status status = PrepareGpuResources(options.deviceId);
            if (status != Status::Ok)
            {
                m_candidateCount = 0;
                m_maxPixels = 0;
                return status;
            }
        }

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

    Status SegmentationTask::Preprocess(
        const cv::Mat& image,
        std::span<TensorBuffer> inputs,
        std::size_t imageIndex) const noexcept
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
        auto host = input.Host(imageIndex);

        if (input.DataType() != nvinfer1::DataType::kFLOAT ||
            shape.nbDims != 4 ||
            shape.d[TensorAxis::Batch] <= 0 ||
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

        if (planeSize > maxSize / 3 || input.ElementsPerImage() != planeSize * 3)
        {
            return Status::InvalidArgument;
        }

        if (host.size() != input.ElementsPerImage())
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
        cudaStream_t stream,
        std::size_t imageIndex) const noexcept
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
            shape.d[TensorAxis::Batch] <= 0 ||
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

        if (planeSize > maxSize / 3 || input.ElementsPerImage() != planeSize * 3)
        {
            return Status::InvalidArgument;
        }

        if (imageIndex >= static_cast<std::size_t>(shape.d[TensorAxis::Batch]))
        {
            return Status::InvalidArgument;
        }

        float* const destination = input.DeviceData(imageIndex);
        if (destination == nullptr)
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
                destination,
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
        TaskResult& result,
        std::size_t imageIndex) const noexcept
    {
        if (m_gpu)
        {
            // Download의 목적지 배열은 stream 동기화 후에만 읽는다.
            const Status optionStatus = ValidateOptions(options);

            cv::Size workingSize;
            cv::Rect contentRect;
            const Status regionStatus = CalculateMaskRegion(sourceSize, workingSize, contentRect);

            if (optionStatus != Status::Ok || regionStatus != Status::Ok)
            {
                result.Clear();

                return optionStatus != Status::Ok ? optionStatus : regionStatus;
            }

            const std::size_t pixels = static_cast<std::size_t>(sourceSize.width) * sourceSize.height;
            if (result.SegmentationError() != 0 || result.segmentation.size() != pixels)
            {
                result.Clear();

                return Status::PostprocessFailed;
            }

            result.segmentationWidth = sourceSize.width;
            result.segmentationHeight = sourceSize.height;

            return Status::Ok;
        }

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

        const Status selectStatus = SelectCandidates(outputs, options, imageIndex, selected);

        if (selectStatus != Status::Ok)
        {
            return selectStatus;
        }

        LetterboxInfo info;

        if (!CalculateLetterbox(sourceSize.width, sourceSize.height, info))
        {
            return Status::InvalidArgument;
        }

        const auto predictions = outputs[m_predictionIndex].Host(imageIndex);
        const auto prototypes = outputs[m_prototypeIndex].Host(imageIndex);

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

    Status SegmentationTask::PostprocessGpu(
        std::span<TensorBuffer> outputs,
        cv::Size sourceSize,
        const InferenceOptions& options,
        cudaStream_t stream,
        std::size_t imageIndex,
        OutputSlot& slot) const noexcept
    {
        const Status optionStatus = ValidateOptions(options);

        if (optionStatus != Status::Ok)
        {
            return optionStatus;
        }

        const auto* segmentation = std::get_if<SegmentationOptions>(&options);

        if (segmentation == nullptr || stream == nullptr)
        {
            return Status::InvalidArgument;
        }

        cv::Size workingSize;   // 중간 마스크 크기
        cv::Rect contentRect;   // 패딩 제외한 영역 크기

        const Status regionStatus = CalculateMaskRegion(sourceSize, workingSize, contentRect);

        if (regionStatus != Status::Ok)
        {
            return regionStatus;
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

        // Configure에서 확인한 prediction 구조와 같은지 검사한다.
        if (prediction.DataType() != nvinfer1::DataType::kFLOAT ||
            predictionShape.nbDims != 3 ||
            predictionShape.d[PredictionAxis::Batch] <= 0 ||
            imageIndex >= static_cast<std::size_t>(predictionShape.d[PredictionAxis::Batch]) ||
            predictionShape.d[PredictionAxis::Candidates] !=
            static_cast<std::int64_t>(m_candidateCount) ||
            predictionShape.d[PredictionAxis::Fields] != fieldCount)
        {
            return Status::InvalidArgument;
        }

        // Prototype은 [N, maskChannels, maskHeight, maskWidth]다.
        if (prototype.DataType() != nvinfer1::DataType::kFLOAT ||
            prototypeShape.nbDims != 4 ||
            prototypeShape.d[TensorAxis::Batch] != predictionShape.d[PredictionAxis::Batch] ||
            prototypeShape.d[TensorAxis::Channels] != m_maskChannels ||
            prototypeShape.d[TensorAxis::Height] != m_maskHeight ||
            prototypeShape.d[TensorAxis::Width] != m_maskWidth)
        {
            return Status::InvalidArgument;
        }

        // GPU 경로는 아직 D2H하지 않은 device 출력을 직접 읽는다.
        const auto* predictions = prediction.DeviceData(imageIndex);
        const auto* prototypes = prototype.DeviceData(imageIndex);
        if (predictions == nullptr || prototypes == nullptr)
        {
            return Status::ResourcePreparationFailed;
        }

        if (!m_gpu)
        {
            return Status::ResourcePreparationFailed;
        }

        const std::size_t rowSize = static_cast<std::size_t>(fieldCount);

        // CalculateMaskRegion에서 원본 픽셀 수의 범위 검사를 마쳤다.
        const std::size_t sourcePixels = static_cast<std::size_t>(sourceSize.width) * static_cast<std::size_t>(sourceSize.height);

        constexpr std::size_t maxSize = (std::numeric_limits<std::size_t>::max)();

        const auto maskWidth = static_cast<std::size_t>(m_maskWidth);
        const auto maskHeight = static_cast<std::size_t>(m_maskHeight);
        const auto workingWidth = static_cast<std::size_t>(workingSize.width);
        const auto workingHeight = static_cast<std::size_t>(workingSize.height);

        if (maskWidth > maxSize / maskHeight || workingWidth > maxSize / workingHeight)
        {
            return Status::UnsupportedModel;
        }

        const std::size_t maskPixels = maskWidth * maskHeight;
        const std::size_t workingPixels = workingWidth * workingHeight;

        // 패딩 경계 정수로 만들기 위해 임시로 크기를 키워야하는지에 대한 여부
        const bool needsExpansion = workingSize.width != m_maskWidth || workingSize.height != m_maskHeight;

        // 모델을 열 때 확보한 작업 공간을 요청마다 재사용한다.
        if (m_gpu->candidates.Data() == nullptr ||
            m_gpu->candidates.SizeBytes() / sizeof(std::int32_t) <
            m_candidateCount ||
            m_gpu->candidateCount.Data() == nullptr ||
            m_gpu->candidateCount.SizeBytes() < sizeof(std::int32_t) ||
            slot.error.Data() == nullptr ||
            slot.error.SizeBytes() < sizeof(std::int32_t) ||
            m_gpu->mask.Data() == nullptr ||
            m_gpu->mask.SizeBytes() / sizeof(float) < maskPixels ||
            slot.buffer.Data() == nullptr ||
            slot.buffer.SizeBytes() < sourcePixels)
        {
            return Status::ResourcePreparationFailed;
        }

        if (needsExpansion &&
            (m_gpu->expandedMask.Data() == nullptr ||
                m_gpu->expandedMask.SizeBytes() / sizeof(float) < workingPixels))
        {
            return Status::ResourcePreparationFailed;
        }

        auto* candidates = static_cast<std::int32_t*>(m_gpu->candidates.Data());
        auto* selectedCount = static_cast<std::int32_t*>(m_gpu->candidateCount.Data());
        auto* error = static_cast<std::int32_t*>(slot.error.Data());
        auto* classMap = static_cast<std::uint8_t*>(slot.buffer.Data()); // 최종 결과가 담기는 버퍼

        LetterboxInfo letterbox;

        if (!CalculateLetterbox(sourceSize.width, sourceSize.height, letterbox))
        {
            return Status::InvalidArgument;
        }

        // CPU 후처리와 동일하게 확률 임계값을 logit 임계값으로 바꿔 확률로 변환.
        const double threshold = segmentation->maskThreshold;
        const double logitThreshold = std::log(threshold / (1.0 - threshold));

        // 모델 출력 크기와 동일한 크기의 재사용 버퍼
        auto* mask = static_cast<float*>(m_gpu->mask.Data());
        auto* expandedMask = static_cast<float*>(m_gpu->expandedMask.Data());

        // 실제 선택 수는 GPU에 있으므로 CPU에서는 처리 가능한 상한을 사용한다.
        const std::size_t candidateLimit = segmentation->maxInstances == 0 ? m_candidateCount : segmentation->maxInstances;

        // 이전 요청의 결과를 지운다. 클래스 맵의 0은 배경이다.
        if (!CheckCuda(
            cudaMemsetAsync(classMap, 0, sourcePixels, stream),
            "cudaMemsetAsync segmentation class map"))
        {
            return Status::ExecutionFailed;
        }

        // 이 실행 함수 내부에서 error를 0으로 초기화한다.
        if (!CheckCuda(
            LaunchSegmentationValidate(
                predictions,
                m_candidateCount,
                rowSize,
                prototypes,
                prototype.ElementsPerImage(),
                m_classCount,
                error,
                stream),
            "LaunchSegmentationValidate"))
        {
            return Status::ExecutionFailed;
        }

        // 같은 stream이므로 검증이 끝난 뒤 후보 선택을 수행한다.
        // selectedCount는 커널 내부에서 초기화한다.
        // score 가 높은 순서로 정렬한 후보 index array 를 반환
        if (!CheckCuda(
            LaunchSegmentationSelectCandidates(
                predictions,
                m_candidateCount,
                rowSize,
                segmentation->scoreThreshold,
                segmentation->maxInstances,
                error,
                candidates,     // 출력 후보 index
                selectedCount,  // 출력 후보 수량
                stream),
            "LaunchSegmentationSelectCandidates"))
        {
            return Status::ExecutionFailed;
        }

        // D2H 메모리 복사해서 GPU 에서 계산된 수량을 읽어야하므로 동기화 수행 필요.
        // 선택된 후보 수만큼만 마스크 커널을 실행하려고, 커널 호출 비용을 줄이기 위해 필요함.
        std::int32_t count = 0;
        const auto copyStatus = cudaMemcpyAsync(&count, selectedCount, sizeof(count), cudaMemcpyDeviceToHost, stream);
        const auto syncStatus = cudaStreamSynchronize(stream);
        const bool copied = CheckCuda(copyStatus, "segmentation selected count download");
        const bool synchronized = CheckCuda(syncStatus, "segmentation selected count synchronization");
        if (!copied || !synchronized)
        {
            return Status::ExecutionFailed;
        }

        if (count < 0 || static_cast<std::size_t>(count) > candidateLimit)
        {
            return Status::PostprocessFailed;
        }

        // 선택된 객체를 하나씩 꺼내서, 그 객체의 마스크를 만들고 최종 클래스 맵에 합친다.
        // 선택되지 않은 후보의 마스크 계산·확대·병합은 등록하지 않는다.
        const auto selectedLimit = static_cast<std::size_t>(count);
        for (std::size_t ordinal = 0; ordinal < selectedLimit; ++ordinal)
        {
            // 정렬된 후보 목록의 ordinal번째 객체 마스크를 계산한다.
            if (!CheckCuda(
                LaunchSegmentationCalculateMask(
                    predictions,
                    m_candidateCount,
                    rowSize,
                    prototypes,
                    maskPixels,
                    candidates,
                    selectedCount,
                    ordinal,
                    mask,
                    error,
                    stream),
                "LaunchSegmentationCalculateMask"))
            {
                return Status::ExecutionFailed;
            }

            // 확대가 필요 없으면 prototype 해상도의 마스크를 그대로 사용한다.
            const float* workingMask = mask;

            if (needsExpansion)
            {
                // 필요 시 패딩 경계를 정수 좌표로 표현할 수 있는 크기까지 확대한다.
                if (!CheckCuda(
                    LaunchSegmentationResizeMask(
                        mask,
                        m_maskWidth,
                        m_maskHeight,
                        expandedMask,
                        workingSize.width,
                        workingSize.height,
                        selectedCount,
                        ordinal,
                        error,
                        stream),
                    "LaunchSegmentationResizeMask"))
                {
                    return Status::ExecutionFailed;
                }

                workingMask = expandedMask;
            }

            // 최종 클래스 맵에 해당 객체의 영역을 기록.
            // 패딩 제거·원본 좌표 보간·임계값 적용을 수행하며 클래스 맵에 합친다.
            // 이때, 더 높은 후보 점수가 가진 후보로 덮어 씌어진다.
            if (!CheckCuda(
                LaunchSegmentationMergeMask(
                    predictions,
                    m_candidateCount,
                    rowSize,
                    candidates,
                    selectedCount,
                    ordinal,
                    workingMask,
                    workingSize.width,
                    workingSize.height,
                    contentRect.x,
                    contentRect.y,
                    contentRect.width,
                    contentRect.height,
                    sourceSize.width,
                    sourceSize.height,
                    letterbox.padLeft,
                    letterbox.padTop,
                    letterbox.scaleX,
                    letterbox.scaleY,
                    logitThreshold,
                    classMap,
                    error,
                    stream),
                "LaunchSegmentationMergeMask"))
            {
                return Status::ExecutionFailed;
            }
        }

        // GPU 작업 등록이 끝났다는 의미이며, 완료 대기는 호출자가 수행한다.
        return Status::Ok;
    }

    Status SegmentationTask::Download(
        std::span<TensorBuffer> outputs,
        cv::Size sourceSize,
        TaskResult& result,
        cudaStream_t stream,
        const OutputSlot& slot) const noexcept
    {
        // GPU 작업 공간은 GPU 후처리 모드에서만 생성한다.
        if (!m_gpu)
        {
            return InferenceInterface::Download(outputs, sourceSize, result, stream, slot);
        }

        if (stream == nullptr)
        {
            return Status::InvalidArgument;
        }

        cv::Size workingSize;
        cv::Rect contentRect;

        const Status regionStatus = CalculateMaskRegion(sourceSize, workingSize, contentRect);

        if (regionStatus != Status::Ok)
        {
            return regionStatus;
        }

        const std::size_t pixelCount = static_cast<std::size_t>(sourceSize.width) * static_cast<std::size_t>(sourceSize.height);

        if (slot.buffer.Data() == nullptr ||
            slot.buffer.SizeBytes() < pixelCount ||
            slot.error.Data() == nullptr ||
            slot.error.SizeBytes() < sizeof(std::int32_t) ||
            result.segmentation.capacity() < pixelCount)
        {
            return Status::ResourcePreparationFailed;
        }

        try
        {
            // 접수 시 확보한 용량을 사용하므로 여기서는 재할당하지 않는다.
            result.Clear();
            result.segmentation.resize(pixelCount);
        }
        catch (const std::bad_alloc&)
        {
            return Status::OutOfMemory;
        }
        catch (...)
        {
            return Status::PostprocessFailed;
        }

        // 고정 메모리 등록은 풀 생성 시 확보한 주소에만 유효하다.
        if (result.registeredMap && result.registeredMap != result.segmentation.data())
        {
            return Status::ResourcePreparationFailed;
        }

        // 정상 오류 상태를 내려받기 전에는 성공으로 판정하지 않는다.
        result.SegmentationError() = 1;

        if (!CheckCuda(
            cudaMemcpyAsync(
                &result.SegmentationError(),
                slot.error.Data(),
                sizeof(result.SegmentationError()),
                cudaMemcpyDeviceToHost,
                stream),
            "segmentation error cudaMemcpyAsync"))
        {
            return Status::ExecutionFailed;
        }

        // 중간 host 버퍼 없이 요청이 소유한 결과 배열로 직접 복사한다.
        if (!CheckCuda(
            cudaMemcpyAsync(
                result.segmentation.data(),
                slot.buffer.Data(),
                pixelCount,
                cudaMemcpyDeviceToHost,
                stream),
            "segmentation class map cudaMemcpyAsync"))
        {
            return Status::ExecutionFailed;
        }

        // 크기 정보는 동기화와 오류 확인이 끝난 Postprocess에서 확정한다.
        return Status::Ok;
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
        std::size_t imageIndex,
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
            predictionShape.d[PredictionAxis::Batch] <= 0 ||
            imageIndex >= static_cast<std::size_t>(predictionShape.d[PredictionAxis::Batch]) ||
            predictionShape.d[PredictionAxis::Candidates] !=
            static_cast<std::int64_t>(m_candidateCount) ||
            predictionShape.d[PredictionAxis::Fields] != fieldCount)
        {
            return Status::InvalidArgument;
        }

        // Prototype은 [N, maskChannels, maskHeight, maskWidth]다.
        if (prototype.DataType() != nvinfer1::DataType::kFLOAT ||
            prototypeShape.nbDims != 4 ||
            prototypeShape.d[TensorAxis::Batch] != predictionShape.d[PredictionAxis::Batch] ||
            prototypeShape.d[TensorAxis::Channels] != m_maskChannels ||
            prototypeShape.d[TensorAxis::Height] != m_maskHeight ||
            prototypeShape.d[TensorAxis::Width] != m_maskWidth)
        {
            return Status::InvalidArgument;
        }

        const auto predictions = prediction.Host(imageIndex);
        const auto prototypes = prototype.Host(imageIndex);

        // 원소 수는 TensorBuffer::SetInfo에서 shape를 기준으로 계산한다.
        if (predictions.empty() ||
            prototypes.empty() ||
            predictions.size() != prediction.ElementsPerImage() ||
            prototypes.size() != prototype.ElementsPerImage())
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
        cv::Size workingSize;
        cv::Rect contentRect;
        const Status status = CalculateMaskRegion(sourceSize, workingSize, contentRect);

        if (status != Status::Ok)
        {
            return status;
        }

        if (mask.empty() ||
            mask.dims != 2 ||
            mask.type() != CV_32FC1 ||
            mask.cols != m_maskWidth ||
            mask.rows != m_maskHeight)
        {
            return Status::InvalidArgument;
        }

        try
        {
            cv::Mat working = mask;
            if (workingSize != mask.size())
            {
                cv::resize(mask, working, workingSize, 0.0, 0.0, cv::INTER_LINEAR);
            }

            // ROI는 픽셀을 복사하지 않고 작업 마스크의 일부를 참조한다.
            const cv::Mat content = working(contentRect);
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

    Status SegmentationTask::CalculateMaskRegion(
        cv::Size sourceSize,                    // 원본 이미지 크기
        cv::Size& workingSize,                  // 패딩 제거를 위해 사용할 중간 마스크 크기
        cv::Rect& contentRect) const noexcept   // 중간 마스크에서 패딩을 제외한 실제 이미지 영역
    {
        // 패딩 영역의 좌표를 정수 좌표로 만들기 위해 필요한 경우 객체별 중간 마스크를 확대(factor)한다.
        // 정수인 경우 그대로 사용하고 패딩 좌표가 소수점이라면 최대공약수를 구해 필요한 배율로 확대한다.

        if (m_maskWidth <= 0 ||
            m_maskHeight <= 0 ||
            m_targetWidth <= 0 ||
            m_targetHeight <= 0 ||
            m_maxPixels == 0)
        {
            return Status::ModelNotOpen;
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

        if (width * height > m_maxPixels)
        {
            return Status::ResourceExhausted;
        }

        int factor = 1;

        // 모델입력과 모델 출력 마스크가 정수 배율을 가질 때에만 계산
        if (m_targetWidth % m_maskWidth == 0 && m_targetHeight % m_maskHeight == 0)
        {
            // 가로 배율을 구하고 세로 배율과 같은지 확인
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

                // 전체 패딩과 시작 위치를 정수 좌표로 표현할 최소 확대 배율.
                int divisor = std::gcd(stride, horizontalPadding);
                divisor = std::gcd(divisor, verticalPadding);
                divisor = std::gcd(divisor, info.padLeft);
                divisor = std::gcd(divisor, info.padTop);

                // divisor : 모든 패딩 값을 정수로 나눌 수 있는 값
                factor = stride / divisor;
            }
        }

        // 패딩 영역이 정수로 떨어지기 위해 factor 만큼 크기를 키운 중간 마스크에 대한 크기 계산.
        const cv::Size calculatedSize(m_maskWidth * factor, m_maskHeight * factor);

        const double scale = (std::min)(
            static_cast<double>(calculatedSize.width) / sourceSize.width,
            static_cast<double>(calculatedSize.height) / sourceSize.height);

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

        // 패딩 영역을 제외한 실제 데이터 영역의 크기
        const int contentWidth = static_cast<int>(std::clamp(
            roundToEven(static_cast<double>(sourceSize.width) * scale),
            1.0,
            static_cast<double>(calculatedSize.width)));

        const int contentHeight = static_cast<int>(std::clamp(
            roundToEven(static_cast<double>(sourceSize.height) * scale),
            1.0,
            static_cast<double>(calculatedSize.height)));

        const cv::Rect calculatedRect(
            (calculatedSize.width - contentWidth) / 2,
            (calculatedSize.height - contentHeight) / 2,
            contentWidth,
            contentHeight);

        workingSize = calculatedSize;
        contentRect = calculatedRect;

        return Status::Ok;
    }

    Status SegmentationTask::PrepareGpuResources(int deviceId) noexcept
    {
        if (deviceId < 0)
        {
            return Status::InvalidArgument;
        }

        if (m_candidateCount == 0 ||
            m_maskWidth <= 0 ||
            m_maskHeight <= 0 ||
            m_targetWidth <= 0 ||
            m_targetHeight <= 0 ||
            m_maxPixels == 0)
        {
            return Status::ModelNotOpen;
        }

        constexpr std::size_t maxSize = (std::numeric_limits<std::size_t>::max)();

        const auto maskWidth = static_cast<std::size_t>(m_maskWidth);
        const auto maskHeight = static_cast<std::size_t>(m_maskHeight);
        const auto targetWidth = static_cast<std::size_t>(m_targetWidth);
        const auto targetHeight = static_cast<std::size_t>(m_targetHeight);

        // 바이트 수를 계산하기 전에 곱셈 오버플로우를 확인한다.
        if (maskWidth > maxSize / maskHeight ||
            targetWidth > maxSize / targetHeight ||
            m_candidateCount > maxSize / sizeof(std::int32_t))
        {
            return Status::UnsupportedModel;
        }

        const std::size_t maskPixels = maskWidth * maskHeight;
        const std::size_t targetPixels = targetWidth * targetHeight;

        if (maskPixels > maxSize / sizeof(float) || targetPixels > maxSize / sizeof(float))
        {
            return Status::UnsupportedModel;
        }

        try
        {
            // 모든 할당이 성공한 뒤에만 Task의 자원으로 등록한다.
            auto resources = std::make_unique<GpuResources>();

            if (!resources->candidates.Allocate(m_candidateCount * sizeof(std::int32_t), deviceId) ||
                !resources->candidateCount.Allocate(sizeof(std::int32_t), deviceId) ||
                !resources->mask.Allocate(maskPixels * sizeof(float), deviceId) ||
                !resources->expandedMask.Allocate(targetPixels * sizeof(float), deviceId))
            {
                return Status::ResourcePreparationFailed;
            }

            m_gpu = std::move(resources);

            return Status::Ok;
        }
        catch (const std::bad_alloc&)
        {
            return Status::OutOfMemory;
        }
        catch (...)
        {
            return Status::ResourcePreparationFailed;
        }
    }
}
