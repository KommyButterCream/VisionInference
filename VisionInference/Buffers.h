#pragma once

#include <NvInferRuntime.h> // for nvinfer1::Dims, nvinfer1::DataType
#include <cuda_runtime_api.h> // for cudaError_t, cudaStream_t, cudaEvent_t

#include "VisionInferenceConfig.h"
#include "InferenceTypes.h"

#include <cstddef> // for std::size_t
#include <span> // for std::span
#include <string> // for std::string
#include <vector> // for std::vector

namespace VisionInference::Detail
{
    class CudaEvent final
    {
    public:
        CudaEvent() noexcept = default;
        ~CudaEvent() noexcept;

        CudaEvent(const CudaEvent&) = delete;
        CudaEvent& operator=(const CudaEvent&) = delete;

        CudaEvent(CudaEvent&&) = delete;
        CudaEvent& operator=(CudaEvent&&) = delete;

    public:
        [[nodiscard]] bool Create(int deviceId, bool enableTiming = true) noexcept;
        void Reset() noexcept;

        [[nodiscard]] bool Record(cudaStream_t stream) noexcept;

        // 소비 스트림에서 이후 작업이 이 이벤트의 완료를 기다리게 한다.
        [[nodiscard]] bool Wait(cudaStream_t consumer) const noexcept;

#if VI_ENABLE_GPU_TIMING
        // 시작 event인 this부터 end까지의 시간을 구한다.
        // 호출 전에 두 event가 기록된 GPU 작업의 완료를 보장해야 한다.
        [[nodiscard]] bool ElapsedMilliseconds(const CudaEvent& end, float& milliseconds) const noexcept;
#endif

    private:
        cudaEvent_t m_event = nullptr;
        int m_deviceId = -1;

        // 기록 전 event를 측정에 사용하는 실수를 막는다.
        bool m_recorded = false;
        bool m_timingEnabled = false;
    };

    [[nodiscard]] bool CheckCuda(cudaError_t status, const char* operation) noexcept;


    class DeviceBuffer final
    {
    public:
        DeviceBuffer() noexcept = default;
        ~DeviceBuffer() noexcept;

        DeviceBuffer(const DeviceBuffer&) = delete;
        DeviceBuffer& operator=(const DeviceBuffer&) = delete;

        DeviceBuffer(DeviceBuffer&&) = delete;
        DeviceBuffer& operator=(DeviceBuffer&&) = delete;

    public:
        // 비어 있는 버퍼에 최초 할당
        [[nodiscard]] bool Allocate(std::size_t byteSize, int deviceId) noexcept;

        // 필요한 용량이 이미 있으면 재사용, 부족하면 교체
        [[nodiscard]] bool EnsureCapacity(std::size_t requiredBytes, int deviceId) noexcept;

        void Reset() noexcept;

        [[nodiscard]] void* Data() noexcept
        {
            return m_data;
        }

        [[nodiscard]] const void* Data() const noexcept
        {
            return m_data;
        }

        [[nodiscard]] std::size_t SizeBytes() const noexcept
        {
            return m_byteSize;
        }

    private:
        void* m_data = nullptr;
        std::size_t m_byteSize = 0; // GPU에 실제 할당된 바이트 수
        int m_deviceId = -1;
    };

    class CudaStream final
    {
    public:
        CudaStream() noexcept = default;
        ~CudaStream() noexcept;

        CudaStream(const CudaStream&) = delete;
        CudaStream& operator=(const CudaStream&) = delete;

        CudaStream(CudaStream&&) = delete;
        CudaStream& operator=(CudaStream&&) = delete;

    public:
        [[nodiscard]] bool Create(int deviceId) noexcept;
        [[nodiscard]] bool Synchronize() const noexcept;
        void Reset() noexcept;
        [[nodiscard]] cudaStream_t Get() const noexcept
        {
            return m_stream;
        }

    private:
        cudaStream_t m_stream = nullptr;
        int m_deviceId = -1;
    };

    class TensorBuffer final
    {
    public:
        TensorBuffer() noexcept = default;
        ~TensorBuffer() noexcept;

        TensorBuffer(const TensorBuffer&) = delete;
        TensorBuffer& operator=(const TensorBuffer&) = delete;

        TensorBuffer(TensorBuffer&&) = delete;
        TensorBuffer& operator=(TensorBuffer&&) = delete;

    public:
        [[nodiscard]] bool SetInfo(
            const char* name,
            const nvinfer1::Dims& shape,
            nvinfer1::DataType dataType);

        [[nodiscard]] bool Allocate(
            int deviceId,
            HostMemoryMode hostMemoryMode = HostMemoryMode::Pageable,
            std::size_t maxBatchSize = 1);

        [[nodiscard]] bool SetBatchSize(std::size_t batchSize) noexcept;

        [[nodiscard]] std::size_t ElementsPerImage() const noexcept
        {
            return m_elementsPerImage;
        }

        [[nodiscard]] std::size_t CapacityBytes() const noexcept
        {
            return m_device.SizeBytes();
        }

        void Reset() noexcept;

        [[nodiscard]] const std::string& Name() const noexcept
        {
            return m_name;
        }

        [[nodiscard]] const nvinfer1::Dims& Shape() const noexcept
        {
            return m_shape;
        }

        [[nodiscard]] nvinfer1::DataType DataType() const noexcept
        {
            return m_dataType;
        }

        [[nodiscard]] std::size_t ElementCount() const noexcept
        {
            return m_elementCount;
        }

        [[nodiscard]] std::size_t SizeBytes() const noexcept
        {
            return m_byteSize;
        }

        [[nodiscard]] std::span<float> Host() noexcept
        {
            if (m_pinnedHost != nullptr)
            {
                return { m_pinnedHost, m_elementCount };
            }

            if (m_host.empty())
            {
                return {};
            }

            return { m_host.data(), m_elementCount };
        }

        [[nodiscard]] std::span<const float> Host() const noexcept
        {
            if (m_pinnedHost != nullptr)
            {
                return { m_pinnedHost, m_elementCount };
            }

            if (m_host.empty())
            {
                return {};
            }

            return { m_host.data(), m_elementCount };
        }

        // 현재 Batch에서 지정한 이미지 한 장의 Host 영역을 반환한다.
        [[nodiscard]] std::span<float> Host(std::size_t imageIndex) noexcept
        {
            auto host = Host();

            if (m_elementsPerImage == 0 || imageIndex >= host.size() / m_elementsPerImage)
            {
                return {};
            }

            const std::size_t offset = imageIndex * m_elementsPerImage;

            return host.subspan(offset, m_elementsPerImage);
        }

        // 현재 Batch에서 지정한 이미지 한 장의 Host 영역을 반환한다.
        [[nodiscard]] std::span<const float> Host(std::size_t imageIndex) const noexcept
        {
            auto host = Host();

            if (m_elementsPerImage == 0 || imageIndex >= host.size() / m_elementsPerImage)
            {
                return {};
            }

            const std::size_t offset = imageIndex * m_elementsPerImage;

            return host.subspan(offset, m_elementsPerImage);
        }

        [[nodiscard]] void* DeviceData() noexcept
        {
            return m_device.Data();
        }

        [[nodiscard]] const void* DeviceData() const noexcept
        {
            return m_device.Data();
        }

        // 현재 Batch에서 지정한 이미지의 GPU 시작 주소를 반환한다.
        [[nodiscard]] float* DeviceData(std::size_t imageIndex) noexcept
        {
            auto* device = static_cast<float*>(DeviceData());

            if (device == nullptr ||
                m_elementsPerImage == 0 ||
                imageIndex >= m_elementCount / m_elementsPerImage)
            {
                return nullptr;
            }

            const std::size_t offset = imageIndex * m_elementsPerImage;

            return device + offset;
        }

        // 현재 Batch에서 지정한 이미지의 GPU 시작 주소를 반환한다.
        [[nodiscard]] const float* DeviceData(std::size_t imageIndex) const noexcept
        {
            const auto* device = static_cast<const float*>(DeviceData());

            if (device == nullptr ||
                m_elementsPerImage == 0 ||
                imageIndex >= m_elementCount / m_elementsPerImage)
            {
                return nullptr;
            }

            const std::size_t offset = imageIndex * m_elementsPerImage;

            return device + offset;
        }

    private:
        std::string m_name;
        nvinfer1::Dims m_shape{}; // 현재 실행 크기이며 첫 번째 차원은 Batch 수량
        nvinfer1::DataType m_dataType = nvinfer1::DataType::kFLOAT;

        std::size_t m_elementsPerImage = 0; // 이미지 한 장에 해당하는 텐서 원소 수
        std::size_t m_elementCount = 0;     // 현재 Batch 전체의 원소 수
        std::size_t m_byteSize = 0;         // 현재 Batch의 실제 복사 크기(바이트)

        std::vector<float> m_host; // Pageable 모드의 최대 Batch 저장 공간
        float* m_pinnedHost = nullptr; // Pinned 모드에서만 사용하는 Host 주소

        DeviceBuffer m_device; // 최대 Batch를 담는 연속된 GPU 메모리
    };
}
