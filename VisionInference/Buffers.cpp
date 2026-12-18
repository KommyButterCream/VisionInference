#include "Buffers.h"

#include <cstdio> // for std::fprintf, stderr
#include <cstddef> // for std::size_t
#include <cstdint> // for std::int64_t, std::uint64_t
#include <limits> // for std::numeric_limits
#include <string> // for std::string
#include <utility> // for std::move, std::swap
#include <vector> // for std::vector
#include <algorithm> // for std::fill_n

namespace VisionInference::Detail
{
    CudaEvent::~CudaEvent() noexcept
    {
        Reset();
    }

    bool CudaEvent::Create(int deviceId, bool enableTiming) noexcept
    {
        // 기존 event를 암묵적으로 교체하지 않는다.
        if (m_event != nullptr || deviceId < 0)
        {
            return false;
        }

        if (!CheckCuda(
            cudaSetDevice(deviceId),
            "cudaSetDevice during event creation"))
        {
            return false;
        }

        cudaEvent_t event = nullptr;

        const unsigned int flags = enableTiming ? cudaEventDefault : cudaEventDisableTiming;
        if (!CheckCuda(cudaEventCreateWithFlags(&event, flags), "cudaEventCreateWithFlags"))
        {
            return false;
        }

        m_event = event;
        m_timingEnabled = enableTiming;
        m_deviceId = deviceId;
        m_recorded = false;

        return true;
    }

    void CudaEvent::Reset() noexcept
    {
        if (m_event == nullptr)
        {
            return;
        }

        if (!CheckCuda(
            cudaSetDevice(m_deviceId),
            "cudaSetDevice during event reset"))
        {
            return;
        }

        static_cast<void>(CheckCuda(cudaEventDestroy(m_event), "cudaEventDestroy"));

        m_event = nullptr;
        m_timingEnabled = false;
        m_deviceId = -1;
        m_recorded = false;
    }

    bool CudaEvent::Record(cudaStream_t stream) noexcept
    {
        // 이번 기록이 실패하면 이전 기록을 유효한 값으로 사용하지 않는다.
        m_recorded = false;

        if (m_event == nullptr || stream == nullptr)
        {
            return false;
        }

        if (!CheckCuda(
            cudaSetDevice(m_deviceId),
            "cudaSetDevice during event record"))
        {
            return false;
        }

        if (!CheckCuda(
            cudaEventRecord(m_event, stream),
            "cudaEventRecord"))
        {
            return false;
        }

        m_recorded = true;

        return true;
    }

    bool CudaEvent::Wait(cudaStream_t consumer) const noexcept
    {
        // Consumer Stream에 앞으로 등록되는 작업은 해당 Event가 완료된 이후에 실행하도록 예약

        if (!m_recorded || m_event == nullptr || consumer == nullptr)
        {
            return false;
        }

        if (!CheckCuda(cudaSetDevice(m_deviceId), "cudaSetDevice during event wait"))
        {
            return false;
        }
        
        return CheckCuda(cudaStreamWaitEvent(consumer, m_event, 0), "cudaStreamWaitEvent");
    }

#if VI_ENABLE_GPU_TIMING
    bool CudaEvent::ElapsedMilliseconds(const CudaEvent& end, float& milliseconds) const noexcept
    {
        // 실패한 경우 이전 측정값이 남지 않도록 한다.
        milliseconds = 0.0f;

        if (!m_timingEnabled || !end.m_timingEnabled ||
            m_event == nullptr ||
            end.m_event == nullptr ||
            !m_recorded ||
            !end.m_recorded ||
            m_deviceId != end.m_deviceId)
        {
            return false;
        }

        if (!CheckCuda(
            cudaSetDevice(m_deviceId),
            "cudaSetDevice during event elapsed time"))
        {
            return false;
        }

        float elapsed = 0.0f;

        // 호출 전에 해당 stream의 GPU 작업 완료를 보장해야 한다.
        if (!CheckCuda(
            cudaEventElapsedTime(&elapsed, m_event, end.m_event),
            "cudaEventElapsedTime"))
        {
            return false;
        }

        milliseconds = elapsed;

        return true;
    }

#endif

    bool CheckCuda(cudaError_t status, const char* operation) noexcept
    {
        if (status == cudaSuccess)
        {
            return true;
        }

        std::fprintf(
            stderr,
            "[VisionInference] %s failed: %s\n",
            operation != nullptr ? operation : "CUDA operation",
            cudaGetErrorString(status));

        return false;
    }

    DeviceBuffer::~DeviceBuffer() noexcept
    {
        Reset();
    }

    bool DeviceBuffer::Allocate(std::size_t byteSize, int deviceId) noexcept
    {
        // 기존 메모리를 암묵적으로 교체하지 않는다.
        if (m_data != nullptr || byteSize == 0 || deviceId < 0)
        {
            return false;
        }

        if (!CheckCuda(cudaSetDevice(deviceId), "cudaSetDevice"))
        {
            return false;
        }

        void* data = nullptr;

        if (!CheckCuda(cudaMalloc(&data, byteSize), "cudaMalloc"))
        {
            return false;
        }

        // 할당이 성공한 뒤 소유 정보를 확정한다.
        m_data = data;
        m_byteSize = byteSize;
        m_deviceId = deviceId;

        return true;
    }

    bool DeviceBuffer::EnsureCapacity(std::size_t requiredBytes, int deviceId) noexcept
    {
        if (requiredBytes == 0 || deviceId < 0)
        {
            return false;
        }

        if (m_data != nullptr)
        {
            if (m_deviceId != deviceId)
            {
                return false;
            }

            if (m_byteSize >= requiredBytes)
            {
                return true;
            }
        }

        DeviceBuffer replacement;

        if (!replacement.Allocate(requiredBytes, deviceId))
        {
            return false;
        }

        std::swap(m_data, replacement.m_data);
        std::swap(m_byteSize, replacement.m_byteSize);
        std::swap(m_deviceId, replacement.m_deviceId);

        return true;
    }

    void DeviceBuffer::Reset() noexcept
    {
        if (m_data == nullptr)
        {
            return;
        }

        if (!CheckCuda(cudaSetDevice(m_deviceId), "cudaSetDevice during buffer reset"))
        {
            return;
        }

        static_cast<void>(CheckCuda(cudaFree(m_data), "cudaFree"));

        m_data = nullptr;
        m_byteSize = 0;
        m_deviceId = -1;
    }

    CudaStream::~CudaStream() noexcept
    {
        Reset();
    }

    bool CudaStream::Create(int deviceId) noexcept
    {
        if (m_stream != nullptr || deviceId < 0)
        {
            return false;
        }

        if (!CheckCuda(cudaSetDevice(deviceId), "cudaSetDevice"))
        {
            return false;
        }

        cudaStream_t stream = nullptr;

        if (!CheckCuda(
            cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
            "cudaStreamCreateWithFlags"))
        {
            return false;
        }

        m_stream = stream;
        m_deviceId = deviceId;

        return true;
    }

    bool CudaStream::Synchronize() const noexcept
    {
        // 생성 전이나 정리 후에는 기다릴 작업이 없다.
        if (m_stream == nullptr)
        {
            return true;
        }

        if (!CheckCuda(cudaSetDevice(m_deviceId), "cudaSetDevice during synchronization"))
        {
            return false;
        }

        return CheckCuda(cudaStreamSynchronize(m_stream), "cudaStreamSynchronize");
    }

    void CudaStream::Reset() noexcept
    {
        if (m_stream == nullptr)
        {
            return;
        }

        if (!CheckCuda(cudaSetDevice(m_deviceId), "cudaSetDevice during stream reset"))
        {
            return;
        }

        static_cast<void>(CheckCuda(cudaStreamDestroy(m_stream), "cudaStreamDestroy"));

        m_stream = nullptr;
        m_deviceId = -1;
    }

    TensorBuffer::~TensorBuffer() noexcept
    {
        Reset();
    }

    bool TensorBuffer::SetInfo(const char* name, const nvinfer1::Dims& shape, nvinfer1::DataType dataType)
    {
        if (m_elementCount != 0 ||
            m_device.Data() != nullptr ||
            !m_host.empty() ||
            m_pinnedHost != nullptr)
        {
            return false;
        }

        if (name == nullptr ||
            name[0] == '\0' ||
            dataType != nvinfer1::DataType::kFLOAT ||
            shape.nbDims <= 0 ||
            shape.nbDims > nvinfer1::Dims::MAX_DIMS)
        {
            return false;
        }

        constexpr std::size_t maxSize = (std::numeric_limits<std::size_t>::max)();

        std::size_t elementCount = 1;

        for (int index = 0; index < shape.nbDims; ++index)
        {
            const auto dimension = shape.d[index];

            // Context에서 확정한 양수 차원만 받는다.
            if (dimension <= 0)
            {
                return false;
            }

            // 곱하기 전에 확인해 원소 수 계산의 오버플로를 막는다.
            if (static_cast<std::uint64_t>(dimension) > maxSize / elementCount)
            {
                return false;
            }

            elementCount *= static_cast<std::size_t>(dimension);
        }

        if (elementCount > maxSize / sizeof(float))
        {
            return false;
        }

        // 이름 복사에 실패해도 멤버가 부분적으로 설정되지 않게 한다.
        std::string preparedName(name);

        m_name = std::move(preparedName);
        m_shape = shape;
        m_dataType = dataType;
        m_elementsPerImage = elementCount / static_cast<std::size_t>(shape.d[0]);
        m_elementCount = elementCount;
        m_byteSize = elementCount * sizeof(float);

        return true;
    }

    bool TensorBuffer::Allocate(
        int deviceId,
        HostMemoryMode hostMemoryMode,
        std::size_t maxBatchSize)
    {
        if (deviceId < 0 ||
            maxBatchSize == 0 ||
            m_elementsPerImage == 0 ||
            m_byteSize == 0 ||
            m_device.Data() != nullptr ||
            !m_host.empty() ||
            m_pinnedHost != nullptr)
        {
            return false;
        }

        if (hostMemoryMode != HostMemoryMode::Pageable &&
            hostMemoryMode != HostMemoryMode::Pinned)
        {
            return false;
        }

        constexpr auto maxSize = (std::numeric_limits<std::size_t>::max)();

        if (maxBatchSize > maxSize / sizeof(float) / m_elementsPerImage)
        {
            return false;
        }

        const auto capacityElements = maxBatchSize * m_elementsPerImage;
        if (capacityElements < m_elementCount)
        {
            return false;
        }

        const auto capacityBytes = capacityElements * sizeof(float);

        if (hostMemoryMode == HostMemoryMode::Pageable)
        {
            // GPU 할당까지 성공하기 전에는 CPU 메모리를 멤버에 연결하지 않는다.
            std::vector<float> host(capacityElements, 0.0f);

            if (!m_device.Allocate(capacityBytes, deviceId))
            {
                return false;
            }

            m_host.swap(host);

            return true;
        }
        else
        {
            if (!m_device.Allocate(capacityBytes, deviceId))
            {
                return false;
            }

            void* host = nullptr;

            if (!CheckCuda(
                cudaMallocHost(&host, capacityBytes),
                "cudaMallocHost"))
            {
                // host 할당에 실패하면 먼저 확보한 GPU 메모리도 정리한다.
                m_device.Reset();
                return false;
            }

            m_pinnedHost = static_cast<float*>(host);

            std::fill_n(m_pinnedHost, capacityElements, 0.0f);

            return true;
        }
    }

    bool TensorBuffer::SetBatchSize(std::size_t batchSize) noexcept
    {
        // 할당 용량을 먼저 확인하면 이후 두 곱셈도 범위를 넘지 않는다.
        if (batchSize == 0 || m_elementsPerImage == 0 ||
            (m_host.empty() && !m_pinnedHost) ||
            batchSize > CapacityBytes() / sizeof(float) / m_elementsPerImage)
        {
            return false;
        }

        m_shape.d[0] = static_cast<std::int64_t>(batchSize);
        m_elementCount = batchSize * m_elementsPerImage;
        m_byteSize = m_elementCount * sizeof(float);
        return true;
    }

    void TensorBuffer::Reset() noexcept
    {
        // 호출자는 이 버퍼를 사용하는 GPU 작업의 완료를 보장해야 한다.
        m_device.Reset();

        // GPU 선택 실패로 소유권이 남았다면 나머지 상태도 보존한다.
        if (m_device.Data() != nullptr)
        {
            return;
        }

        if (m_pinnedHost != nullptr)
        {
            if (!CheckCuda(
                cudaFreeHost(m_pinnedHost),
                "cudaFreeHost"))
            {
                // 해제 실패 시 포인터와 텐서 정보를 보존한다.
                return;
            }

            m_pinnedHost = nullptr;
        }

        std::vector<float>().swap(m_host);

        m_name.clear();
        m_shape = {};
        m_dataType = nvinfer1::DataType::kFLOAT;
        m_elementsPerImage = 0;
        m_elementCount = 0;
        m_byteSize = 0;
    }
}
