#include "Buffers.h"

#include <cstdio> // for std::fprintf, stderr
#include <cstddef> // for std::size_t
#include <cstdint> // for std::uint64_t
#include <limits> // for std::numeric_limits
#include <string> // for std::string
#include <utility> // for std::move
#include <vector> // for std::vector

namespace VisionInference::Detail
{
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

        if (!CheckCuda(cudaStreamCreate(&stream), "cudaStreamCreate"))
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

    bool TensorBuffer::SetInfo(const char* name, const nvinfer1::Dims& shape, nvinfer1::DataType dataType)
    {
        if (m_elementCount != 0 ||
            m_device.Data() != nullptr ||
            !m_host.empty())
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

            // 현재는 고정된 양수 크기의 차원만 지원한다.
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
        m_elementCount = elementCount;
        m_byteSize = elementCount * sizeof(float);

        return true;
    }

    bool TensorBuffer::Allocate(int deviceId)
    {
        if (deviceId < 0 ||
            m_elementCount == 0 ||
            m_byteSize == 0 ||
            m_device.Data() != nullptr ||
            !m_host.empty())
        {
            return false;
        }

        // GPU 할당까지 성공하기 전에는 CPU 메모리를 멤버에 연결하지 않는다.
        std::vector<float> host(m_elementCount, 0.0f);

        if (!m_device.Allocate(m_byteSize, deviceId))
        {
            return false;
        }

        m_host.swap(host);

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

        std::vector<float>().swap(m_host);

        m_name.clear();
        m_shape = {};
        m_dataType = nvinfer1::DataType::kFLOAT;
        m_elementCount = 0;
        m_byteSize = 0;
    }
}
