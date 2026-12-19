#pragma once

// GPU 구간 시간 측정: 0 = 사용 안 함, 1 = 사용
#define VI_ENABLE_GPU_TIMING 1

#if VI_ENABLE_GPU_TIMING != 0 && VI_ENABLE_GPU_TIMING != 1
#error VI_ENABLE_GPU_TIMING must be 0 or 1
#endif
