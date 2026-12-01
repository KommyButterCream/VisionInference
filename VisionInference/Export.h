#pragma once

#if defined(VISIONINFERENCE_EXPORTS)
#define VI_API __declspec(dllexport)
#else
#define VI_API __declspec(dllimport)
#endif
