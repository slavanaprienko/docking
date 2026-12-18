#pragma once

#ifdef _WIN32
#define FD_RIGID_API extern "C" __declspec(dllexport)
#else
#define FD_RIGID_API extern "C" __attribute__((visibility("default")))
#endif
