#pragma once

// The vector reductions reproduce the rounding order of a particular native
// Release build. Keep this guard even when the source is built outside CMake.
#if defined(FIXED_DOCK_PARALLEL_REFINE) && defined(__APPLE__) && defined(__aarch64__) && \
    defined(__clang__) && defined(__apple_build_version__) && __apple_build_version__ == 21000101 && \
    defined(NDEBUG) && !defined(__FAST_MATH__)
#define FIXED_DOCK_PARALLEL_NEON
#endif
