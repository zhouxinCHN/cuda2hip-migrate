// Parse support for hipify-clang, forced into every translation unit.
//
// hipify-clang re-parses its own output to collect statistics. That re-parse
// runs in HIP mode, where the CUDA umbrella header a sample used for its
// host-side declarations becomes <hip/hip_runtime.h> and no longer provides
// what the CUDA build provided. CUDA 12.9's <crt/common_functions.h> — pulled
// in by <cuda_runtime.h> — includes <stdio.h>, so a sample may call printf()
// without including it and still build. In the re-parse that declaration is
// gone and clang reports "no matching function for call to 'printf'"; the
// sample then fails at the HIPIFY stage even though every mapping completed.
//
// This header restores exactly that: the libc declarations CUDA's own umbrella
// header supplied. It is a declaration source only. It cannot introduce a
// CUDA call site, so it cannot change the translated output, and the build
// never sees it (hipcc compiles the original include chain).
//
// Extend this file only with a recorded re-parse failure and a test.

#ifndef ROCM10_COMPAT_PARSE_SUPPORT_H_
#define ROCM10_COMPAT_PARSE_SUPPORT_H_

#include <stdio.h>

#endif  // ROCM10_COMPAT_PARSE_SUPPORT_H_
