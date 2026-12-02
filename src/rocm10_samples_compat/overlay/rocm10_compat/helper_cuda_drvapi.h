// ROCm 10 compatibility overlay for CUDA Samples v12.9 Common/helper_cuda_drvapi.h
//
// Routed in before HIPIFY by PRE-HIPIFY-INCLUDE-REDIRECT, for the same reason as
// helper_cuda.h: HIPIFY maps the include away and the helper definitions the
// sample calls disappear with it.
//
// Surface provided here, measured against vectorAddDrv (the first sample that
// includes this header) and deviceQueryDrv (the first sample that reads device
// attributes through it):
//   checkCudaErrors (driver-API status codes)
//   gpuDeviceInitDRV / gpuGetMaxGflopsDeviceIdDRV / findCudaDeviceDRV
//   getCudaAttribute / _ConvertSMVer2CoresDRV
//   findFatbinPath
//
// Everything is written against the HIP driver API directly: HIPIFY rewrites the
// sample's own cu* calls to hip* calls, so the helper bodies must be the HIP
// equivalent rather than a CUDA shim. The upstream file wraps its device
// selection in `#ifdef __cuda_cuda_h__`; here the split is __HIPCC__ instead,
// which is the same branch structure helper_cuda.h uses.
//
// Not provided: ftoi(), findIntegratedGPUDrv() and the architecture-name
// helpers. No migrated sample calls them yet, and a sample that does must fail
// at C1 with a missing-symbol error rather than be silently mis-adapted. Extend
// this file only with a test and evidence.

#ifndef ROCM10_COMPAT_HELPER_CUDA_DRVAPI_H_
#define ROCM10_COMPAT_HELPER_CUDA_DRVAPI_H_

// Host-only, CUDA-free: resolves from the pinned checkout's Common directory,
// and upstream includes it from here as well.
#include <helper_string.h>

#include <fstream>
#include <sstream>
#include <string>

#if defined(__HIPCC__)

#include <hip/hip_runtime.h>

#include <cstdio>
#include <cstdlib>

// Upstream guards its macro with #ifndef checkCudaErrors so that including both
// helper headers stays legal; keep the same guard.
#ifndef checkCudaErrors
#define checkCudaErrors(err) rocm10DrvCheckCudaErrors((err), __FILE__, __LINE__)
#endif

inline void rocm10DrvCheckCudaErrors(hipError_t err, const char *file,
                                     int line) {
  if (err != hipSuccess) {
    fprintf(stderr,
            "checkCudaErrors() Driver API error = %04d \"%s\" from file <%s>, "
            "line %i.\n",
            static_cast<int>(err), hipGetErrorString(err), file, line);
    exit(EXIT_FAILURE);
  }
}

// Upstream wraps cuDeviceGetAttribute in a template so the attribute can be
// read into any integral type; the HIP driver API takes an int*.
template <class T>
inline void getCudaAttribute(T *attribute, hipDeviceAttribute_t device_attribute,
                             int device) {
  int value = 0;
  checkCudaErrors(hipDeviceGetAttribute(&value, device_attribute, device));
  *attribute = static_cast<T>(value);
}

// Upstream picks the device with the highest SM count x cores x clock. The same
// computation is repeated here against the HIP driver API, because the CUDA
// helper would have to be rewritten anyway and a silent substitute (always
// device 0) would change which device the sample runs on.
inline int rocm10DrvSMVer2Cores(int major, int minor) {
  typedef struct {
    int SM;
    int Cores;
  } sSMtoCores;

  sSMtoCores nGpuArchCoresPerSM[] = {
      {0x30, 192}, {0x32, 192}, {0x35, 192}, {0x37, 192}, {0x50, 128},
      {0x52, 128}, {0x53, 128}, {0x60, 64},  {0x61, 128}, {0x62, 128},
      {0x70, 64},  {0x72, 64},  {0x75, 64},  {0x80, 64},  {0x86, 128},
      {0x87, 128}, {0x89, 128}, {0x90, 128}, {0xa0, 128}, {0xa1, 128},
      {0xc0, 128}, {-1, -1}};

  int index = 0;
  while (nGpuArchCoresPerSM[index].SM != -1) {
    if (nGpuArchCoresPerSM[index].SM == ((major << 4) + minor)) {
      return nGpuArchCoresPerSM[index].Cores;
    }
    index++;
  }

  // Same fallback as upstream, including the previous entry's value.
  return nGpuArchCoresPerSM[index - 1 < 0 ? 0 : index - 1].Cores;
}

// The name the samples call. Upstream exposes the same table under this
// spelling; keeping the name means the sample source is unchanged.
inline int _ConvertSMVer2CoresDRV(int major, int minor) {
  return rocm10DrvSMVer2Cores(major, minor);
}

// General GPU device initialisation; honours -device=N / --device=N.
inline int gpuDeviceInitDRV(int argc, const char **argv) {
  int cuDevice = 0;
  int deviceCount = 0;
  checkCudaErrors(hipInit(0));
  checkCudaErrors(hipGetDeviceCount(&deviceCount));

  if (deviceCount == 0) {
    fprintf(stderr, "cudaDeviceInit error: no devices supporting HIP\n");
    exit(EXIT_FAILURE);
  }

  int dev = getCmdLineArgumentInt(argc, argv, "device=");

  if (dev < 0) {
    dev = 0;
  }

  if (dev > deviceCount - 1) {
    fprintf(stderr, "\n");
    fprintf(stderr, ">> %d HIP capable GPU device(s) detected. <<\n",
            deviceCount);
    fprintf(stderr,
            ">> cudaDeviceInit (-device=%d) is not a valid GPU device. <<\n",
            dev);
    fprintf(stderr, "\n");
    return -dev;
  }

  checkCudaErrors(hipDeviceGet(&cuDevice, dev));
  char name[100];
  checkCudaErrors(hipDeviceGetName(name, 100, cuDevice));

  int computeMode = 0;
  getCudaAttribute<int>(&computeMode, hipDeviceAttributeComputeMode, dev);

  if (computeMode == hipComputeModeProhibited) {
    fprintf(stderr,
            "Error: device is running in <hipComputeModeProhibited>, no "
            "threads can use this device.\n");
    return -1;
  }

  if (checkCmdLineFlag(argc, argv, "quiet") == false) {
    printf("gpuDeviceInitDRV() Using HIP Device [%d]: %s\n", dev, name);
  }

  return dev;
}

// Returns the device with the highest SM count x cores x clock product.
inline int gpuGetMaxGflopsDeviceIdDRV() {
  int current_device = 0;
  int max_perf_device = 0;
  int device_count = 0;
  int sm_per_multiproc = 0;
  unsigned long long max_compute_perf = 0;
  int major = 0;
  int minor = 0;
  int multiProcessorCount = 0;
  int clockRate = 0;
  int devices_prohibited = 0;

  hipInit(0);
  checkCudaErrors(hipGetDeviceCount(&device_count));

  if (device_count == 0) {
    fprintf(stderr,
            "gpuGetMaxGflopsDeviceIdDRV error: no devices supporting HIP\n");
    exit(EXIT_FAILURE);
  }

  while (current_device < device_count) {
    checkCudaErrors(hipDeviceGetAttribute(
        &multiProcessorCount, hipDeviceAttributeMultiprocessorCount,
        current_device));
    // clockRate can be unsupported on some ROCm targets; upstream treats a
    // failed query as fatal, so treat only hipErrorInvalidValue as "unknown"
    // and keep the comparison meaningful with a rate of 1.
    if (hipDeviceGetAttribute(&clockRate, hipDeviceAttributeClockRate,
                              current_device) != hipSuccess) {
      clockRate = 1;
    }
    checkCudaErrors(hipDeviceGetAttribute(
        &major, hipDeviceAttributeComputeCapabilityMajor, current_device));
    checkCudaErrors(hipDeviceGetAttribute(
        &minor, hipDeviceAttributeComputeCapabilityMinor, current_device));

    int computeMode = 0;
    getCudaAttribute<int>(&computeMode, hipDeviceAttributeComputeMode,
                          current_device);

    if (computeMode != hipComputeModeProhibited) {
      if (major == 9999 && minor == 9999) {
        sm_per_multiproc = 1;
      } else {
        sm_per_multiproc = rocm10DrvSMVer2Cores(major, minor);
      }

      unsigned long long compute_perf =
          (unsigned long long)multiProcessorCount * sm_per_multiproc * clockRate;

      if (compute_perf > max_compute_perf) {
        max_compute_perf = compute_perf;
        max_perf_device = current_device;
      }
    } else {
      devices_prohibited++;
    }

    ++current_device;
  }

  if (devices_prohibited == device_count) {
    fprintf(stderr,
            "gpuGetMaxGflopsDeviceIdDRV error: all devices have compute mode "
            "prohibited.\n");
    exit(EXIT_FAILURE);
  }

  return max_perf_device;
}

// Returns the selected device handle. hipDevice_t is an int typedef, so the
// declaration is identical in both branches.
inline int findCudaDeviceDRV(int argc, const char **argv) {
  int cuDevice = 0;
  int devID = 0;

  if (checkCmdLineFlag(argc, argv, "device")) {
    devID = gpuDeviceInitDRV(argc, argv);

    if (devID < 0) {
      printf("exiting...\n");
      exit(EXIT_SUCCESS);
    }
  } else {
    char name[100];
    devID = gpuGetMaxGflopsDeviceIdDRV();
    checkCudaErrors(hipDeviceGet(&cuDevice, devID));
    hipDeviceGetName(name, 100, cuDevice);
    printf("> Using HIP Device [%d]: %s\n", devID, name);
  }

  checkCudaErrors(hipDeviceGet(&cuDevice, devID));

  return cuDevice;
}

// Locates the module file and streams it into ostrm. Pure host code; identical
// to upstream apart from the wording of the diagnostics.
inline bool findFatbinPath(const char *module_file, std::string &module_path,
                           char **argv, std::ostringstream &ostrm) {
  char *actual_path = sdkFindFilePath(module_file, argv[0]);

  if (actual_path) {
    module_path = actual_path;
  } else {
    printf("> findModulePath file not found: <%s> \n", module_file);
    return false;
  }

  if (module_path.empty()) {
    printf("> findModulePath could not find file: <%s> \n", module_file);
    return false;
  }

  printf("> findModulePath found file at <%s>\n", module_path.c_str());
  if (module_path.rfind("fatbin") != std::string::npos) {
    std::ifstream fileIn(module_path.c_str(), std::ios::binary);
    ostrm << fileIn.rdbuf();
    fileIn.close();
  }
  return true;
}

#else  // hipify-clang parse: declare the surface only, compile nothing

// A template declaration accepts whatever status type the re-parse sees.
template <typename T>
inline void rocm10DrvCheckCudaErrors(T err, const char *file, int line);

#ifndef checkCudaErrors
#define checkCudaErrors(err) rocm10DrvCheckCudaErrors((err), __FILE__, __LINE__)
#endif

// The attribute enum is `CUdevice_attribute` in the CUDA parse and
// `hipDeviceAttribute_t` in the re-parse of the translated output; both convert
// implicitly to the underlying integer type, so one declaration covers both.
template <class T>
inline void getCudaAttribute(T *attribute, int device_attribute, int device);

inline int _ConvertSMVer2CoresDRV(int major, int minor);

// hipDevice_t / CUdevice are both `int`, so these declarations work in the CUDA
// parse and in the re-parse of the translated output.
inline int gpuDeviceInitDRV(int argc, const char **argv);
inline int gpuGetMaxGflopsDeviceIdDRV();
inline int findCudaDeviceDRV(int argc, const char **argv);
inline bool findFatbinPath(const char *module_file, std::string &module_path,
                           char **argv, std::ostringstream &ostrm);

#endif  // __HIPCC__

#endif  // ROCM10_COMPAT_HELPER_CUDA_DRVAPI_H_
