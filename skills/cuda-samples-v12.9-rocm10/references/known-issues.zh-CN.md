# 已知问题与候选适配

> 英文版 [known-issues.md](known-issues.md) 为准;修改时两份必须同步。

下列条目是在 ROCm 10.0.0 / `gfx1201`(HIP 7.15、clang 23、CUDA 12.9 头文件)上测得的事实。下面的**候选规则**曾做过原型并测量,但**本仓库没有实现**,它们所能解锁的样例也没有 spec。要实现其中之一,请遵循 `docs/handoff.md` 第 4 节和 `SKILL.md` 的"记录修复"一节。这些测量没有重新运行,也不是支持声明。

部分候选项也已在本地构建的 HIPIFY 中修复(见 `docs/handoff.md` 第 10 节):cuBLAS/hipSPARSE/hipSOLVER 的 include、hipHostMalloc 参数个数和 `builtin_types.h` 这几条,使用该 HIPIFY 时不需要规则。

## 条目模板

```text
### <标题>
状态:       候选规则 | 无路径 | spec 层面
特征:       确切的报错文本 / 退出状态
复现:       最小的 CUDA 构造
分析:       HIP/ROCm 做了什么、为什么
机制:       overlay | 重定向 | 规则 | spec 能力 | 无
文件/测试:  路径
验证:       命令
前提:       修复所依赖的硬件/ROCm 事实
```

## 候选规则(未实现)

### HIP-PROFILER-ROCTX-001
- 样例:`matrixMul`、`asyncAPI`(无 spec)。
- 特征:运行在 `hipProfilerStart()` 处以 HIP 错误 `801`(`hipErrorNotSupported`)停止。
- 分析:`hipProfilerStart/Stop` 是 `HIP_DEPRECATED` 桩(`hip_4.2` ABI),在 ROCm 10.0.0 上无条件返回 801,即使挂着 `rocprofv3` 也一样。用一个返回成功的垫片替换后,两个样例都通过自检,说明 801 是唯一的阻塞点。
- 有效的机制:把零参数的 `hipProfilerStart()/Stop()` 改写为 `rocm10_compat::hipProfilerStart/Stop`,后者是包装 `roctxProfilerResume(0)` / `roctxProfilerPause(0)` 的 overlay 头文件(与 `cudaProfilerStart/Stop` 同样的进程级暂停/恢复契约;没有工具挂接时都返回 0)。在 HIP 运行时 include 之后加入 `#include "rocm10_compat/hip_profiler.h"`。带参数的调用、成员/限定调用、`hipProfilerStartExt`、注释和字符串都不动。
- 链接:`librocprofiler-sdk-roctx`(`libROCTX64.so` **不**导出 `roctxProfilerResume/Pause`;`-lroctx64` 会出现未定义引用)。相关样例在 `spec.libraries` 中声明 `rocprofiler-sdk-roctx`。
- 被否决:空操作桩——关闭 instrumentation 后自检依然通过,所以它会在什么都没测量的情况下报告 PASS。

### HIP-WARP-VOTE-MASK-001
- 样例:`simpleVoteIntrinsics`。
- 特征:`static assertion failed ... The mask must be a 64-bit integer`。
- 分析:HIP 的 `__any_sync/__all_sync/__ballot_sync` 模板要求 mask 的*类型*是 64 位(同一个头文件服务 wave32 和 wave64);CUDA 的是 32 位。
- 机制:把调用实参(不是声明)强制转换为 `unsigned long long`。
- 前提:32 线程 wavefront。`gfx1201` 报告 `warpSize == 32`;HIP 会自行截断 mask(`__hip_adjust_mask_for_wave32`)。在 64 线程的 CDNA(`gfx9xx`)上,同样的值会漏掉 32–63 号线程,运行时检查会拒绝——需要另一种改写。`-DNDEBUG` 去不掉 `static_assert`。

### HIP-GRID-CONSTANT-001
- 样例:`LargeKernelParameter`。
- 特征:`error: unknown type name '__grid_constant__'`。
- 分析:HIP 没有这个限定符;kernel 参数在 kernarg 段中本来就是只读的。
- 机制:从 kernel 参数中删除该限定符记号。

### HIP-CUDART-CB-001
- 样例:`simpleCudaGraphs`(命中 1 次)、`simpleCallback`(命中 2 次;还需要 `build.all_device_architectures`)。
- 特征:HIPIFY 留下 `CUDART_CB`,HIP 没有对应物。
- 机制:删除单独的 `CUDART_CB` 记号(Linux 上 CUDA 宏展开为空)。保留带前缀的标识符和限定名。

### HIP-BUILTIN-TYPES-001
- 样例:`vectorAddDrv`(还需要 `build.module_objects`)。
- 特征:HIPIFY 留下 `#include <builtin_types.h>`;这是 CUDA 专用头文件。
- 机制:改写为 `#include <hip/hip_vector_types.h>`。

### HIP-CUBLAS-INCLUDE-001
- 特征:找不到 `hipblas.h`;ROCm 把它安装为 `hipblas/hipblas.h`。
- 机制:把 `#include <hipblas.h>`(及带引号形式)改写为 `hipblas/hipblas.h`。会报告 `hipblas` 库需求。
- 相关的未完成工作(未实现):hipsolver 和 hipsparse 的同类规则,以及 overlay 中针对 `hipblasStatus_t`、`hipsparseStatus_t`、`hiprandStatus_t` 的 `rocm10GetErrorName` 重载。

### HIP-HOSTMALLOC-ARITY-001
- 特征:HIPIFY 在四参数的 `hipHostMalloc` 中生成多余的 `0`。
- 机制:删除多余的 `0`;其他参数个数不动。

## 无路径(能力缺口,不是映射缺口)

| 样例 | 特征 | 原因 |
|---|---|---|
| `cdpSimplePrint` | `error: device-side kernel call/launch is not supported`(即使加了 `-fgpu-rdc`,即 `build.separable_compilation`) | HIP 没有设备端启动 |
| `simpleAssert` | 打印断言信息,随后 `HSA_STATUS_ERROR_EXCEPTION`、SIGABRT(-6) | HIP 直接中止进程,不返回 `hipErrorAssert` |
| `simpleAttributes` | `use of undeclared identifier 'cudaLimitPersistingL2CacheSize'` / `'cudaCtxResetPersistingL2Cache'` | HIP 有 access-policy window,但没有 persisting-L2 的上限/重置(设备报告 8 MB) |
| `deviceQueryDrv` | hipify:`'CU_DEVICE_ATTRIBUTE_..._LAYERED_LAYERS' is unsupported in 'HIP'`,随后 C1 报错 | 层数属性只存在于 `hipDeviceProp_t`;`hipDeviceGetAttribute` 返回 0 |

## 被样例自身的设备限制阻塞(需要策略决策)

两者都需要*样例级*源码修改,而不使用补丁文件的规则在没有对机制的明确决策之前不允许这样做。

| 样例 | 特征 | 原因 |
|---|---|---|
| `convolutionFFT2D` | 纹理的 `sizeInBytes` 超过其分配后进程退出码 -11(SIGSEGV) | 纹理描述符描述的线性纹理大于其缓冲区;HIP 直接崩溃而不返回错误(HIPIFY 还需要 `libcufft-dev-12-9` 头文件) |
| `NV12toBGRandResize` | pitch2D 的 `hipCreateTextureObject` 返回 1 | `pitchInBytes` 不是 `texturePitchAlignment = 256` 的倍数;`maxTexture2DLinear` 高度 `16384` 也被超出;这些值是为 CUDA 设备硬编码的(需要一个 pitch 对齐常量和 `-batch=5`) |

## 花了不少时间才弄清的环境事实

- `primary_gfx_architecture()` 保留 `rocminfo` 的设备顺序:独立显卡 `gfx1201` 排在集成显卡(`gfx1036`)之前。
- 目标机器上的 CUDA 12.9 根目录是 `/usr/local/cuda-12.9`;假设其他路径的测试在那里跑不起来。
- `simpleOccupancy`:`-fwrapv`(见 `SKILL.md`)。`cudaOpenMP`:`-fopenmp`(ROCm 的 clang 自带 `omp.h` 和 `libgomp`)。`simpleMPI`:OpenMPI 4.1.6、`mpicxx`、`mpirun -np 2`。
- `inlinePTX` 只有靠 `HIP-PTX-INTRINSIC-001` 才能转换;其他任何 PTX 都会在 C1 停止。
