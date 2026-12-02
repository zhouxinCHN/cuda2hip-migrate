---
name: cuda-samples-v12.9-rocm10-zh
description: cuda-samples-v12.9-rocm10 的中文对照版。在 ROCm 10.0.0 上适配、运行、审查 CUDA Samples v12.9 时使用:命令、新适配问题如何选择机制、如何记录修复、hipify-clang 环境陷阱、失败特征、支持边界。
---

# CUDA Samples v12.9 在 ROCm 10.0.0 上的适配

> 英文版 [SKILL.md](SKILL.md) 为准;修改时两份必须同步。

```text
目标 ROCm:      10.0.0
CUDA Toolkit:   12.9
CUDA Samples:   v12.9,commit cab7c66b4fcf35b09ea8fbc4c3c1a9272e92d997
```

不使用 v13.5 样例,不使用补丁文件,执行路径中不运行模型,不修改检出目录。仓库状态
和开发循环见 `docs/handoff.md`。**每个适配修复都在本 skill 中记录**;没有记录在这里
(以及 `references/known-issues.md`)的修复不算完成。

## 命令

```bash
make test | make lint | make verify | make env     # 说明见 docs/handoff.md
python3 -m rocm10_samples_compat list-specs
python3 -m rocm10_samples_compat run-sample --sample vectorAdd [--arch gfx1201] [--artifacts DIR]
python3 -m rocm10_samples_compat run-batch --batch P0_baseline
python3 -m rocm10_samples_compat verify --input FILE.cu [--expect-stdout TEXT] [--compile-only]
python3 -m rocm10_samples_compat convert --input DIR --output DIR [--cuda-root DIR]
```

`run-sample`/`run-batch` 在任一样例 C3 失败或没有 spec 时返回非零
(`status=skipped`、`blocked_at=spec`)。`convert` 只转换源码(遇到阻塞问题退出码 2),
不声明能编译。`verify` 处理单个 `.cu`,记录 `verification_strength`
(`verified`、`exit-status-only`、`build-only`),不使用 C1/C2/C3。

## 流水线

```text
固定版本检出(只读)
  -> source/        原样拷贝
  -> preprocessed/  HIPIFY 前的 include 重定向        (redirects.py)
  -> hipified/      hipify-clang
  -> adapted/       HIPIFY 后规则                     (rules/,仅 HIP-PTX-INTRINSIC-001)
  -> hipcc 构建     C1
  -> 运行           C2
  -> 标记 / 退出码   C3
  -> artifacts/<sample>/evidence.json
```

每个阶段保留独立目录;所有临时文件都在输出目录下(`.tmp/<unit>/...`,子进程的
`TMPDIR/TMP/TEMP` 已指向那里)。

## 当前已有机制

| 机制 | 标识 / 文件 | 作用 |
|---|---|---|
| HIPIFY 前重定向 | `PRE-HIPIFY-INCLUDE-REDIRECT` | 在 HIPIFY 之前把 `helper_cuda.h`、`helper_cuda_drvapi.h` 指向 overlay |
| Overlay | `overlay/rocm10_compat/helper_cuda.h`、`helper_cuda_drvapi.h`、`parse_support.h` | 为依赖 CUDA 的 Common 辅助函数提供 HIP 实现 |
| 规则 | `HIP-PTX-INTRINSIC-001` | `asm("mov.u32 %0, %%laneid;" : "=r"(x))` → `x = __lane_id()` |

### 重定向

HIPIFY 把 `helper_cuda.h` 映射成 `hip/hip_runtime_api.h`,样例调用的辅助函数定义随之消失;
之后任何规则都无法恢复,因为改写后的 include 与合法的直接 include 无法区分。所以必须在
HIPIFY **之前**路由。两条默认重定向都是可选的(Driver API 样例不 include
`helper_cuda.h`),但声明过的头文件在改写后仍然被 include,就是接线失败,会终止运行。
重定向和规则命中都会记录进证据。

### Overlay

`helper_cuda.h` 既被 hipify-clang 解析(此时仍是 CUDA,定义了 `__HIP_PLATFORM_NVIDIA__`),
又被 hipcc 编译(`__HIPCC__`),所以有两个分支:`__HIPCC__` 下是真实实现,否则只有声明
桩。单元测试固定函数名、参数个数和通用的 `check` 模板,但不证明两个分支行为一致。
解析分支缺少某个辅助函数,表现为 hipify 报 `use of undeclared identifier '<helper>'`,
必须**两个分支都补**。

覆盖范围:`check`、`checkCudaErrors`、`getLastError`、`getLastCudaError`、
`_ConvertSMVer2Cores`、`_ConvertSMVer2ArchName`、`gpuDeviceInit`、
`gpuGetMaxGflopsDeviceId`、`findCudaDevice`(接受 `-device=N` 和 `--device=N`)、
`checkCudaCapabilities`;`helper_cuda_drvapi.h` 另有 `getCudaAttribute<T>`、
`_ConvertSMVer2CoresDRV`、`gpuDeviceInitDRV`、`gpuGetMaxGflopsDeviceIdDRV`、
`findCudaDeviceDRV`、`findFatbinPath`。overlay 还镜像了上游的
`#include <helper_string.h>`(只 include `helper_cuda.h` 的样例仍能拿到
`checkCmdLineFlag`)。`parse_support.h` 只作为强制 include
(`-- -include rocm10_compat/parse_support.h`)用于 hipify 在 HIP 模式下的二次解析,
该模式缺少宿主 libc 声明;它不会被编译进样例。纯宿主的 Common 头文件
(`helper_string.h`、`helper_timer.h` 等)直接从检出目录通过 `-I` 使用,不得复制。
覆盖范围之外的内容必须在 C1 以缺符号错误失败;只有同时提供测试和证据才可扩展。

### `HIP-PTX-INTRINSIC-001`

这是一张表,不是翻译器。它只改写形如 `asm("<ptx>" : "=r"(<ident>))` 的语句,且 PTX
文本在空白规范化后必须与表项匹配;`asm volatile`、多个操作数、其他约束、未知 PTX 一律
不动,让编译器自己的报错保持可见。目前只有一项:
`mov.u32 %0, %%laneid;` → `<ident> = __lane_id()`。仅在 wavefront 为 32 线程时等价
(`gfx1201` 实测 `warpSize == 32`;在 64 线程的 CDNA 上不等价)。新增表项需要在每个受
支持目标上契约一致、有测试、有证据。

## 为新问题选择机制

| 发现 | 机制 |
|---|---|
| 样例调用的 Common 辅助函数/头文件缺失 | overlay 头文件;若是新的头文件名,再在 `DEFAULT_REDIRECTS` 里加一条 `Redirect` |
| HIPIFY 留下的源码文本,在 HIP 中有确切对应写法(记号、include、调用形态) | `rules/` 中的 HIPIFY 后规则 |
| HIPIFY 本身的系统性映射错误/缺失 | 改 HIPIFY(上游),不在本仓库 |
| HIP/ROCm API 或运行时行为缺失 | 属于 ROCm;在 known-issues 记为"无路径" |
| 单个样例的构建/运行配方(参数、库、启动器、数据、模块镜像) | `spec.py` 中的 spec 能力 + `data/specs/<name>.json` |

规则必须:是纯函数 `str -> (str, changes)`;跳过注释、字符串和字面量(使用
`rules/cpp.py` 里的辅助函数);幂等;有正向、反向、注释/字符串、幂等性测试;注册到
`rules/__init__.py`(`RULES`、`RULE_IDS`)。若改写需要库或头文件:请连同规则一起在 `conversion._requirements` 和 `project._write_cmake` 中加入该需求,并写测试。
拒绝那种让自检通过、实际却丢掉被测行为的桩实现。

## 记录修复(在同一次提交中完成)

1. `references/known-issues.md`:按模板新增条目——特征、最小复现、分析、机制、文件和
   测试、验证命令、前提(修复依赖的硬件/ROCm 事实)。
2. 本文件:更新上面的表格(机制、覆盖范围、规则小节)和下面的失败特征表。
3. `docs/evidence/baseline.md`:补充样例、C3 模式、日期、环境。
4. 重新运行 `make test`,并在目标环境上运行该样例。

## hipify-clang 环境事实

除非另注,均在 ROCm 10.0.0 / hipify-clang 23 上测得。工具要求:

1. **CUDA 根目录除 `include/`、`nvvm/libdevice/` 外还需要 `bin/`**;缺少时 hipify 打印
   `cannot find CUDA installation`,退出码 1,不产生输出。
2. **被跳过的条件块仍保留在输出中**:`#if CUDART_VERSION < 5000` 在 HIP 下会变成生效
   (未定义视为 0)。hipify 和 hipcc 都要定义 `CUDART_VERSION=12090`。
3. v12.9 需要 **`--skip-excluded-preprocessor-conditional-blocks`**(否则
   `sprintf_s` 这类 Windows 代码会让解析失败)。
4. 带引号的本地头文件需要 **`--local-headers`**;翻译后的 `*.hip` 头文件写在输入旁边,
   必须移动到位。仅通过 `-I` 到达的头文件不会被翻译(`No local headers detected`)。
5. **检查输出,不要只看退出码**:`[HIPIFY] error`、`Error while processing`,或输出缺失/
   为空。源文件不存在时退出码为 0。单独一行
   `error: must pass in an explicit nvptx64 gpu architecture to 'ptxas'` 是无害的。
6. **`--temp-dir` 不能包含全部临时文件**;还要把 `TMPDIR` 设到输出目录内。
7. **CMake 的 CUDA 编译命令会把 include 路径藏在**
   `--options-file ...includes_CUDA.rsp` 里;先展开 `--options-file`/`@file`。

项目约定(不是工具事实):`--cuda-path` 用绝对路径;样例目录不加入 hipify 的 `-I`;翻译
阶段不把 HIP 头文件放进 include 路径(定义了 `__HIP_PLATFORM_NVIDIA__` 时,
`<hip/hip_runtime.h>` 会选到 NVIDIA 后端并引用 CUDA 12.x 才有的标识符,退出码 1),
所以 overlay 按 `__HIPCC__` 分支。

CUDA 12.9 头文件:根目录需要 `include/`、`nvvm/libdevice/libdevice.10.bc`、`bin/`;
clang 23 还需要 `libcurand-dev-12-9` 和 `cuda-cccl-12-9`;include `cuda_profiler_api.h`
的样例需要 `cuda-profiler-api-12-9`;数学库样例需要对应库的头文件
(如 `libcufft-dev-12-9`)。缺包看起来像翻译失败(`'cufft.h' file not found`),其实不是。

## 验收

- **C1** hipcc 构建成功。**C2** 退出码为 0。**C3** 成功标记*或*退出码,记为 `c3.mode`。
  `exit-status` 比 `marker` 弱,必须如实报告。仅编译通过不等于支持。不要降低检查。

### Spec 字段

除 `sources`、`libraries`、`run.args`、`run.timeout_seconds`、`c3` 外:
`run.data_dirs`(拷贝到运行目录;必须在样例内;缺失则停止)、`run.launcher`
(如 `["mpirun","-np","2"]`)、`build.compiler`(如 `mpicxx`)、
`build.separable_compilation`(hipify 和 hipcc **都**加 `-fgpu-rdc`)、
`build.module_objects`(`[{source, output}]`,用 `hipcc --genco` 生成到运行目录,文件名
取样例要找的名字)、`build.extra_flags`(每项一个参数,原因写在 `notes`:`-fopenmp`、
`-fwrapv`)、`build.all_device_architectures`(为每个枚举到的 GPU 加一个
`--offload-arch`;`--arch` 可覆盖)。

## 失败特征

| 特征 | 含义 / 处理 |
|---|---|
| hipify 退出码 1、无输出、`cannot find CUDA installation` | CUDA 根目录缺 `bin/` |
| hipify:`'cufft.h' file not found` | 缺 CUDA 数学库头文件,不是翻译失败 |
| hipify:overlay 头文件里 `use of undeclared identifier '<helper>'` | overlay 解析分支缺该辅助函数 |
| hipify:`no matching function for call to 'printf'` | 缺少强制 include `parse_support.h` |
| `error: invalid instruction` 且带 `<inline asm>` | PTX;先查 `HIP-PTX-INTRINSIC-001` 的表,否则无路径 |
| `sdkFindFilePath: file <*.fatbin> not found!` | 声明 `build.module_objects` |
| `use of undeclared identifier 'checkCudaErrors'` 等 | 重定向未触发,或辅助函数超出 overlay 范围 |
| 第二块 GPU 启动返回 218 | `build.all_device_architectures: true` |
| 失败信息里 `expected` 与 `actual` 相同 | 样例宿主检查代码中的有符号溢出 UB → `-fwrapv`,并用 g++ 与 clang -O2 对比验证 |
| 尚未实现的适配的特征 | 见 `references/known-issues.md` |

## 证据

`artifacts/<sample>/evidence.json`(Git 忽略)记录:样例路径、tag 与 commit、
ROCm/HIP/hipify 版本、gfx 目标、CUDA 头文件版本、include 目录、宏定义、声明与命中的
重定向、规则命中、C1/C2/C3、C3 模式与标记、产物路径、局限,以及规范化的
`case`/`result`。只验证退出码的样例报告 `verification_strength=exit-status-only`、
`semantic_status=not-evaluated`。结果要手工带着日期、环境和命令写入
`docs/evidence/baseline.md`(可用 `scripts/summarize_evidence.py` 生成表格)。
