# 交接文档

> 英文版 [handoff.md](handoff.md) 为准;修改时两份必须同步。

先读本文,再读 `skills/cuda-samples-v12.9-rocm10/SKILL.md`(中文 `SKILL.zh-CN.md`)。两者加起来就是在本仓库开发所需的全部信息。

## 1. 本仓库是什么

把 CUDA Samples v12.9 迁移到 ROCm 10.0.0 的工具链:HIPIFY 加一层小而确定的适配,不使用补丁文件,执行路径中不运行模型。组成:

| 组件 | 位置 |
|---|---|
| HIPIFY 前的 include 重定向(`helper_cuda.h`、`helper_cuda_drvapi.h` → overlay) | `redirects.py` |
| 兼容 overlay 头文件 | `overlay/rocm10_compat/` |
| HIPIFY 后规则 `HIP-PTX-INTRINSIC-001` | `rules/ptx_intrinsics.py` |
| hipify-clang 运行器、转换核心、`convert`、`verify`、样例运行器(C1/C2/C3) | `hipify.py`、`conversion.py`、`project.py`、`verify.py`、`pipeline.py` |
| 188 个样例的清单、22 个样例 spec | `data/` |

尚未解决的适配问题,连同失败特征和候选机制,记录在 `skills/cuda-samples-v12.9-rocm10/references/known-issues.md`。

## 2. 固定决策

```text
目标 ROCm:           10.0.0
CUDA Toolkit 基线:   12.9
CUDA Samples:        v12.9(commit cab7c66b4fcf35b09ea8fbc4c3c1a9272e92d997)
主要交付物:           skills(SKILL.md + references/),由确定性代码支撑
```

约束(未变):不使用 v13.5 样例;不使用补丁文件;运行时不使用模型;不修改 cuda-samples 检出;不为通过而降低 C1/C2/C3;不做超出证据的支持声明;生成物不进入 Git。

## 3. 环境准备

```bash
./scripts/fetch_cuda_samples.sh     # 固定版本检出到 third-party/(Git 忽略)
make test                           # 不需要 GPU,必须全绿
make lint                           # ruff
make verify                         # 检出目录干净且版本固定
```

仅目标机器(ROCm 10.0.0、hipify-clang、hipcc、CUDA 12.9 头文件、`gfx` GPU):

```bash
make env                            # 严格的环境检查
make run-specs                      # 运行所有有 spec 的样例
python3 -m rocm10_samples_compat run-sample --sample vectorAdd
```

请使用 `run-specs`(或 `run-sample`),**不要**用 `run-batch`。清单里的批次(`P0_baseline` … `P6_deferred_platform`)列出所有计划样例,但只有 22 个有 spec,所以 `run-batch` 会把其余的报告为 `skipped (spec)` 并返回 1——这是有意设计(缺少 spec 绝不能产生绿色的批次)。

## 4. 开发流程

每个适配问题都走同一个循环。**skill 是交付物的一部分**:没有写进 skill 的修复不算完成。

1. **复现。** `run-sample --sample X`(或 `verify --input file.cu`)。阅读 `artifacts/X/{build.log,run.log,hipify.diff,evidence.json}`。
2. **分类。** 对照 skill 里的失败特征表(阶段:HIPIFY、重定向、规则、C1、C2、C3),并缩减成最小的 CUDA 复现。
3. **选择机制**(skill "为新问题选择机制"一节):overlay 头文件、HIPIFY 前重定向、HIPIFY 后规则、spec 能力,或"无路径"。
4. **实现。** 针对 CUDA 语义类别通用地实现,而不是针对单个样例;并写测试:正向、反向、跳过注释/字符串、规则的幂等性。
5. **从预处理开始重新运行**,在目标环境上直到 C1/C2/C3 真实通过。不要削弱任何检查。
6. **在同一次提交里写进 skill**:在 `references/known-issues.md` 新增条目(文件内有模板),更新 `SKILL.md` 里的规则/overlay 表格,并在 `docs/evidence/baseline.md` 里补上日期、环境和命令。
7. 提交。修改了 `rules/`、`overlay/`、`redirects.py` 或某个 spec,却没有同时修改 skill 或证据文件的提交是不完整的。

以前花了很多时间才得到的经验:重定向必须在 HIPIFY *之前*触发(HIPIFY 会抹掉 `helper_cuda.h`);改写必须在目标机器上证明(`warpSize`、头文件版本);让自检通过、实际却不再测量任何东西的空桩不是可接受的修复。

## 5. 现状与未完成事项

- 22 个 spec 的证据(在 ROCm 10.0.0 / `gfx1201` 上全部到达 C1/C2/C3)见 `docs/evidence/baseline.md`。修改 `rules/`、`overlay/`、`redirects.py` 或 spec 之后,用 `make run-specs` 和 `scripts/summarize_evidence.py` 刷新。
- 没有可行路径的样例和尚未实现的适配记录在 `references/known-issues.md`。接手其中任何一项都是一次新的决策(第 9 节)。
- `convert` 是开发者预览;它止于源码转换,不构建。详见 `docs/generic-conversion.md`。
- `make test` 应当完全通过(没有 hipcc/hipify-clang 时集成测试会跳过)。
- 除单元测试 CI 之外的工程流程(打包、分发)未在此决定。

## 6. 目录结构

```text
src/rocm10_samples_compat/
  redirects.py            HIPIFY 前的 include 路由
  overlay/rocm10_compat/  helper_cuda.h、helper_cuda_drvapi.h、parse_support.h
  rules/                  base、cpp(扫描辅助)、ptx_intrinsics、注册表
  conversion.py hipify.py 共享转换核心 + hipify 运行器
  models.py residuals.py cscan.py  转换的数据模型、残留扫描、扫描器
  compile_db.py           编译数据库 / CMake 配置 / 单元发现
  stages.py               共享的 hipcc 命令 / 环境局限 / 证据写入
  project.py              `convert`(项目级)
  verify.py               `verify`(单个 .cu)
  pipeline.py spec.py     样例运行器与 spec
  data/                   清单 + specs/*.json
tests/                    unittest;不需要 GPU
docs/                     本文件、generic-conversion.md、evidence/
skills/                   SKILL.md + references/
scripts/                  fetch_cuda_samples.sh、check_rocm10.sh、summarize_evidence.py
artifacts/                运行输出(Git 忽略,可重新生成)
third-party/              固定版本的 cuda-samples 检出(Git 忽略,只读)
```

## 7. 系统架构

```text
            cli.py  (参数解析、退出码)
   ┌──────────┼───────────┬─────────────────┐
pipeline.py  project.py  verify.py      environment / checkout / manifest
(样例,       (`convert`,  (单个 .cu,
 C1/C2/C3)   不构建)      构建并运行)
   └──────────┴─────┬─────┘
                conversion.py        共享核心:重定向 -> HIPIFY -> 规则
        ┌──────────┼──────────────┐
   redirects.py  hipify.py     rules/ (+ overlay/)
                    │
   stages.py  process.py  workspace.py  cuda_root.py   共享构建/证据 + 底层辅助
```

- **只有一个转换核心。** 三个前端都调用 `conversion.run_conversion`,所以重定向、HIPIFY 和规则在 `run-sample`、`convert`、`verify` 中行为一致。
- **依赖只向下。** `rules/` 和 `redirects.py` 不了解 HIPIFY 或前端;`process`、`workspace`、`cuda_root` 不了解 CUDA 样例。
- **策略放在数据里。** 单个样例的构建/运行/验收知识只存在于 `data/specs/*.json`。
- **每种机制都留下证据**:重定向和规则命中记录在 `evidence.json` / `reports/changes.jsonl`。
- `pipeline.py` 与 `verify.py` 有意各自保留构建/运行阶段(输入 `SampleSpec` 与 `CaseSpec` 不同,运行语义也不同);不能分叉的部分(hipcc 命令布局、环境局限说明、证据写入)在 `stages.py`。

## 8. 已知的工程缺口

1. **清单批次与 spec 不一致。** `P0..P6` 列出全部 188 个样例,但只有 22 个有 spec,所以 `run-batch` 大多报告 `skipped`。要么去掉批次名,要么给 `list-samples` 增加 `has_spec` 视图。
2. **CI 只覆盖单元测试。** 没有 hipcc / hipify-clang 时集成测试会跳过,CI 不会重新生成证据;`make run-specs` 是手工的。
3. **`evidence.json` 没有 schema。** `scripts/summarize_evidence.py` 和规范化的 `case`/`result` 依赖的是约定俗成的结构。
4. `scripts/check_rocm10.sh` 只是 `check-env --strict` 的包装,`make env` 做同样的事。

## 9. 待决策事项

- 先实现 `references/known-issues.md` 中的哪些适配,以及如何处理 32 线程的 `gfx1201` 之外的硬件。
- 两个需要修改样例源码才能通过的样例(`convolutionFFT2D`、`NV12toBGRandResize`):是否允许改源码,以及用什么机制?(不使用补丁文件的规则禁止的是补丁文件,而不是回答这个问题。)
- 是否把第 10 节的 HIPIFY 构建设为默认。

## 10. 本地构建的 HIPIFY

`/home/mark/rocm/HIPIFY` 在 `amd-staging` 之上有三个本地提交(`ae39b2f4`、`7406a392`、`3d861ff3`)。它们在 hipify-clang 内部修复了本来需要在本工程里用 HIPIFY 后规则处理的问题:

| HIPIFY 提交 | 修复 | 否则需要规则处理的问题 |
|---|---|---|
| `ae39b2f4` | 按库子目录生成 include(`hipblas/hipblas.h`,hipBLASLt/hipSOLVER/hipSPARSE 同理);`--legacy-include-layout` 保留旧的扁平名字 | `HIP-CUBLAS-INCLUDE-001`(见 known-issues) |
| `7406a392` | `cudaMallocHost(p, n, flags)` 不再多出第 4 个参数 | `HIP-HOSTMALLOC-ARITY-001`(见 known-issues) |
| `3d861ff3` | `builtin_types.h` → `hip/hip_vector_types.h` | `HIP-BUILTIN-TYPES-001`(见 known-issues) |

**构建**(容器 `ubuntu2404`,使用 ROCm 自带的 LLVM 23,不往 `/opt/rocm` 安装任何东西):把源码拷到 `/tmp/hipify-src`,然后
`cmake -G Ninja -S /tmp/hipify-src -B /tmp/hipify-build -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=/opt/rocm/lib/llvm`,
再 `ninja -C /tmp/hipify-build hipify-clang`(约 15 秒)。

**易踩的坑:** 二进制是相对自身位置查找 Clang 资源目录的。直接在构建目录里运行,每次翻译都会失败并报 `LLVM to work with not found`(22 个样例全部卡在 `hipify`)。要把它放进一个目录,使其 `../lib/llvm/lib/clang`(或 `../llvm/lib/clang`)指向 `/opt/rocm/core-10.0/lib/llvm/lib/clang`,例如 `/tmp/rocm-test/bin/`,并把该目录放在 `PATH` 最前面(工程通过 `PATH` 查找 `hipify-clang`)。

**用这个二进制在同一容器、同一目标上的结果:**

- 186 个单元测试通过(4 个跳过)。
- `make run-specs`:22/22 到达 C1/C2/C3。
- 与使用系统自带 `hipify-clang` 的那次运行相比,22 个样例的 `hipified/`、`adapted/` 文件、规则命中、重定向命中、构建命令和 C3 结果完全一致(0 处差异)。保留的 22 个样例都没有用到这三个修复,所以这说明没有回归,不能说明这些修复是必需的。
- 一个探针文件(含 `builtin_types.h`、`cublas_v2.h`、`cusparse.h`、`cusolverDn.h`、三种 `cudaMallocHost` 写法和 `%laneid` 内联汇编)在系统自带二进制下得到:扁平 include、`builtin_types.h` 原样保留、带 flags 的写法多一个第 4 个参数;在本地二进制下得到:子目录 include、`hip/hip_vector_types.h`、3 参数调用。`HIP-PTX-INTRINSIC-001` 在两份输出上都命中一次(同一行);规则注册表没有改动其他任何内容。

**与本工程的冲突:未发现。** 三个修复涉及的文本不会被工程唯一的规则匹配(`asm(...)` PTX 语句);include 重定向在 HIPIFY 之前运行,不受影响;overlay 里的 `rocm10GetErrorName` 重载由头文件宏(`HIPBLAS_H`、`HIPSPARSE_H` 等)保护,子目录头文件同样定义这些宏,所以不受 include 路径变化影响。工程没有传 `--legacy-include-layout`,这对 ROCm 10 是正确的。

**未验证:** 三个修复都没有通过真正需要它们的样例跑过,因为没有任何 spec 需要它们(如 `vectorAddDrv`、`simpleCallback` 都没有 spec);库头文件(`hipblas`/`hipsparse`/`hipsolver`)只被翻译过,从未编译或链接。为这类样例建立 spec 时,这些修复会使对应规则变得不必要;把 `known-issues.md` 里的条目标记为已在 HIPIFY 中修复。
