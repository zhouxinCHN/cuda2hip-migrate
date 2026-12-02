# ROCm 10.0.0 × CUDA Samples v12.9 迁移工具链

本仓库是把 **CUDA Samples v12.9** 迁移到 **ROCm 10.0.0** 的工具链,方法是
HIPIFY 加一层最小的、确定性的适配。不使用补丁文件,执行路径中不运行 AI 模型。

> 英文版 [README.md](README.md) 为准;修改时两份必须同步。

| 项目 | 值 |
|---|---|
| 目标 ROCm | `10.0.0` |
| CUDA Toolkit 基线 | `12.9` |
| CUDA Samples | `v12.9` @ `cab7c66b4fcf35b09ea8fbc4c3c1a9272e92d997` |
| 主要交付物 | Skills(`skills/cuda-samples-v12.9-rocm10/`) |

## 仓库内容

- HIPIFY 之前的 include 重定向(`helper_cuda.h`、`helper_cuda_drvapi.h` → overlay)。
- `rocm10_compat` overlay 头文件。
- 一条 HIPIFY 后规则:`HIP-PTX-INTRINSIC-001`。
- hipify-clang 运行器、共享转换核心、`convert`(项目级)、`verify`(单个 `.cu`)、
  带 C1/C2/C3 证据的样例运行器。
- 188 个 v12.9 样例的清单,以及 22 个样例 spec。

除已记录的证据外,不对 188 个样例做任何支持声明。唯一的证据是 `docs/evidence/baseline.md`:22 个 spec,在 Docker 中的 ROCm 10.0.0 / `gfx1201` 上全部到达 C3。

## 从这里开始

1. [`docs/handoff.md`](docs/handoff.md) — 现状、环境准备、开发流程
2. [`skills/cuda-samples-v12.9-rocm10/SKILL.md`](skills/cuda-samples-v12.9-rocm10/SKILL.md)(中文:[SKILL.zh-CN.md](skills/cuda-samples-v12.9-rocm10/SKILL.zh-CN.md))
3. [`skills/cuda-samples-v12.9-rocm10/references/known-issues.md`](skills/cuda-samples-v12.9-rocm10/references/known-issues.md)

适配修复要写进 skill,见交接文档第 4 节。

## 目录说明

| 目录 | 作用 |
|---|---|
| `src/rocm10_samples_compat/` | 全部代码(重定向、规则、HIPIFY 运行器、`convert`、`verify`、样例运行器) |
| `src/.../overlay/rocm10_compat/` | 重定向目标:兼容头文件 |
| `src/.../rules/` | 唯一的后处理规则及扫描辅助代码 |
| `src/.../data/` | 样例清单与样例 spec |
| `tests/` | 单元测试,不需要 GPU |
| `docs/` | 交接文档、通用转换说明、`evidence/baseline.md` |
| `skills/` | skill 与已知问题记录(主要交付物) |
| `scripts/` | 拉取固定版本样例、环境检查、证据汇总 |
| `artifacts/` | 运行输出(各阶段源码、日志、`evidence.json`),Git 忽略,可随时重新生成 |
| `third-party/` | 固定版本的 cuda-samples 检出,只读,Git 忽略 |

## 快速开始

```bash
make test                       # 不需要 GPU
./scripts/fetch_cuda_samples.sh # 固定版本检出到 third-party/(Git 忽略)
make verify
```

在 ROCm 10.0.0 目标机器上:

```bash
make env
make run-specs                  # 生成 artifacts/<sample>/evidence.json
python3 scripts/summarize_evidence.py artifacts   # 生成证据表
```

### 项目转换(开发者预览)

```bash
PYTHONPATH=src python3 -m rocm10_samples_compat convert \
  --input ./cuda-app --output ../cuda-app-hip --cuda-root /usr/local/cuda-12.9
```

只做源码转换,不编译、不运行。见 [`docs/generic-conversion.md`](docs/generic-conversion.md)。

### 单文件验证

```bash
PYTHONPATH=src python3 -m rocm10_samples_compat verify \
  --input ./test.cu --output ./artifacts/verify --expect-stdout "PASS"
```

退出码:0 `passed`,1 `failed`,2 `blocked`。单文件用例报告
`verification_strength`(`verified`、`exit-status-only`、`build-only`),不使用 C1/C2/C3。

## 命令行

```text
check-env [--json] [--strict]
convert --input DIR --output DIR [--cuda-root DIR] [--compile-commands FILE | --no-configure] ...
show-manifest | list-batches | list-samples --batch B | list-specs
verify-checkout [--checkout DIR]
verify --input FILE.cu [--output DIR] [--arch gfxNNNN] [--expect-exit N] [--expect-stdout T] ...
run-sample --sample NAME [--artifacts DIR] [--arch gfxNNNN]
run-batch --batch B [--artifacts DIR] [--arch gfxNNNN]
```

入口命令:`rocm-cuda-migrate`(也可用 `python3 -m rocm10_samples_compat`)。
