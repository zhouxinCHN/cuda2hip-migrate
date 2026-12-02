# Agent 交接

> 英文版 [AGENTS.md](AGENTS.md) 为准;修改时两份必须同步。

修改前请先阅读:

1. `docs/handoff.md` — 仓库现状、环境准备、开发流程
2. `skills/cuda-samples-v12.9-rocm10/SKILL.md`(中文 `SKILL.zh-CN.md`)— 机制、命令、失败特征
3. `skills/cuda-samples-v12.9-rocm10/references/known-issues.md` — 已测得的问题和候选适配

## 固定决策

```text
目标 ROCm:           10.0.0
CUDA Toolkit 基线:   12.9
CUDA Samples:        v12.9
Samples commit:      cab7c66b4fcf35b09ea8fbc4c3c1a9272e92d997
主要交付物:           skills
```

## 本仓库范围

HIPIFY 之前的 include 重定向、`rocm10_compat` overlay、且仅一条 HIPIFY 后规则
(`HIP-PTX-INTRINSIC-001`),加上转换/验证工具和 22 个样例 spec。新增适配走 `docs/handoff.md` 第 4 节的流程;候选项记录在
`known-issues.md`。

## 不可违反的约束

- 只使用 CUDA Samples v12.9;目标 ROCm 10.0.0。
- 不以补丁文件作为迁移机制;执行路径中不运行 AI 模型。
- 不修改原始 cuda-samples 检出。
- 不为了让样例通过而降低 C1/C2/C3;不做超出已记录证据的支持声明
  (`docs/evidence/baseline.md`)。
- 不引入 v13.5 样例。生成物不进入 Git。
- **每个适配修复必须在同一次提交里写进 skill**(SKILL.md 表格 + 一条
  `known-issues.md` 记录 + 证据文件),见 `docs/handoff.md` 第 4 节。
- 修改 README、AGENTS、SKILL、handoff、known-issues 时,同步更新对应的 `.zh-CN.md`。

## 命令

```bash
make test        # 不需要 GPU,必须全绿
make lint
make verify      # 固定版本检出检查
make env         # 仅目标机器
make run-specs   # 仅目标机器
```
