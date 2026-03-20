# QMamba Reproduction Scaffold

This repository is a strict, stage-gated reproduction workspace for **QMamba: Post-Training Quantization for Vision State Space Models**.

## Current status

This commit bootstraps the repository structure, environment definitions, stage templates, and executable placeholders needed to begin the reproduction effort under the provided contract. No paper results are claimed yet.

## Execution policy

- Reproduce the paper faithfully before pursuing optimization.
- Keep a written boundary between paper-grounded details, engineering assumptions, and open issues.
- Do not advance to the next stage until the current stage passes its acceptance criteria.
- Preserve reproducibility via committed configs, scripts, and logs.

## Stage order

1. Stage 0: environment and codebase preparation
2. Stage 1: floating-point baselines
3. Stage 2: SSM tensor exposure and symbol mapping
4. Stage 3: uniform PTQ baseline
5. Stage 4: sensitivity analysis
6. Stage 5: LtSQ
7. Stage 6: TGQ
8. Stage 7: full QMamba assembly
9. Stage 8: ablations
10. Stage 9: report and rerun validation

## Quick start

```bash
bash environment/install.sh
conda env create -f environment/conda_env.yaml
conda activate qmamba-repro
```

## Repository layout

The repository follows the contract-mandated structure, including:

- `environment/` for reproducible setup
- `third_party/` for upstream Vim / VMamba / Mamba sources
- `src/` for quantizers, hooks, PTQ pipeline, and analyses
- `scripts/` for stage entrypoints
- `results/` for logs, tables, figures, and checkpoints
- `report/` for reproduction reporting

## Stage reporting template

Every completed stage should report:

```md
## 阶段名称
- 阶段编号：
- 当前状态：未开始 / 进行中 / 已完成 / 失败
- 本阶段目标：
- 已完成事项：
- 关键代码路径：
- 使用配置：
- 关键指标：
- 与论文是否一致：一致 / 部分一致 / 不一致
- 偏差原因：
- 是否通过验收：是 / 否
- 下一步动作：
```
