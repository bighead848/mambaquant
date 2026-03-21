# Stage 1 FP Baseline Report

## 1. 本阶段目标
- 只打通 `Vim-S` 的浮点评测链路，提供可重复执行的 Stage 1 baseline 入口。
- 本阶段不实现量化、不接入 VMamba、不追论文最终表格数值。

## 2. 当前完成状态
- 状态：**dry-run 验收已通过；真实 ImageNet 浮点评测待外部资源补齐后执行**。
- 已完成：
  - 梳理当前仓库 Stage 1 缺口。
  - 新增 Stage 1 配置文件、Python runner、shell 启动脚本、阶段报告。
  - Runner 支持 CLI 覆盖 `--checkpoint` 与 `--data-root`。
  - Runner 支持将指标写入 `results/metrics/vim_s_fp_metrics.json`，shell 脚本将日志落到 `results/logs/stage1_fp_baseline.log`。
  - `bash scripts/run_vim_fp.sh --dry-run --max-batches 1` 已在当前环境实际执行完成。
- 当前验收结论：
  - **dry-run 成功**：shell 入口、配置读取、FakeData dataloader、forward/eval、日志落盘、metrics 落盘均已验证。
  - **真实评测未执行**：当前环境缺少官方 `third_party/Vim` checkout、Vim-S checkpoint 与 ImageNet 验证集。

## 3. 当前仓库缺什么，第一步补什么
- 当前仓库已有：
  - `README.md`：声明当前仓库是 reproduction scaffold，尚未声称复现实验结果。
  - `environment/install.sh`：用于拉取 `Vim / VMamba / mamba_ssm` 到 `third_party/`。
  - `environment/conda_env.yaml`：提供基础 PyTorch/timm 环境。
  - `configs/vim/vim_s_fp.yaml`：只有极简占位字段，尚不足以驱动真实评测。
  - `scripts/run_fp_baseline.sh`：原先只是 placeholder，不能执行。
- 当前仓库缺失的关键闭环：
  - 没有可执行的 Vim-S 浮点评测 Python 入口。
  - 没有能从 config/CLI 读取 checkpoint 与 dataset root 的 Stage 1 启动脚本。
  - 没有 metrics 落盘逻辑。
  - 没有 Stage 1 阶段报告。
- 因此第一步补齐的是：**配置 + runner + shell 启动脚本 + 阶段报告**，且只服务于 Vim-S 浮点评测链路。

## 4. 新增/修改的关键文件列表
- `configs/stage1/vim_s_fp.yaml`
- `src/backbones/vim_runner.py`
- `src/backbones/__init__.py`
- `scripts/run_vim_fp.sh`
- `scripts/run_fp_baseline.sh`
- `report/stage1_fp_baseline.md`

## 5. 每个关键文件的作用
- `configs/stage1/vim_s_fp.yaml`
  - 定义 Stage 1 Vim-S 浮点评测所需的最小配置，包括模型名、checkpoint、数据根目录、image size、batch size、num workers、device、output dir、seed 等。
- `src/backbones/vim_runner.py`
  - 读取 YAML 配置并接收 CLI 覆盖。
  - 优先从 `third_party/Vim` 动态加载上游 Vim 代码，构建 Vim-S 模型。
  - 支持加载 checkpoint。
  - 支持 ImageNet 验证集 dataloader。
  - 支持 `--dry-run` FakeData 链路验证；若当前环境缺少官方 `third_party/Vim`，则在 dry-run 下退化为本地 fallback 模型，仅用于验收入口与落盘链路，不代表真实 Vim 模型评测。
  - 输出并保存 `top1 / top5 / loss`。
- `scripts/run_vim_fp.sh`
  - Stage 1 推荐入口，一条命令启动，默认读取 `configs/stage1/vim_s_fp.yaml`。
  - 将 stdout/stderr 通过 `tee` 保存到 `results/logs/stage1_fp_baseline.log`。
- `scripts/run_fp_baseline.sh`
  - 兼容旧的 Stage 1 脚本名，转发到 `run_vim_fp.sh`。
- `report/stage1_fp_baseline.md`
  - 记录当前阶段目标、完成状态、阻塞项、运行命令和下一步建议。

## 6. 运行命令
### 6.1 真实评测（需要用户提供 checkpoint 与 ImageNet 验证集）
```bash
bash scripts/run_vim_fp.sh \
  --checkpoint /path/to/vim_small_checkpoint.pth \
  --data-root /path/to/imagenet
```

### 6.2 链路自检 / 验收命令（当前已实际执行）
```bash
bash scripts/run_vim_fp.sh --dry-run --max-batches 1
```

## 7. 当前是否已实际拿到浮点评测指标
- **未拿到真实 Vim-S ImageNet 浮点评测指标。**
- 当前实际拿到的是 dry-run 指标文件，用于证明入口与落盘链路可运行；该结果不代表真实 checkpoint + ImageNet 验证集上的性能。

## 8. 当前阻塞原因
- 阻塞 1：仓库内未提供 Vim-S checkpoint，需要用户外部传入 `--checkpoint`。
- 阻塞 2：仓库内未提供 ImageNet 验证集，需要用户外部传入 `--data-root`。
- 阻塞 3：当前环境执行 `bash environment/install.sh` 时，拉取 `third_party/Vim` 失败（GitHub 403），因此无法在本机直接构建官方 Vim 模型做真实评测。

## 9. Stage 1 验收结论
- **结论：部分通过。**
- 原因：
  - 代码链路验收已通过：dry-run 命令可成功跑完 1 个 batch，日志与 metrics 均已落盘。
  - 真实资源验收未完成：缺少官方 Vim checkout、checkpoint、ImageNet 验证集，因此真实浮点评测尚未执行。

## 10. 下一步建议（仅限第二步）
- 进入第二步：**SSM 张量暴露与论文符号映射**。
