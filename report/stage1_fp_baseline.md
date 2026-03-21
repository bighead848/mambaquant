# Stage 1 FP Baseline Report

## 1. 本阶段目标
- 只打通 `Vim-S` 的浮点评测链路，提供可重复执行的 Stage 1 baseline 入口。
- 本阶段不实现量化、不接入 VMamba、不追论文最终表格数值。

## 2. 当前完成状态
- 状态：**代码链路已补齐，等待外部 checkpoint 与 ImageNet 验证集路径后执行真实评测**。
- 已完成：
  - 梳理当前仓库 Stage 1 缺口。
  - 新增 Stage 1 配置文件、Python runner、shell 启动脚本、阶段报告。
  - Runner 支持 CLI 覆盖 `--checkpoint` 与 `--data-root`。
  - Runner 支持将指标写入 `results/metrics/vim_s_fp_metrics.json`，shell 脚本将日志落到 `results/logs/stage1_fp_baseline.log`。
  - Runner 提供 `--dry-run`，可用 FakeData 验证链路，但该模式不代表真实 ImageNet 浮点评测结果。

## 3. 当前仓库缺什么，第一步补什么
- 当前仓库已有：
  - `README.md`：声明当前仓库是 reproduction scaffold，尚未声称复现实验结果。
  - `environment/install.sh`：用于拉取 `Vim / VMamba / mamba_ssm` 到 `third_party/`。
  - `environment/conda_env.yaml`：提供基础 PyTorch/timm 环境。
  - `configs/vim/vim_s_fp.yaml`：只有极简占位字段，尚不足以驱动真实评测。
  - `scripts/run_fp_baseline.sh`：仅是 placeholder，不能执行。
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
  - 尝试从 `third_party/Vim` 动态加载上游 Vim 代码，构建 Vim-S 模型。
  - 支持加载 checkpoint。
  - 支持 ImageNet 验证集 dataloader。
  - 支持 `--dry-run` FakeData 链路验证。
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

### 6.2 只做链路自检（不代表真实评测）
```bash
bash scripts/run_vim_fp.sh --dry-run --max-batches 1
```

## 7. 当前是否已实际拿到浮点评测指标
- **未拿到真实 Vim-S ImageNet 浮点评测指标。**
- 代码入口与落盘逻辑已补齐，但本地环境当前缺少必要外部资源，不能伪造 top1/top5/loss。

## 8. 当前阻塞原因
- 阻塞 1：仓库内未提供 Vim-S checkpoint，需要用户外部传入 `--checkpoint`。
- 阻塞 2：仓库内未提供 ImageNet 验证集，需要用户外部传入 `--data-root`。
- 阻塞 3：当前工作区尚未成功获取 `third_party/Vim` 上游源码；若未先执行 `bash environment/install.sh`（并成功完成依赖拉取），则无法构建官方 Vim 模型。

## 9. 下一步建议（仅限第二步）
- 进入第二步时，只围绕 **SSM 张量暴露与论文符号到代码变量映射** 展开：
  - 明确 Vim block 内部与论文符号对应的张量名称与位置。
  - 在不引入量化逻辑的前提下，补充可观测 hook 与最小化张量导出接口。
  - 形成从论文符号到代码变量的稳定映射文档，作为后续 PTQ 的前置条件。
