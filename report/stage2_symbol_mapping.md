# Stage 2 Symbol Mapping Report

## 1. 本阶段目标
- 只完成 Vim 路径上的 **SSM 张量暴露与论文符号到代码变量映射**。
- 为后续 LtSQ / TGQ / uniform PTQ 提供可靠的张量入口，但本阶段**不实现量化**。

## 2. 当前完成状态
- 已完成：
  - 基于官方 Vim / Mamba 源码路径形成结构化映射表。
  - 实现了最小 `VimSSMExtractor`，支持导出 `stats-only` 与 `sample-tensor` 两种模式。
  - 已导出 `A_t` 与整段 `h_t` 的统计信息。
- 当前限制：
  - 本地没有完整 `third_party/Vim` clone，且 `environment/install.sh` 拉取官方仓库失败（403）。
  - 因此本阶段的导出验证基于**上游源码公式 + 本地 reference selective scan trace**，而不是完整 Vim checkpoint 前向。

## 3. 读取了哪些 Vim / Mamba 关键文件
- `third_party/Vim/SOURCE_NOTES.md` 中记录了本阶段实际查阅的官方上游文件与关键代码事实。
- 上游关键文件包括：
  - `vim/models_mamba.py`
  - `mamba_ssm/modules/mamba_simple.py`
  - `mamba_ssm/ops/selective_scan_interface.py`

## 4. 论文符号映射表摘要
- 结构化映射表已写入 `results/analysis/stage2_symbol_mapping.json`。
- 覆盖的符号包括：
  - `x_t`
  - `Δ_t`
  - `A`
  - `B_t`
  - `C_t`
  - `D`
  - `A_t`
  - `h_t`
- 对每个符号都区分了：
  - 代码原生已有
  - 由已有张量推导得到
  - 是否为下一阶段必须量化/观测的对象

## 5. `A_t` 是如何得到的
- `A_t` 不是参数表中直接存储的张量。
- 官方 `selective_scan_ref(...)` 中的对应表达式是：
  - `deltaA = torch.exp(torch.einsum('bdl,dn->bdln', delta, A))`
- 其中：
  - `A = -torch.exp(self.A_log.float())`
  - `delta` 是经过 `delta_bias` 与 `softplus` 处理后的有效离散步长
- 因此本阶段将：
  - `deltaA[:, :, t]` 视为离散参数 `A_t`
  - 并将整段 `deltaA` 导出为 `A_t_sequence`

## 6. `h_t` 是如何得到的
- 官方 `selective_scan_ref(...)` 的循环中，递推状态是变量 `x`：
  - `x = deltaA[:, :, i] * x + deltaB_u[:, :, i]`
- 官方默认只在最后一步保存 `last_state = x`，**不会返回整段 hidden state sequence**。
- 因此本阶段 extractor 在 reference recurrence 中额外做了一件事：
  - 每一步都 `append(x.clone())`
  - 最终堆叠为 `h_t_sequence`，shape 为 `(B, d_inner, L, d_state)`
- 这个导出只发生在 Stage 2 的本地 reference exporter 中，不改变论文中的状态更新公式。

## 7. extractor / hook 的实现方式
- 实现文件：`src/hooks/vim_ssm_extractor.py`
- 当前实现包含两层能力：
  1. **结构化映射导出**：直接落盘论文符号 ↔ 代码对象表。
  2. **reference selective scan 导出**：按照官方 `selective_scan_ref` 公式生成 `Δ_t / A / B_t / C_t / D / A_t / h_t` 的统计信息或小样本。
- 默认模式是 `stats-only`，避免无控制 dump 大张量。

## 8. 运行命令
### 8.1 默认统计导出
```bash
bash scripts/run_vim_symbol_mapping.sh
```

### 8.2 保存小样本张量
```bash
bash scripts/run_vim_symbol_mapping.sh --export-mode sample-tensor
```

## 9. 导出文件路径
- `results/analysis/stage2_symbol_mapping.json`
- `results/analysis/stage2_tensor_stats.json`
- `results/analysis/stage2_sample_tensors.pt`（仅在 `sample-tensor` 模式下生成）
- 小样本张量导出文件 `stage2_sample_tensors.pt` 属于本地调试产物，因 PR 不支持二进制文件，未纳入版本控制；正式提交仅保留结构化映射与统计结果。

## 10. 当前还缺什么，才可以进入第三步（uniform PTQ baseline）
- 需要在本地成功获得**完整官方 `third_party/Vim` checkout**，并确保相应 `mamba_ssm` 依赖可导入。
- 需要把当前 reference exporter 升级为对真实 Vim `Mamba` 模块的 live hook / wrapper 执行。
- 在完成上述两点之前，本阶段的“公式级映射”已完成，但“真实 Vim 模型实例上的 live 提取”仍受环境阻塞。
