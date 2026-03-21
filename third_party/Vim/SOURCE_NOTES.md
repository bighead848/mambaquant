# Official Vim / Mamba source access notes for Stage 2

This workspace could not clone `https://github.com/hustvl/Vim.git` directly because the container returned `CONNECT tunnel failed, response 403` during `bash environment/install.sh`.

To avoid guessing internal names, Stage 2 symbol mapping in this repository was grounded in direct inspection of the official upstream source files via GitHub web pages:

- `https://github.com/hustvl/Vim/blob/main/vim/models_mamba.py`
- `https://github.com/state-spaces/mamba/blob/main/mamba_ssm/modules/mamba_simple.py`
- `https://github.com/state-spaces/mamba/blob/main/mamba_ssm/ops/selective_scan_interface.py`

Key source facts used by the extractor/report:

1. `vim/models_mamba.py`
   - imports `Mamba` from `mamba_ssm.modules.mamba_simple`
   - `create_block(...)` builds `Block(..., mixer_cls=partial(Mamba, ...))`
   - `VisionMamba.layers` is an `nn.ModuleList` of these blocks
   - `VisionMamba` forward loops over `self.layers` and calls `hidden_states, residual = layer(...)`

2. `mamba_ssm/modules/mamba_simple.py`
   - defines `self.x_proj`, `self.dt_proj`, `self.A_log`, `self.D`
   - inside `forward`, computes:
     - `A = -torch.exp(self.A_log.float())`
     - `x_dbl = self.x_proj(...)`
     - `dt, B, C = torch.split(...)`
     - `y = selective_scan_fn(x, dt, A, B, C, self.D.float(), z=z, delta_bias=self.dt_proj.bias.float(), ...)`

3. `mamba_ssm/ops/selective_scan_interface.py`
   - `selective_scan_ref(...)` computes:
     - effective `delta` after bias + softplus
     - `deltaA = torch.exp(torch.einsum('bdl,dn->bdln', delta, A))`
     - recurrent state update `x = deltaA[:, :, i] * x + deltaB_u[:, :, i]`
   - official code returns only `last_state`, not the entire `h_t` sequence
   - Stage 2 extractor therefore appends every recurrent `x` into a stacked `h_t_sequence`

This file is a provenance note only; it is not intended to replace a full upstream checkout.
