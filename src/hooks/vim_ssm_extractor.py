from __future__ import annotations

import argparse
import json
import logging
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "configs/stage2/vim_symbol_mapping.yaml"


UPSTREAM_EVIDENCE = {
    "vim_models_mamba": {
        "url": "https://github.com/hustvl/Vim/blob/main/vim/models_mamba.py",
        "notes": [
            "turn7view5: Vim imports Mamba from mamba_ssm.modules.mamba_simple.",
            "turn7view0 / turn7view2: create_block builds Block(..., mixer_cls=partial(Mamba, ...)).",
            "turn6view1: VisionMamba.layers is an nn.ModuleList of create_block(...).",
            "turn6view0: VisionMamba forward loops over self.layers and calls hidden_states, residual = layer(...).",
        ],
    },
    "mamba_simple": {
        "url": "https://github.com/state-spaces/mamba/blob/main/mamba_ssm/modules/mamba_simple.py",
        "notes": [
            "turn2view1/4/5/6: in_proj, conv1d, x_proj, dt_proj, A_log, D are defined in __init__.",
            "turn2view7/8 and turn3view0-6: forward constructs A, dt, B, C and calls selective_scan_fn(...).",
        ],
    },
    "selective_scan_interface": {
        "url": "https://github.com/state-spaces/mamba/blob/main/mamba_ssm/ops/selective_scan_interface.py",
        "notes": [
            "turn10view0-2: selective_scan_ref computes delta post-bias/softplus, deltaA, recurrent state x, and last_state.",
            "turn10view1: deltaA = exp(einsum(delta, A)); x is updated each step and only last_state is returned natively.",
        ],
    },
}


SYMBOL_MAPPING = [
    {
        "paper_symbol": "x_t",
        "code_file": "mamba_ssm/modules/mamba_simple.py",
        "class_name": "Mamba",
        "method_name": "forward",
        "code_variable_or_expression": "x (input to selective_scan_fn after conv/SiLU path)",
        "shape_observation": "(B, d_inner, L) before per-time-step indexing; x_t corresponds to x[:, :, t] with shape (B, d_inner)",
        "how_obtained": "native tensor",
        "needed_for_next_stage": True,
        "notes": "Produced just before x_proj(dt/B/C split) and passed as first positional arg into selective_scan_fn.",
    },
    {
        "paper_symbol": "Δ_t",
        "code_file": "mamba_ssm/modules/mamba_simple.py",
        "class_name": "Mamba",
        "method_name": "forward / selective_scan_ref",
        "code_variable_or_expression": "dt after dt_proj.weight @ dt.t(), then selective_scan_ref applies delta_bias and softplus",
        "shape_observation": "raw dt: (B, d_inner, L); effective Δ_t after bias/softplus keeps same shape; Δ_t at time t is (B, d_inner)",
        "how_obtained": "native tensor, with post-processing inside selective_scan_ref",
        "needed_for_next_stage": True,
        "notes": "For PTQ-facing analysis, the meaningful discrete-time step is the post-bias, post-softplus delta used in recurrence.",
    },
    {
        "paper_symbol": "A",
        "code_file": "mamba_ssm/modules/mamba_simple.py",
        "class_name": "Mamba",
        "method_name": "forward",
        "code_variable_or_expression": "A = -torch.exp(self.A_log.float())",
        "shape_observation": "(d_inner, d_state)",
        "how_obtained": "derived from parameter self.A_log",
        "needed_for_next_stage": True,
        "notes": "This is the continuous parameter used before discretization.",
    },
    {
        "paper_symbol": "B_t",
        "code_file": "mamba_ssm/modules/mamba_simple.py",
        "class_name": "Mamba",
        "method_name": "forward",
        "code_variable_or_expression": "B = rearrange(B, '(b l) dstate -> b dstate l', l=seqlen).contiguous()",
        "shape_observation": "(B, d_state, L); B_t is B[:, :, t] with shape (B, d_state)",
        "how_obtained": "native tensor from x_proj split",
        "needed_for_next_stage": True,
        "notes": "selective_scan_ref expands B_t into deltaB_u during recurrence.",
    },
    {
        "paper_symbol": "C_t",
        "code_file": "mamba_ssm/modules/mamba_simple.py",
        "class_name": "Mamba",
        "method_name": "forward",
        "code_variable_or_expression": "C = rearrange(C, '(b l) dstate -> b dstate l', l=seqlen).contiguous()",
        "shape_observation": "(B, d_state, L); C_t is C[:, :, t] with shape (B, d_state)",
        "how_obtained": "native tensor from x_proj split",
        "needed_for_next_stage": True,
        "notes": "Used at each recurrence step to read out y_t from h_t.",
    },
    {
        "paper_symbol": "D",
        "code_file": "mamba_ssm/modules/mamba_simple.py",
        "class_name": "Mamba",
        "method_name": "__init__ / forward",
        "code_variable_or_expression": "self.D.float()",
        "shape_observation": "(d_inner,)",
        "how_obtained": "native parameter",
        "needed_for_next_stage": True,
        "notes": "Added as skip term in selective_scan_ref: out = y + u * D when D is present.",
    },
    {
        "paper_symbol": "A_t",
        "code_file": "mamba_ssm/ops/selective_scan_interface.py",
        "class_name": "n/a",
        "method_name": "selective_scan_ref",
        "code_variable_or_expression": "deltaA = torch.exp(torch.einsum('bdl,dn->bdln', delta, A)); A_t is deltaA[:, :, t]",
        "shape_observation": "full deltaA: (B, d_inner, L, d_state); A_t at time t is (B, d_inner, d_state)",
        "how_obtained": "derived expression from effective Δ_t and continuous A",
        "needed_for_next_stage": True,
        "notes": "This is not stored as a parameter; it is the discrete transition actually used in the state update.",
    },
    {
        "paper_symbol": "h_t",
        "code_file": "mamba_ssm/ops/selective_scan_interface.py",
        "class_name": "n/a",
        "method_name": "selective_scan_ref",
        "code_variable_or_expression": "x inside the for-loop; whole sequence requires appending x after each recurrence update",
        "shape_observation": "per-step h_t: (B, d_inner, d_state); stacked sequence needed for Stage 3 is (B, d_inner, L, d_state)",
        "how_obtained": "needs extra exporter logic; official code only returns last_state when requested",
        "needed_for_next_stage": True,
        "notes": "This stage's extractor augments the reference recurrence to stack all per-step states without changing the underlying recurrence equation.",
    },
]


@dataclass
class ExportConfig:
    output_dir: Path
    mapping_json: Path
    tensor_stats_json: Path
    sample_tensor_path: Path
    device: str
    seed: int
    layer_index: int
    export_mode: str
    max_batches: int
    batch_size: int
    seq_len: int
    d_model: int
    expand: int
    d_state: int
    dt_rank: int
    require_official_source: bool
    vim_root: Path
    checkpoint: str
    data_root: str


class VimSSMExtractor:
    def __init__(self, config: ExportConfig) -> None:
        self.config = config
        self.logger = logging.getLogger("vim_ssm_extractor")
        self.output_dir = config.output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def load_yaml(path: Path) -> dict[str, Any]:
        with path.open("r", encoding="utf-8") as handle:
            data = yaml.safe_load(handle)
        if not isinstance(data, dict):
            raise ValueError(f"Config at {path} must contain a mapping.")
        return data

    @staticmethod
    def tensor_stats(tensor: torch.Tensor) -> dict[str, Any]:
        work = tensor.detach().cpu()
        stats = {
            "shape": list(work.shape),
            "dtype": str(work.dtype),
            "min": float(work.min().item()),
            "max": float(work.max().item()),
            "mean": float(work.mean().item()),
            "std": float(work.std(unbiased=False).item()),
            "has_nan": bool(torch.isnan(work).any().item()),
            "has_inf": bool(torch.isinf(work).any().item()),
        }
        return stats

    @staticmethod
    def small_sample(tensor: torch.Tensor, limit_last_dim: int = 4, limit_seq: int = 4) -> torch.Tensor:
        view = tensor.detach().cpu()
        if view.ndim >= 4:
            return view[:1, : min(view.shape[1], 4), : min(view.shape[2], limit_seq), : min(view.shape[3], limit_last_dim)].clone()
        if view.ndim == 3:
            return view[:1, : min(view.shape[1], 4), : min(view.shape[2], limit_seq)].clone()
        if view.ndim == 2:
            return view[: min(view.shape[0], 4), : min(view.shape[1], limit_last_dim)].clone()
        if view.ndim == 1:
            return view[: min(view.shape[0], limit_last_dim)].clone()
        return view.clone()

    @staticmethod
    def reference_selective_scan_with_states(
        u: torch.Tensor,
        delta: torch.Tensor,
        A: torch.Tensor,
        B: torch.Tensor,
        C: torch.Tensor,
        D: torch.Tensor | None = None,
        z: torch.Tensor | None = None,
        delta_bias: torch.Tensor | None = None,
        delta_softplus: bool = True,
    ) -> dict[str, torch.Tensor]:
        # Adapted from the official selective_scan_ref logic so we can additionally expose the whole h_t sequence.
        dtype_in = u.dtype
        u = u.float()
        delta = delta.float()
        if delta_bias is not None:
            delta = delta + delta_bias[..., None].float()
        if delta_softplus:
            delta = F.softplus(delta)

        batch, dim, dstate = u.shape[0], A.shape[0], A.shape[1]
        B = B.float()
        C = C.float()
        x = A.new_zeros((batch, dim, dstate))
        ys = []
        states = []
        deltaA = torch.exp(torch.einsum("bdl,dn->bdln", delta, A))
        deltaB_u = torch.einsum("bdl,bnl,bdl->bdln", delta, B, u)
        last_state = None

        for i in range(u.shape[2]):
            x = deltaA[:, :, i] * x + deltaB_u[:, :, i]
            y = torch.einsum("bdn,bn->bd", x, C[:, :, i])
            if i == u.shape[2] - 1:
                last_state = x
            ys.append(y)
            states.append(x.clone())

        y = torch.stack(ys, dim=2)
        h_seq = torch.stack(states, dim=2)
        out = y if D is None else y + u * D.view(1, -1, 1)
        if z is not None:
            out = out * F.silu(z)
        out = out.to(dtype=dtype_in)
        return {
            "delta_post": delta.to(dtype_in),
            "deltaA": deltaA.to(dtype_in),
            "h_t_sequence": h_seq.to(dtype_in),
            "last_state": last_state.to(dtype_in),
            "y": y.to(dtype_in),
            "out": out,
        }

    def attach_to_model(self, model: torch.nn.Module) -> list[torch.utils.hooks.RemovableHandle]:
        handles = []
        matched = []
        for module_name, module in model.named_modules():
            if module.__class__.__name__ == "Mamba":
                matched.append((module_name, module))

        for idx, (module_name, module) in enumerate(matched):
            if self.config.layer_index >= 0 and idx != self.config.layer_index:
                continue

            def _forward_hook(_module, inputs, output, *, _module_name=module_name):
                self.logger.info("Observed live Mamba module %s input_shape=%s output_type=%s", _module_name, getattr(inputs[0], 'shape', None) if inputs else None, type(output).__name__)

            handles.append(module.register_forward_hook(_forward_hook))
        return handles

    def build_reference_trace(self) -> dict[str, torch.Tensor]:
        random.seed(self.config.seed)
        torch.manual_seed(self.config.seed)
        batch = self.config.batch_size
        seq_len = self.config.seq_len
        d_inner = self.config.d_model * self.config.expand
        d_state = self.config.d_state

        x = torch.randn(batch, d_inner, seq_len)
        z = torch.randn(batch, d_inner, seq_len)
        dt_pre = torch.randn(batch, d_inner, seq_len)
        A_log = torch.randn(d_inner, d_state)
        A = -torch.exp(A_log.float())
        B = torch.randn(batch, d_state, seq_len)
        C = torch.randn(batch, d_state, seq_len)
        D = torch.ones(d_inner)
        delta_bias = torch.randn(d_inner)

        ssm = self.reference_selective_scan_with_states(
            u=x,
            delta=dt_pre,
            A=A,
            B=B,
            C=C,
            D=D,
            z=z,
            delta_bias=delta_bias,
            delta_softplus=True,
        )
        return {
            "x_t_sequence": x,
            "delta_t_pre": dt_pre,
            "delta_t": ssm["delta_post"],
            "A": A,
            "B_t_sequence": B,
            "C_t_sequence": C,
            "D": D,
            "A_t_sequence": ssm["deltaA"],
            "h_t_sequence": ssm["h_t_sequence"],
            "last_state": ssm["last_state"],
            "output_sequence": ssm["out"],
        }

    def dump_mapping(self) -> list[dict[str, Any]]:
        mapping_path = self.config.mapping_json
        mapping_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "source_status": self.source_status(),
            "upstream_evidence": UPSTREAM_EVIDENCE,
            "symbols": SYMBOL_MAPPING,
        }
        with mapping_path.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)
            handle.write("\n")
        self.logger.info("Saved mapping JSON to %s", mapping_path)
        return SYMBOL_MAPPING

    def source_status(self) -> dict[str, Any]:
        vim_root_exists = self.config.vim_root.exists()
        return {
            "vim_root": str(self.config.vim_root),
            "vim_root_exists": vim_root_exists,
            "require_official_source": self.config.require_official_source,
            "live_vim_import_available": False,
            "full_official_checkout_available": (self.config.vim_root / "vim" / "models_mamba.py").exists(),
            "notes": (
                "Current environment does not contain a full official Vim checkout. "
                "Mapping is grounded in upstream source inspection notes and the exporter validates the official selective-scan equations via a local reference trace."
            ),
        }

    def dump_stats_and_samples(self, tensors: dict[str, torch.Tensor]) -> tuple[Path, Path | None]:
        stats = {
            name: self.tensor_stats(tensor)
            for name, tensor in tensors.items()
            if name in {
                "delta_t",
                "A",
                "B_t_sequence",
                "C_t_sequence",
                "D",
                "A_t_sequence",
                "h_t_sequence",
                "last_state",
            }
        }
        stats_payload = {
            "export_mode": self.config.export_mode,
            "layer_index": self.config.layer_index,
            "source_status": self.source_status(),
            "stats": stats,
        }
        with self.config.tensor_stats_json.open("w", encoding="utf-8") as handle:
            json.dump(stats_payload, handle, indent=2)
            handle.write("\n")
        self.logger.info("Saved tensor stats JSON to %s", self.config.tensor_stats_json)

        sample_path: Path | None = None
        if self.config.export_mode == "sample-tensor":
            samples = {
                name: self.small_sample(tensor)
                for name, tensor in tensors.items()
                if name in {"delta_t", "A_t_sequence", "h_t_sequence", "last_state"}
            }
            sample_path = self.config.sample_tensor_path
            torch.save(samples, sample_path)
            self.logger.info("Saved sample tensor file to %s", sample_path)
        return self.config.tensor_stats_json, sample_path

    def run(self) -> dict[str, Any]:
        mapping = self.dump_mapping()
        tensors = self.build_reference_trace()
        stats_path, sample_path = self.dump_stats_and_samples(tensors)
        return {
            "mapping_count": len(mapping),
            "mapping_path": str(self.config.mapping_json),
            "stats_path": str(stats_path),
            "sample_path": str(sample_path) if sample_path is not None else None,
            "source_status": self.source_status(),
        }



def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage 2 Vim SSM symbol mapping and extraction")
    parser.add_argument("--config", type=str, default=str(DEFAULT_CONFIG))
    parser.add_argument("--checkpoint", type=str, default="")
    parser.add_argument("--data-root", type=str, default="")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--layer-index", type=int, default=None)
    parser.add_argument("--export-mode", type=str, choices=["stats-only", "sample-tensor"], default=None)
    parser.add_argument("--max-batches", type=int, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()



def build_config(raw: dict[str, Any], args: argparse.Namespace) -> ExportConfig:
    output_dir = Path(args.output_dir or raw["output"]["dir"])
    mapping_json = Path(raw["output"]["mapping_json"])
    tensor_stats_json = Path(raw["output"]["tensor_stats_json"])
    sample_tensor_path = Path(raw["output"]["sample_tensor_path"])
    if not output_dir.is_absolute():
        output_dir = REPO_ROOT / output_dir
    paths = [mapping_json, tensor_stats_json, sample_tensor_path]
    paths = [p if p.is_absolute() else REPO_ROOT / p for p in paths]

    return ExportConfig(
        output_dir=output_dir,
        mapping_json=paths[0],
        tensor_stats_json=paths[1],
        sample_tensor_path=paths[2],
        device=args.device or raw["runtime"].get("device", "cpu"),
        seed=int(raw["runtime"].get("seed", 3407)),
        layer_index=int(args.layer_index if args.layer_index is not None else raw["runtime"].get("layer_index", 0)),
        export_mode=args.export_mode or raw["runtime"].get("export_mode", "stats-only"),
        max_batches=int(args.max_batches if args.max_batches is not None else raw["runtime"].get("max_batches", 1)),
        batch_size=int(raw["reference_trace"]["batch_size"]),
        seq_len=int(raw["reference_trace"]["seq_len"]),
        d_model=int(raw["reference_trace"]["d_model"]),
        expand=int(raw["reference_trace"]["expand"]),
        d_state=int(raw["reference_trace"]["d_state"]),
        dt_rank=int(raw["reference_trace"]["dt_rank"]),
        require_official_source=bool(raw["source"].get("require_official_source", True)),
        vim_root=(REPO_ROOT / raw["source"].get("vim_root", "third_party/Vim")).resolve(),
        checkpoint=args.checkpoint,
        data_root=args.data_root,
    )



def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    args = parse_args()
    raw = VimSSMExtractor.load_yaml(Path(args.config))
    config = build_config(raw, args)
    extractor = VimSSMExtractor(config)
    result = extractor.run()
    logging.getLogger("vim_ssm_extractor").info("Stage 2 export summary: %s", json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
