from __future__ import annotations

import argparse
import importlib
import json
import logging
import random
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets as tv_datasets
from torchvision import transforms
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "configs/stage1/vim_s_fp.yaml"
DEFAULT_METRICS_NAME = "vim_s_fp_metrics.json"


class DryRunFallbackModel(nn.Module):
    def __init__(self, image_size: int, num_classes: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(3, num_classes),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.net(inputs)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage 1 Vim-S floating-point evaluation runner")
    parser.add_argument("--config", type=str, default=str(DEFAULT_CONFIG), help="Path to YAML config")
    parser.add_argument("--checkpoint", type=str, default=None, help="Checkpoint path override")
    parser.add_argument("--data-root", type=str, default=None, help="Dataset root override")
    parser.add_argument("--device", type=str, default=None, help="Device override, e.g. cuda or cpu")
    parser.add_argument("--batch-size", type=int, default=None, help="Validation batch size override")
    parser.add_argument("--num-workers", type=int, default=None, help="Dataloader workers override")
    parser.add_argument("--output-dir", type=str, default=None, help="Base output directory override")
    parser.add_argument("--vim-root", type=str, default=None, help="Path to an official Vim checkout override")
    parser.add_argument("--metrics-path", type=str, default=None, help="Metrics JSON path override")
    parser.add_argument("--dry-run", action="store_true", help="Use torchvision FakeData instead of a real dataset")
    parser.add_argument("--max-batches", type=int, default=None, help="Stop after N validation batches")
    return parser.parse_args()


def load_config(config_path: Path) -> dict[str, Any]:
    with config_path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError(f"Config file {config_path} must contain a mapping.")
    return config


def merge_overrides(config: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    merged = json.loads(json.dumps(config))
    if args.checkpoint is not None:
        merged["paths"]["checkpoint"] = args.checkpoint
    if args.data_root is not None:
        merged["data"]["root"] = args.data_root
    if args.device is not None:
        merged["runtime"]["device"] = args.device
    if args.batch_size is not None:
        merged["data"]["batch_size"] = args.batch_size
    if args.num_workers is not None:
        merged["data"]["num_workers"] = args.num_workers
    if args.output_dir is not None:
        merged["paths"]["output_dir"] = args.output_dir
    if args.vim_root is not None:
        merged["paths"]["vim_root"] = args.vim_root
    if args.metrics_path is not None:
        merged.setdefault("paths", {})["metrics_path"] = args.metrics_path
    if args.max_batches is not None:
        merged["runtime"]["max_batches"] = args.max_batches
    if args.dry_run:
        merged["runtime"]["dry_run"] = True
    return merged


def resolve_path(path_str: str | None) -> str:
    if not path_str:
        return ""
    path = Path(path_str)
    if not path.is_absolute():
        path = REPO_ROOT / path
    return str(path.resolve())


def prepare_output_paths(config: dict[str, Any]) -> tuple[Path, Path]:
    output_dir = Path(resolve_path(config["paths"].get("output_dir", "results")))
    metrics_dir = Path(resolve_path(config["paths"].get("metrics_dir", str(output_dir / "metrics"))))
    metrics_path = config["paths"].get("metrics_path")
    if metrics_path:
        metrics_file = Path(resolve_path(metrics_path))
    else:
        metrics_file = metrics_dir / DEFAULT_METRICS_NAME
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_file.parent.mkdir(parents=True, exist_ok=True)
    return output_dir, metrics_file


def configure_logging() -> logging.Logger:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    return logging.getLogger("vim_runner")


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def select_device(device_name: str) -> torch.device:
    if device_name.startswith("cuda") and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(device_name)


def bootstrap_vim(vim_root: Path) -> tuple[Any, Any]:
    if not vim_root.exists():
        raise FileNotFoundError(
            f"Vim source tree not found at {vim_root}. Run `bash environment/install.sh` or place the official repo there."
        )

    vim_root_str = str(vim_root)
    vim_pkg_str = str(vim_root / "vim")
    for candidate in [vim_root_str, vim_pkg_str]:
        if candidate not in sys.path:
            sys.path.insert(0, candidate)

    datasets_mod = importlib.import_module("vim.datasets")
    importlib.import_module("vim.models_mamba")
    return datasets_mod, importlib.import_module("timm.models")


def make_vim_dataset_args(config: dict[str, Any], data_root: str) -> SimpleNamespace:
    return SimpleNamespace(
        data_set="IMNET",
        data_path=data_root,
        input_size=config["data"]["image_size"],
        eval_crop_ratio=config["data"].get("eval_crop_ratio", 0.875),
        color_jitter=None,
        aa=None,
        train_interpolation="bicubic",
        reprob=0.0,
        remode="pixel",
        recount=1,
        inat_category="name",
    )


def build_eval_dataset(config: dict[str, Any], dry_run: bool, logger: logging.Logger) -> tuple[torch.utils.data.Dataset, str]:
    data_root = resolve_path(config["data"].get("root", ""))
    image_size = config["data"]["image_size"]

    if dry_run:
        transform = transforms.Compose(
            [
                transforms.Resize(image_size),
                transforms.CenterCrop(image_size),
                transforms.ToTensor(),
                transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ]
        )
        dataset = tv_datasets.FakeData(size=32, image_size=(3, image_size, image_size), num_classes=1000, transform=transform)
        return dataset, "torchvision.datasets.FakeData"

    if not data_root:
        raise ValueError("A real evaluation run requires `data.root` in config or `--data-root` on the command line.")

    datasets_mod, _ = bootstrap_vim(Path(resolve_path(config["paths"].get("vim_root", "third_party/Vim"))))
    args = make_vim_dataset_args(config, data_root)
    dataset, _ = datasets_mod.build_dataset(is_train=False, args=args)
    logger.info("Built Vim validation dataset from %s", data_root)
    return dataset, type(dataset).__name__


def build_model(
    config: dict[str, Any],
    device: torch.device,
    logger: logging.Logger,
    dry_run: bool,
) -> tuple[nn.Module, str]:
    vim_root = Path(resolve_path(config["paths"].get("vim_root", "third_party/Vim")))
    model_name = config["model"]["name"]
    num_classes = config["model"].get("num_classes", 1000)
    image_size = config["data"]["image_size"]

    try:
        _, timm_models = bootstrap_vim(vim_root)
        create_model = getattr(timm_models, "create_model")
        model = create_model(model_name, pretrained=False, num_classes=num_classes, img_size=image_size)
        model.to(device)
        logger.info("Built Vim model `%s` on %s", model_name, device)
        return model, "official_vim"
    except Exception as exc:
        if not dry_run:
            raise
        logger.warning(
            "Falling back to a local dry-run model because official Vim bootstrap failed: %s",
            exc,
        )
        model = DryRunFallbackModel(image_size=image_size, num_classes=num_classes).to(device)
        logger.info("Built local dry-run fallback model on %s", device)
        return model, "dry_run_fallback"


def strip_prefix(state_dict: dict[str, Any]) -> dict[str, Any]:
    cleaned = {}
    for key, value in state_dict.items():
        new_key = key
        for prefix in ("module.", "model."):
            if new_key.startswith(prefix):
                new_key = new_key[len(prefix):]
        cleaned[new_key] = value
    return cleaned


def load_checkpoint(model: nn.Module, checkpoint_path: str, logger: logging.Logger) -> dict[str, Any]:
    checkpoint_path = resolve_path(checkpoint_path)
    if not checkpoint_path:
        logger.warning("No checkpoint provided. The run will use randomly initialized weights, so metrics are not meaningful.")
        return {"loaded": False, "path": "", "missing_keys": [], "unexpected_keys": []}

    checkpoint_file = Path(checkpoint_path)
    if not checkpoint_file.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_file}")

    checkpoint = torch.load(checkpoint_file, map_location="cpu")
    state_dict = checkpoint
    if isinstance(checkpoint, dict):
        for key in ("model", "state_dict"):
            if key in checkpoint and isinstance(checkpoint[key], dict):
                state_dict = checkpoint[key]
                break
    if not isinstance(state_dict, dict):
        raise ValueError(f"Unsupported checkpoint format in {checkpoint_file}")

    state_dict = strip_prefix(state_dict)
    load_result = model.load_state_dict(state_dict, strict=False)
    logger.info("Loaded checkpoint %s", checkpoint_file)
    if load_result.missing_keys:
        logger.warning("Missing keys when loading checkpoint: %s", load_result.missing_keys[:10])
    if load_result.unexpected_keys:
        logger.warning("Unexpected keys when loading checkpoint: %s", load_result.unexpected_keys[:10])
    return {
        "loaded": True,
        "path": str(checkpoint_file),
        "missing_keys": list(load_result.missing_keys),
        "unexpected_keys": list(load_result.unexpected_keys),
    }


def evaluate(
    model: nn.Module,
    data_loader: DataLoader,
    device: torch.device,
    max_batches: int | None,
    print_freq: int,
    logger: logging.Logger,
) -> dict[str, float | int]:
    criterion = nn.CrossEntropyLoss()
    model.eval()

    total_samples = 0
    loss_sum = 0.0
    top1_sum = 0.0
    top5_sum = 0.0
    start_time = time.time()

    with torch.inference_mode():
        for batch_idx, (images, targets) in enumerate(data_loader):
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            logits = model(images)
            loss = criterion(logits, targets)
            acc1, acc5 = accuracy(logits, targets, topk=(1, 5))
            batch_size = images.size(0)

            total_samples += batch_size
            loss_sum += loss.item() * batch_size
            top1_sum += acc1.item() * batch_size
            top5_sum += acc5.item() * batch_size

            if batch_idx % max(print_freq, 1) == 0:
                logger.info(
                    "eval step=%d/%s loss=%.4f top1=%.3f top5=%.3f",
                    batch_idx,
                    len(data_loader) - 1,
                    loss.item(),
                    acc1.item(),
                    acc5.item(),
                )

            if max_batches is not None and batch_idx + 1 >= max_batches:
                logger.info("Stopping early after %d batches due to max_batches=%d", batch_idx + 1, max_batches)
                break

    elapsed = time.time() - start_time
    if total_samples == 0:
        raise RuntimeError("Evaluation produced zero samples.")

    metrics: dict[str, float | int] = {
        "loss": loss_sum / total_samples,
        "top1": top1_sum / total_samples,
        "top5": top5_sum / total_samples,
        "num_samples": total_samples,
        "elapsed_seconds": elapsed,
    }
    logger.info(
        "Evaluation finished: loss=%.4f top1=%.3f top5=%.3f samples=%d elapsed=%.2fs",
        metrics["loss"],
        metrics["top1"],
        metrics["top5"],
        metrics["num_samples"],
        metrics["elapsed_seconds"],
    )
    return metrics


def accuracy(output: torch.Tensor, target: torch.Tensor, topk: tuple[int, ...] = (1,)) -> list[torch.Tensor]:
    maxk = min(max(topk), output.size(1))
    _, pred = output.topk(maxk, 1, True, True)
    pred = pred.t()
    correct = pred.eq(target.view(1, -1).expand_as(pred))

    results = []
    for k in topk:
        k = min(k, output.size(1))
        correct_k = correct[:k].reshape(-1).float().sum(0)
        results.append(correct_k.mul_(100.0 / target.size(0)))
    return results


def run() -> int:
    args = parse_args()
    config = merge_overrides(load_config(Path(args.config)), args)
    output_dir, metrics_path = prepare_output_paths(config)
    logger = configure_logging()
    set_seed(config["runtime"].get("seed", 3407))

    requested_device = config["runtime"].get("device", "cuda")
    device = select_device(requested_device)
    if requested_device.startswith("cuda") and device.type != "cuda":
        logger.warning("CUDA requested but unavailable; falling back to CPU.")

    dry_run = bool(config["runtime"].get("dry_run", False))
    dataset, dataset_name = build_eval_dataset(config, dry_run=dry_run, logger=logger)
    loader_num_workers = config["data"]["num_workers"]
    if dry_run and loader_num_workers != 0:
        logger.warning("Overriding num_workers=%d to 0 for dry-run stability.", loader_num_workers)
        loader_num_workers = 0

    loader = DataLoader(
        dataset,
        batch_size=config["data"]["batch_size"],
        shuffle=False,
        num_workers=loader_num_workers,
        pin_memory=device.type == "cuda",
    )
    model, model_source = build_model(config, device, logger, dry_run=dry_run)
    checkpoint_info = load_checkpoint(model, config["paths"].get("checkpoint", ""), logger)

    logger.info("Run configuration: model_variant=%s", config["model"].get("variant", "unknown"))
    logger.info("checkpoint=%s", checkpoint_info["path"] or "<none>")
    logger.info("data_root=%s", resolve_path(config["data"].get("root", "")) or "<dry-run>")
    logger.info("dataset=%s dry_run=%s", dataset_name, dry_run)
    logger.info("model_source=%s", model_source)
    logger.info("vim_root=%s", resolve_path(config["paths"].get("vim_root", "third_party/Vim")))
    logger.info("device=%s batch_size=%d num_workers=%d", device, config["data"]["batch_size"], loader_num_workers)

    metrics = evaluate(
        model=model,
        data_loader=loader,
        device=device,
        max_batches=config["runtime"].get("max_batches"),
        print_freq=config["runtime"].get("print_freq", 10),
        logger=logger,
    )

    payload = {
        "stage": config.get("stage", "stage1_fp_baseline"),
        "model": config["model"],
        "data": {
            "root": resolve_path(config["data"].get("root", "")),
            "dataset_name": dataset_name,
            "image_size": config["data"]["image_size"],
            "batch_size": config["data"]["batch_size"],
            "num_workers": loader_num_workers,
            "dry_run": dry_run,
        },
        "runtime": {
            "device": str(device),
            "seed": config["runtime"].get("seed", 3407),
            "max_batches": config["runtime"].get("max_batches"),
            "output_dir": str(output_dir),
            "vim_root": resolve_path(config["paths"].get("vim_root", "third_party/Vim")),
        },
        "checkpoint": checkpoint_info,
        "model_source": model_source,
        "metrics": metrics,
    }
    with metrics_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")
    logger.info("Saved metrics JSON to %s", metrics_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(run())
