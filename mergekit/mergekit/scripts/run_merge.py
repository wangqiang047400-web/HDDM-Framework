from scripts import local_path
import argparse
import json
import tempfile
from pathlib import Path
import torch
import yaml
from safetensors import safe_open
from transformers import AutoModelForCausalLM, AutoTokenizer
from scripts.records import TASKS
from ..merge_methods.task_adaptive_dynamic_merge import TaskAdaptiveDynamicMerge
from .extract_calibration_features import (
    calibration_inputs,
    extract_calibration_features,
    loss_on_answer,
)


class Expert:
    def __init__(self, root):
        self.index = {}
        for shard in root.glob("*.safetensors"):
            with safe_open(shard, framework="pt", device="cpu") as f:
                for key in f.keys():
                    if key in self.index:
                        raise ValueError("Duplicate checkpoint key")
                    self.index[key] = shard

    def read(self, key):
        with safe_open(self.index[key], framework="pt", device="cpu") as f:
            return f.get_tensor(key)


def main(args):
    if args.output.exists() and (not args.output.is_dir() or any(args.output.iterdir())):
        raise FileExistsError(args.output)
    cfg = yaml.safe_load(args.config.read_text())
    tasks = cfg["models"]
    if tuple(tasks) != TASKS or cfg["merge_method"] != "task_adaptive_dynamic_merge":
        raise ValueError("Incorrect model configuration")
    merger = TaskAdaptiveDynamicMerge(**cfg["merge_params"])
    limit = cfg["calibration"]["max_length"]
    datasets, targets = calibration_inputs(
        tasks, args.experts, args.calibration, cfg["calibration"]["per_task"]
    )
    tokenizer = AutoTokenizer.from_pretrained(local_path(args.student), local_files_only=True, use_fast=True)

    def load(path):
        return AutoModelForCausalLM.from_pretrained(
            local_path(path), local_files_only=True, torch_dtype=getattr(torch, args.dtype), device_map={"": args.device}
        ).eval()

    expert_losses = []
    experts = []
    with torch.no_grad():
        for task in tasks:
            path = args.experts / task
            expert = load(path)
            records = datasets[task]
            expert_losses.append(
                sum(loss_on_answer(expert, tokenizer, r, limit).item() for r in records)
                / len(records)
            )
            del expert
            experts.append(Expert(path))
    base = load(args.student)
    layers = {
        k: m
        for k, m in base.named_modules()
        if k.split(".")[-1] in targets and isinstance(m, torch.nn.Linear)
    }
    if not layers:
        raise ValueError("No adapted linear layers")
    args.work.mkdir(parents=True, exist_ok=True)
    audit = {}
    with tempfile.TemporaryDirectory(dir=args.work) as folder:
        tmp = Path(folder)
        losses, acts = extract_calibration_features(
            base, tokenizer, layers, datasets, limit, tmp
        )
        feedback = torch.tensor(losses) - torch.tensor(expert_losses)
        with torch.no_grad():
            for i, (key, layer) in enumerate(layers.items()):
                w = layer.weight
                weights = torch.stack([e.read(key + ".weight") for e in experts]).to(
                    w.device
                )
                grads = torch.stack(
                    [
                        torch.load(
                            tmp / f"{task}-{i}.pt",
                            map_location="cpu",
                            weights_only=True,
                        )
                        for task in tasks
                    ]
                ).to(w.device)
                X = torch.stack(acts.pop(key)).to(w.device)
                result, audit[key] = merger.merge_tensors(
                    w, weights, X, grads, feedback.to(w.device)
                )
                result = result.to(w.dtype)
                if not result.isfinite().all():
                    raise FloatingPointError(key)
                w.copy_(result)
                del weights, grads, X, result
    args.output.mkdir(parents=True, exist_ok=True)
    base.save_pretrained(args.output, safe_serialization=True)
    tokenizer.save_pretrained(args.output)
    (args.output / "merge_audit.json").write_text(
        json.dumps(
            dict(tasks=tasks, feedback=feedback.tolist(), layers=audit), allow_nan=False
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--student", type=Path, default=Path("models/student"))
    p.add_argument("--experts", type=Path, default=Path("results/experts"))
    p.add_argument("--calibration", type=Path, default=Path("datas/calibration"))
    p.add_argument(
        "--config", type=Path, default=Path("mergekit/task_adaptive_dynamic_merge.yaml")
    )
    p.add_argument("--work", type=Path, default=Path("results/work"))
    p.add_argument("--output", type=Path, default=Path("models/merge"))
    p.add_argument("--device", default="cpu")
    p.add_argument(
        "--dtype", default="float32", choices=["float32", "float16", "bfloat16"]
    )
    main(p.parse_args())
