from scripts import local_path
import argparse
import shutil
from pathlib import Path
import json
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def export(base_model_path, lora_model_path, merged_model_path, device, dtype):
    if merged_model_path.exists():
        raise FileExistsError(merged_model_path)
    meta = json.loads((lora_model_path / "training_manifest.json").read_text())
    base_model = AutoModelForCausalLM.from_pretrained(
        local_path(base_model_path), local_files_only=True, torch_dtype=getattr(torch, dtype), device_map={"": device}
    )
    tokenizer = AutoTokenizer.from_pretrained(local_path(base_model_path), local_files_only=True, use_fast=True)
    if meta["base_config"] != [
        base_model.config.model_type,
        base_model.config.hidden_size,
        base_model.config.vocab_size,
        base_model.config.num_hidden_layers,
    ]:
        raise ValueError("Incorrect base architecture")
    model = PeftModel.from_pretrained(base_model, local_path(lora_model_path), local_files_only=True)
    model = model.merge_and_unload(safe_merge=True)
    model.save_pretrained(merged_model_path, safe_serialization=True)
    tokenizer.save_pretrained(merged_model_path)
    shutil.copyfile(
        lora_model_path / "training_manifest.json",
        merged_model_path / "training_manifest.json",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--student", default="models/student")
    p.add_argument("--adapter", type=Path, required=True)
    p.add_argument("--expert", type=Path, required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument(
        "--dtype", default="float32", choices=["float32", "float16", "bfloat16"]
    )
    a = p.parse_args()
    export(a.student, a.adapter, a.expert, a.device, a.dtype)
