from scripts import local_path
import argparse
import json
import re
import tempfile
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from .records import TASKS, read, identity


def build_prompt(question):
    return (
        "Solve the following problem. Give a concise step-by-step explanation followed by a separate last line starting with Answer: and containing only the option letter, yes/no, or the final numeric value. Do not repeat the question.\nQuestion: "
        + question
        + "\nReasoning:\n"
    )


def load_model(path, device, dtype):
    tokenizer = AutoTokenizer.from_pretrained(local_path(path), local_files_only=True, use_fast=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        local_path(path), local_files_only=True,
        torch_dtype=getattr(torch, dtype),
        device_map="auto" if device == "auto" else {"": device},
    ).eval()
    return model, tokenizer


@torch.inference_mode()
def generate_with_hf(model, tokenizer, prompts, max_tokens):
    chat = bool(tokenizer.chat_template)
    if chat:
        prompts = [
            tokenizer.apply_chat_template(
                [{"role": "user", "content": p}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            for p in prompts
        ]
    inputs = tokenizer(
        prompts, return_tensors="pt", padding=True, add_special_tokens=not chat
    )
    inputs = {
        k: v.to(model.get_input_embeddings().weight.device)
        for k, v in inputs.items()
        if k in ("input_ids", "attention_mask")
    }
    n = inputs["input_ids"].shape[1]
    if n + max_tokens > getattr(model.config, "max_position_embeddings", 10**9):
        raise ValueError("Prompt and generation budget exceed the context window")
    outputs = model.generate(
        **inputs,
        max_new_tokens=max_tokens,
        do_sample=False,
        pad_token_id=tokenizer.pad_token_id,
    )
    return tokenizer.batch_decode(
        outputs[:, n:], skip_special_tokens=True, clean_up_tokenization_spaces=False
    )


def extract_final_answer(text):
    text = text.rsplit("</think>", 1)[-1].strip()
    chain, _, final = text.rpartition("\n")
    match = re.fullmatch(r"\s*(?:final\s+)?answer\s*[:：]\s*(.+)", final, re.I)
    if not match or not chain.strip():
        return None
    answer = match[1].strip().strip("*").strip().removesuffix(".")
    answer = re.sub(r"^\\boxed\{([^{}]+)\}$", r"\1", answer)
    if not answer.strip():
        return None
    return chain.strip(), answer.strip()


def raw_inputs(path, task):
    rows = []
    ids = set()
    questions = set()
    for item in read(path):
        if item.get("task", task) != task or item.get("split", "train") != "train":
            raise ValueError("Only matching training records are allowed")
        question = item.get("question", item.get("problem"))
        answer = item.get("answer_target", item.get("answer"))
        if not isinstance(question, str) or answer is None:
            raise ValueError("Missing question or answer")
        row = dict(
            id=item.get("id", f"{task}-{len(rows)}"),
            question=question.strip(),
            answer_target=str(answer).strip(),
            task=task,
            split="train",
            difficult=item.get("difficult", True),
        )
        if type(row["difficult"]) is not bool:
            raise ValueError("difficult must be a JSON boolean")
        uid, q = identity(row)
        if uid in ids or q in questions:
            raise ValueError("Duplicate input")
        ids.add(uid)
        questions.add(q)
        rows.append(row)
    return rows


def write_records(path, rows):
    if not rows:
        raise ValueError(
            "No usable outputs. Inspect model output format and generation limit."
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    with tempfile.TemporaryDirectory(dir=path.parent) as folder:
        temp = Path(folder) / path.name
        with temp.open("x", encoding="utf8") as f:
            for row in rows:
                print(json.dumps(row, ensure_ascii=False, allow_nan=False), file=f)
        temp.replace(path)


def arguments(stage):
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, default=Path("models") / stage)
    p.add_argument("--data", type=Path, default=Path("datas"))
    p.add_argument("--output", type=Path, default=Path("results"))
    p.add_argument("--task", choices=TASKS)
    p.add_argument("--device", default="auto")
    p.add_argument(
        "--dtype", choices=["float32", "bfloat16", "float16"], default="float32"
    )
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument(
        "--max-tokens", type=int, default=1024 if stage == "teacher" else 128
    )
    p.add_argument(
        "--config", type=Path, default=Path("scripts/hierarchical_distillation.yaml")
    )
    a = p.parse_args()
    if min(a.batch_size, a.max_tokens) < 1:
        p.error("Positive batch size and generation budget required")
    return a


def main():
    a = arguments("teacher")
    pair = None
    for task in ([a.task] if a.task else TASKS):
        out = a.output / "candidates" / (task + ".jsonl")
        if out.exists():
            raise FileExistsError(out)
        path = a.data / "raw" / (task + ".jsonl")
        rows = raw_inputs(path if path.is_file() else path.with_suffix(".json"), task)
        if pair is None:
            pair = load_model(a.model, a.device, a.dtype)
        result = []
        for i in range(0, len(rows), a.batch_size):
            batch = rows[i : i + a.batch_size]
            texts = generate_with_hf(
                *pair, [build_prompt(r["question"]) for r in batch], a.max_tokens
            )
            for row, text in zip(batch, texts, strict=True):
                parsed = extract_final_answer(text)
                if parsed:
                    result.append(
                        dict(row, chain_target=parsed[0], teacher_answer=parsed[1])
                    )
        print(task, "parsed", len(result), "of", len(rows))
        write_records(out, result)


if __name__ == "__main__":
    main()
