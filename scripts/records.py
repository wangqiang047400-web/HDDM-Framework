import json
import re
import hashlib
from decimal import Decimal
from pathlib import Path

TASKS = ("logic", "math", "commonsense", "semantics")


def read(path):
    with Path(path).open(encoding="utf-8-sig") as f:
        result = (
            json.load(f)
            if Path(path).suffix == ".json"
            else [json.loads(line) for line in f if line.strip()]
        )
    if not isinstance(result, list) or not result:
        raise ValueError("Expected nonempty JSON array or JSONL records")
    return result


def identity(row):
    question = " ".join(row["question"].casefold().split())
    if (
        not question
        or not str(row["id"]).strip()
        or not str(row["answer_target"]).strip()
    ):
        raise ValueError("Missing id, question or target")
    return str(row["id"]), hashlib.sha256(question.encode()).hexdigest()


def normalize(s):
    s = str(s).strip()
    if re.fullmatch(r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?", s):
        return Decimal(s.replace(",", ""))
    return s.casefold()


def quality(row, c):
    scores = [float(row[k]) for k in ("Sc", "Sv", "Ss")]
    if not all(0 <= x <= 1 for x in scores):
        raise ValueError("Invalid quality scores")
    return sum(w * x for w, x in zip(c["quality_weights"], scores, strict=True))


def filter_answers(data_list, task, c):
    output_data = []
    ids = set()
    prompts = set()
    for data in data_list:
        if data["task"] != task or data["split"] != "train":
            raise ValueError("Incorrect task or split")
        uid, q = identity(data)
        if uid in ids or q in prompts:
            raise ValueError("Duplicate training input")
        ids.add(uid)
        prompts.add(q)
        answer = data["answer_target"]
        llm_answer = data["teacher_answer"]
        unscored = data.get("difficult") is False and not any(
            k in data for k in ("Sc", "Sv", "Ss")
        )
        score = None if unscored else quality(data, c)
        if (
            normalize(answer) == normalize(llm_answer)
            and data["chain_target"].strip()
            and (unscored or score >= c["threshold"])
        ):
            output_data.append(dict(data, quality=score))
    if not output_data:
        raise ValueError("No verified training records")
    return output_data
