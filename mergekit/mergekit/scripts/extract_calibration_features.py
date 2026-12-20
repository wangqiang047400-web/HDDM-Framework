import json
import torch
from torch.utils.data import Dataset
from torch.nn import functional as F
from scripts.records import identity


class JsonlPromptDataset(Dataset):
    def __init__(self, path):
        with open(path, encoding="utf-8-sig") as f:
            lines = [json.loads(l) for l in f if l.strip()]
        self.items = lines

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        return self.items[idx]


def calibration_inputs(tasks, experts, folder, count):
    ids = set()
    questions = set()
    targets = None

    def register(key):
        uid, q = key
        if uid in ids or q in questions:
            raise ValueError("Duplicate or overlapping record")
        ids.add(uid)
        questions.add(q)

    for task in tasks:
        info = json.loads((experts / task / "training_manifest.json").read_text())
        if info["task"] != task or (targets is not None and info["targets"] != targets):
            raise ValueError("Expert mismatch")
        targets = info["targets"]
        for key in info["records"]:
            register(key)
    datasets = {}
    for task in tasks:
        records = JsonlPromptDataset(folder / (task + ".jsonl"))
        if len(records) != count or not count:
            raise ValueError("Unexpected calibration size")
        for record in records:
            if record["split"] != "calibration" or record["task"] != task:
                raise ValueError("Incorrect calibration split")
            register(identity(record))
        datasets[task] = records
    return datasets, targets


def loss_on_answer(model, tokenizer, row, limit):
    q = tokenizer.encode(
        "Question: " + row["question"].strip() + "\nAnswer: ", add_special_tokens=False
    )
    a = tokenizer.encode(str(row["answer_target"]).strip(), add_special_tokens=False)
    if not q or not a or len(q + a) > limit:
        raise ValueError("Invalid answer or prompt length")
    ids = torch.tensor([q + a], device=model.get_input_embeddings().weight.device)
    logits = model(input_ids=ids, use_cache=False).logits
    return F.cross_entropy(logits[0, len(q) - 1 : -1].float(), ids[0, len(q) :])


def extract_calibration_features(model, tokenizer, layers, datasets, limit, folder):
    model.eval().requires_grad_(False)
    activations = {key: [] for key in layers}

    def capture(key):
        def hook(module, args):
            activations[key].append(args[0].detach().float().mean((0, 1)).cpu())

        return hook

    hooks = []
    losses = []
    try:
        for key, layer in layers.items():
            layer.weight.requires_grad_(True)
            hooks.append(layer.register_forward_pre_hook(capture(key)))
        for task, records in datasets.items():
            model.zero_grad(set_to_none=True)
            total = 0.0
            for row in records:
                loss = loss_on_answer(model, tokenizer, row, limit) / len(records)
                loss.backward()
                total += loss.item()
            losses.append(total)
            for i, layer in enumerate(layers.values()):
                if layer.weight.grad is None:
                    raise ValueError("Missing gradient")
                torch.save(
                    layer.weight.grad.detach().float().cpu(), folder / f"{task}-{i}.pt"
                )
    finally:
        for hook in hooks:
            hook.remove()
        model.zero_grad(set_to_none=True)
        model.requires_grad_(False)
    return losses, activations
