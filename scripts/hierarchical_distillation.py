from scripts import local_path
import argparse
import json
import math
import re
from pathlib import Path
import yaml
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
from peft import LoraConfig, TaskType, get_peft_model
from .records import read, identity, filter_answers, TASKS


class EnhancedDistillationDataset(Dataset):
    def __init__(self, data_path, task, c):
        self.data = filter_answers(read(data_path), task, c)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]


def create_comprehensive_prompt(question):
    return "Question: " + question.strip() + "\nReasoning:\n"


def encode(tok, text):
    piece = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = piece.input_ids
    if not ids:
        raise ValueError("Empty token sequence")
    boundaries = {end: k + 1 for k, (_, end) in enumerate(piece.offset_mapping) if end}
    if not boundaries:
        raise ValueError("A tokenizer with character offsets is required")
    if not text[max(boundaries) :].strip():
        boundaries.pop(max(boundaries))
        boundaries[len(text)] = len(ids)
    if boundaries.get(len(text)) != len(ids):
        raise ValueError("Incomplete token alignment")
    return ids, boundaries


def collate_fn(batch, tt, st, c):
    packed = []
    for row in batch:
        seq = [[], []]
        spans = [[], []]
        ends = []
        weights = []
        for n, text in enumerate(
            [
                create_comprehensive_prompt(row["question"]),
                row["chain_target"].strip(),
                "\nAnswer: ",
                str(row["answer_target"]).strip(),
            ]
        ):
            enc = [encode(t, text) for t in (tt, st)]
            shared = sorted(enc[0][1].keys() & enc[1][1].keys())
            if n == 1:
                start = 0
                for end in shared:
                    key = re.search(
                        r"\b(if|then|therefore|hence|thus|because)\b|[0-9=+*/−]|所以|因此|如果",
                        text[start:end],
                        re.I,
                    )
                    weights.append(c["key_weight"] if key else 1.0)
                    start = end
            for i, (tokens, offset) in enumerate(enc):
                spans[i].extend(len(seq[i]) + offset[x] - 1 for x in shared)
                seq[i].extend(tokens)
                if len(seq[i]) > c["max_length"]:
                    raise ValueError("Sequence exceeds configured maximum")
            ends.append(len(spans[0]))
        packed.append((seq, spans, ends, weights, row["quality"]))
    return packed


def trace(model, batch, side):
    dev = model.get_input_embeddings().weight.device
    ids = [torch.tensor(x[0][side], device=dev) for x in batch]
    padded = nn.utils.rnn.pad_sequence(ids, batch_first=True, padding_value=0)
    mask = (
        torch.arange(padded.size(1), device=dev)[None, :]
        < torch.tensor([len(x) for x in ids], device=dev)[:, None]
    )
    return model(
        input_ids=padded,
        attention_mask=mask.long(),
        output_hidden_states=True,
        output_attentions=True,
        use_cache=False,
        return_dict=True,
    )


def aligned_attention(attn, i, positions, device):
    if attn is None:
        raise ValueError("Attention weights unavailable. Use eager attention.")
    end = positions[-1] + 1
    matrix = attn[i].mean(0)[positions, :end].float().to(device)
    sums = F.pad(matrix.cumsum(1)[:, positions], (1, 0))
    return sums.diff(dim=1)


def representations(h, q, c):
    question = h[:q].mean(0)
    chain = h[q:c]
    attn = (chain @ question / math.sqrt(h.size(-1))).softmax(0)
    return torch.stack([question, chain.mean(0), attn @ chain])


class MultiTaskDistillationModel(nn.Module):
    def __init__(self, model_path, teacher_config, tt, st, c, device, dtype):
        super().__init__()
        self.c = c
        self.base_model = AutoModelForCausalLM.from_pretrained(
            local_path(model_path), local_files_only=True,
            torch_dtype=dtype,
            attn_implementation="eager",
            device_map={"": device},
        )
        lora_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            inference_mode=False,
            r=c["rank"],
            lora_alpha=c["lora_alpha"],
            lora_dropout=c["dropout"],
            target_modules=c["targets"],
        )
        self.model = get_peft_model(self.base_model, lora_config)
        student_hidden_size = self.model.config.hidden_size
        self.teacher_projector = nn.ModuleList(
            nn.Linear(
                teacher_config.hidden_size,
                student_hidden_size,
                bias=False,
                device=device,
            )
            for _ in range(teacher_config.num_hidden_layers)
        )
        self.chain_quality_head = nn.Sequential(
            nn.Linear(student_hidden_size, 256),
            nn.GELU(),
            nn.Linear(256, 1),
            nn.Sigmoid(),
        ).to(device)
        self.bce_loss = nn.BCELoss()
        tv, sv = tt.get_vocab(), st.get_vocab()
        shared = sorted(
            (tv.keys() & sv.keys())
            - set(tt.all_special_tokens)
            - set(st.all_special_tokens)
        )
        shared = [
            w
            for w in shared
            if tv[w] < teacher_config.vocab_size
            and sv[w] < self.model.config.vocab_size
        ]
        if len(shared) < 2:
            raise ValueError("Insufficient shared vocabulary")
        self.same = (
            tv == sv and teacher_config.vocab_size == self.model.config.vocab_size
        )
        self.register_buffer(
            "tids", torch.tensor([tv[w] for w in shared], device=device)
        )
        self.register_buffer(
            "sids", torch.tensor([sv[w] for w in shared], device=device)
        )

    def compute_representation_loss(self, student_repr, teacher_repr):
        alpha = self.c["alpha"]
        kl = F.kl_div(
            student_repr.log_softmax(-1),
            teacher_repr.softmax(-1),
            reduction="batchmean",
        )
        cosine_loss = 1 - F.cosine_similarity(student_repr, teacher_repr).mean()
        return alpha * kl + (1 - alpha) * cosine_loss

    def compute_chain_quality_loss(self, student_quality, teacher_quality):
        return self.bce_loss(student_quality, teacher_quality)

    def forward(self, batch, teacher):
        student = trace(self.model, batch, 1)
        return torch.stack(
            [self.losses(teacher, student, i, item) for i, item in enumerate(batch)]
        ).mean(0)

    def losses(self, t, s, i, item):
        seq, (tp, sp), (q, c, a, end), weights, quality = item
        dev = s.logits.device
        nt, ns = len(t.hidden_states) - 1, len(s.hidden_states) - 1
        feat = att = 0.0
        for l, projector in enumerate(self.teacher_projector):
            u = l * (ns - 1) / max(nt - 1, 1)
            lo = math.floor(u)
            hi = min(ns - 1, lo + 1)
            ht = projector(
                t.hidden_states[l + 1][i, tp[:c]].to(dev, dtype=torch.float32)
            )
            hs = (
                s.hidden_states[lo + 1][i, sp[:c]]
                .float()
                .lerp(s.hidden_states[hi + 1][i, sp[:c]].float(), u - lo)
            )
            feat = feat + (ht - hs).square().sum()
            ta = aligned_attention(t.attentions[l], i, tp[:c], dev)
            sa = aligned_attention(s.attentions[lo], i, sp[:c], dev)
            att = att + (ta - sa).square().sum()
        beta = self.c["beta"]
        hidden = (1 - beta) * feat + beta * att
        sfinal = s.hidden_states[-1][i, sp[:c]].float()
        rep = self.compute_representation_loss(
            representations(sfinal, q, c), representations(ht, q, c)
        )
        temp = self.c["temperature"]
        out = 0.0
        for start in range(q, c, 16):
            stop = min(c, start + 16)
            teacher_logits = t.logits[i, tp[start - 1 : stop - 1]].to(
                dev, dtype=torch.float32
            )
            student_logits = s.logits[i, sp[start - 1 : stop - 1]].float()
            if not self.same:
                teacher_logits = teacher_logits.index_select(-1, self.tids)
                student_logits = student_logits.index_select(-1, self.sids)
            soft_targets = F.softmax(teacher_logits / temp, dim=-1)
            soft_prob = F.log_softmax(student_logits / temp, dim=-1)
            divergence = F.kl_div(soft_prob, soft_targets, reduction="none").sum(-1)
            out = out + divergence @ divergence.new_tensor(
                weights[start - q : stop - q]
            )
        distill = sum(
            x * y for x, y in zip(self.c["levels"], [rep, hidden, out], strict=True)
        )
        ids = torch.tensor(seq[1], device=dev)

        def ce(first, last):
            return F.cross_entropy(
                s.logits[i, first - 1 : last - 1].float(), ids[first:last]
            )

        chain_loss = ce(sp[q - 1] + 1, sp[c - 1] + 1)
        answer_loss = ce(sp[a - 1] + 1, len(ids))
        chain_quality = self.chain_quality_head(sfinal[q:c].mean(0)).squeeze()
        quality_loss = (
            chain_quality * 0
            if quality is None
            else self.compute_chain_quality_loss(
                chain_quality, chain_quality.new_tensor(quality)
            )
        )
        terms = torch.stack([distill, chain_loss, answer_loss, quality_loss])
        loss = terms @ terms.new_tensor(self.c["objectives"])
        return torch.cat([loss.view(1), terms, torch.stack([rep, hidden, out])])


def train_multi_task_distillation(args):
    from functools import partial

    c = yaml.safe_load(args.config.read_text())
    set_seed(c["seed"])
    if args.output.exists():
        raise FileExistsError(args.output)
    dataset = EnhancedDistillationDataset(args.input, args.task, c)
    dtype = getattr(torch, args.dtype)
    tt = AutoTokenizer.from_pretrained(local_path(args.teacher), local_files_only=True, use_fast=True)
    st = AutoTokenizer.from_pretrained(local_path(args.student), local_files_only=True, use_fast=True)
    teacher = (
        AutoModelForCausalLM.from_pretrained(
            local_path(args.teacher), local_files_only=True,
            torch_dtype=dtype,
            device_map=(
                "auto" if args.teacher_device == "auto" else {"": args.teacher_device}
            ),
            attn_implementation="eager",
        )
        .eval()
        .requires_grad_(False)
    )
    student_model = MultiTaskDistillationModel(
        args.student, teacher.config, tt, st, c, args.device, dtype
    )
    student_model.train()
    lora_params = [p for p in student_model.model.parameters() if p.requires_grad]
    projector_params = list(student_model.teacher_projector.parameters()) + list(
        student_model.chain_quality_head.parameters()
    )
    optimizer = torch.optim.AdamW(
        [
            {"params": lora_params, "lr": c["lr"]},
            {"params": projector_params, "lr": c["projection_lr"]},
        ],
        betas=c["betas"],
        weight_decay=c["weight_decay"],
    )
    if c["effective_batch"] % c["batch"]:
        raise ValueError("Invalid batch sizes")
    accumulation_steps = c["effective_batch"] // c["batch"]
    dataloader = DataLoader(
        dataset,
        batch_size=c["batch"],
        shuffle=True,
        collate_fn=partial(collate_fn, tt=tt, st=st, c=c),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=c["epochs"] * math.ceil(len(dataset) / c["effective_batch"])
    )
    args.output.mkdir(parents=True)
    with (args.output / "loss.jsonl").open("x") as log:
        for epoch in range(c["epochs"]):
            optimizer.zero_grad(set_to_none=True)
            for step, batch in enumerate(dataloader):
                count = min(
                    c["effective_batch"],
                    len(dataset) - (step // accumulation_steps) * c["effective_batch"],
                )
                with torch.no_grad():
                    target = trace(teacher, batch, 0)
                losses = student_model(batch, target)
                if not losses.isfinite().all():
                    raise FloatingPointError("Nonfinite training loss")
                (losses[0] * len(batch) / count).backward()
                print(
                    json.dumps(
                        dict(
                            zip(
                                [
                                    "total",
                                    "distill",
                                    "cot",
                                    "answer",
                                    "quality",
                                    "representation",
                                    "hidden",
                                    "output",
                                ],
                                losses.detach().tolist(),
                                strict=True,
                            )
                        )
                    ),
                    file=log,
                )
                del target, losses
                if (step + 1) % accumulation_steps == 0 or step + 1 == len(dataloader):
                    torch.nn.utils.clip_grad_norm_(
                        lora_params + projector_params, 1.0, error_if_nonfinite=True
                    )
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
    student_model.model.save_pretrained(args.output)
    st.save_pretrained(args.output)
    cfg = student_model.model.config
    manifest = dict(
        task=args.task,
        targets=c["targets"],
        base_config=[
            cfg.model_type,
            cfg.hidden_size,
            cfg.vocab_size,
            cfg.num_hidden_layers,
        ],
        records=[identity(r) for r in dataset.data],
    )
    (args.output / "training_manifest.json").write_text(json.dumps(manifest))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--task", choices=TASKS, required=True)
    p.add_argument("--teacher", default="models/teacher")
    p.add_argument("--student", default="models/student")
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--teacher-device", default="auto")
    p.add_argument(
        "--dtype", default="float32", choices=["float32", "float16", "bfloat16"]
    )
    p.add_argument(
        "--config", type=Path, default=Path("scripts/hierarchical_distillation.yaml")
    )
    train_multi_task_distillation(p.parse_args())
