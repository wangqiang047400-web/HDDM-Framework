import argparse
import json
import shutil
import tempfile
from pathlib import Path
import yaml
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts import local_path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="models/merge")
    p.add_argument("--dtype", choices=["float32", "float16", "bfloat16"], default="float32")
    p.add_argument("--tasks", default="all")
    p.add_argument("--data", type=Path, default=Path("datas/test"))
    p.add_argument("--output_path", type=Path, required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--max_new_tokens", type=int, default=512)
    p.add_argument("--log_samples", action="store_true")
    args = p.parse_args()
    if args.output_path.exists():
        raise FileExistsError(args.output_path)
    src = Path(__file__).resolve().parent / "tasks/hddm"
    available = yaml.safe_load((src / "tasks.yaml").read_text())
    chosen = list(available) if args.tasks == "all" else args.tasks.split(",")
    if not set(chosen) <= available.keys() or len(set(chosen)) != len(chosen):
        p.error("Unknown or duplicate task")
    checkpoint = local_path(args.model)
    for name in chosen:
        path = args.data / (name + ".jsonl")
        if not path.is_file():
            raise FileNotFoundError(path)
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from lm_eval.models.huggingface import HFLM

    class LocalLM(HFLM):
        def get_model_info(self):
            return {"source": "local"}

    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        checkpoint, local_files_only=True, torch_dtype=getattr(torch, args.dtype),
        device_map={"": args.device}
    ).eval()
    lm = LocalLM(pretrained=model, tokenizer=tokenizer, batch_size=1, device=args.device, backend="causal")
    from lm_eval import evaluator
    from lm_eval.tasks import TaskManager

    with tempfile.TemporaryDirectory() as directory:
        temp = Path(directory)
        shutil.copyfile(src / "scoring.py", temp / "scoring.py")
        task_names = []
        for name in chosen:
            path = args.data / (name + ".jsonl")
            kind = available[name]
            key = "hddm_" + name
            task_names.append(key)
            cfg = dict(
                task=key,
                dataset_path="json",
                dataset_kwargs=dict(data_files={"test": str(path.resolve())}),
                test_split="test",
                output_type="generate_until",
                doc_to_target="{{answer_target}}",
                num_fewshot=0,
                repeats=1,
                generation_kwargs=dict(
                    do_sample=False,
                    max_gen_toks=args.max_new_tokens,
                    until=["\nQuestion:"],
                ),
                metric_list=[
                    dict(
                        metric=m,
                        aggregation="mean",
                        higher_is_better=m == "exact_match",
                    )
                    for m in ("exact_match", "extraction_failure")
                ],
            )
            text = (
                yaml.safe_dump(cfg)
                + f"doc_to_text: !function scoring.{kind}_prompt\nprocess_results: !function scoring.{kind}_score\n"
            )
            (temp / (name + ".yaml")).write_text(text)
        task_manager = TaskManager(include_path=str(temp), include_defaults=False)
        results = evaluator.simple_evaluate(
            model=lm,
            tasks=task_names,
            num_fewshot=0,
            batch_size=1,
            device=args.device,
            log_samples=args.log_samples,
            task_manager=task_manager,
            bootstrap_iters=0,
        )
        if results is None:
            return
        summary = {}
        for key in task_names:
            metrics = results["results"][key]
            summary[key] = {
                m: 100 * metrics[m + ",none"]
                for m in ("exact_match", "extraction_failure")
            }
        avg = sum(row["exact_match"] for row in summary.values()) / len(task_names)
        args.output_path.mkdir(parents=True)
        (args.output_path / "metrics.json").write_text(
            json.dumps(
                dict(
                    tasks=summary, avg_percent=avg, max_new_tokens=args.max_new_tokens
                ),
                indent=2,
                allow_nan=False,
            )
        )
        if args.log_samples:
            for key in task_names:
                with (args.output_path / (key + ".jsonl")).open("x") as f:
                    for rec in results["samples"][key]:
                        print(
                            json.dumps(
                                {
                                    "id": rec["doc"].get("id", rec["doc_id"]),
                                    "responses": rec["resps"],
                                    "exact_match": rec["exact_match"],
                                    "extraction_failure": rec["extraction_failure"],
                                },
                                ensure_ascii=False,
                            ),
                            file=f,
                        )


if __name__ == "__main__":
    main()
