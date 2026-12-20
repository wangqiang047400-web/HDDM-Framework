import re
from decimal import Decimal


def prompt(doc, kind):
    rule = {
        "choice": "the option letter",
        "binary": "yes or no",
        "number": "the final number",
    }[kind]
    return (
        "Question: "
        + doc["question"].strip()
        + "\nEnd with a separate line containing Answer: followed by "
        + rule
        + ".\nReasoning:\n"
    )


def parse(value, kind):
    value = str(value).strip().strip("*").strip()
    value = re.sub(r"[.]$", "", value)
    if kind == "number":
        m = re.fullmatch(
            r"\s*([$£€]?)\s*([+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\s*(?:%|dollars?|hours?|minutes?|seconds?|kg|km|m|cm|miles?)?",
            value,
            re.I,
        )
        return Decimal(m[2].replace(",", "")) if m else None
    if kind == "binary":
        return {"yes": True, "true": True, "no": False, "false": False}.get(
            value.casefold()
        )
    m = re.fullmatch(r"(?:\(([A-Z])\)|([A-Z]))", value.upper())
    return (m[1] or m[2]) if m else None


def extract(output, kind):
    lines = [line.strip() for line in output.splitlines() if line.strip()]
    if not lines:
        return None
    line = re.sub(
        r"^(?:(?:the )?(?:final )?answer(?: is|\s*[:：])|#{4})\s*",
        "",
        lines[-1],
        flags=re.I,
    )
    box = re.fullmatch(r"\\boxed\{([^{}]+)\}\.?", line)
    return parse(box[1] if box else line, kind)


def score(doc, results, kind):
    expected = parse(doc["answer_target"], kind)
    if expected is None:
        raise ValueError("Invalid reference answer")
    prediction = extract(results[0], kind)
    return {
        "exact_match": float(prediction == expected),
        "extraction_failure": float(prediction is None),
    }


def choice_prompt(doc):
    return prompt(doc, "choice")


def number_prompt(doc):
    return prompt(doc, "number")


def binary_prompt(doc):
    return prompt(doc, "binary")


def choice_score(doc, results):
    return score(doc, results, "choice")


def number_score(doc, results):
    return score(doc, results, "number")


def binary_score(doc, results):
    return score(doc, results, "binary")
