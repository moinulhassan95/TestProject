"""Compare prompts on identical inputs without overwriting the baseline."""
import argparse
import os
from pathlib import Path
import shutil

from run import configure_key, load_inputs, run
from validate import load, validate


def comparison(root):
    scores = []
    for version in ("v1", "v2"):
        directory = root / version
        validate(directory)
        scores.append(load(directory / "metrics.json")["rates"])
    first, second = scores
    lines = ["# Prompt comparison", "", "Both prompts use the same tickets, model and one-retry policy.",
             "", "| Metric | V1 | V2 |", "|---|---:|---:|"]
    for name in first:
        lines.append(f"| {name.replace('_', ' ').capitalize()} | {first[name]:.1%} | {second[name]:.1%} |")
    delta = second["exact_match_rate"] - first["exact_match_rate"]
    if delta:
        result = f"{'V2' if delta > 0 else 'V1'} matched all three labels more often on this batch."
    else:
        result = "Neither prompt won on exact match in this batch."
    lines += ["", result, "", "This batch alone cannot establish which prompt generalizes better."]
    for version in ("v1", "v2"):
        lines += ["", f"[{version.upper()} full report]({version}/report.md)"]
    return "\n".join(lines) + "\n"


def compare(provider, model):
    load_inputs()
    if provider == "openai":
        configure_key()
    base = Path.cwd()
    root = base / "comparison"
    root.mkdir(exist_ok=True)
    (root / "report.md").unlink(missing_ok=True)
    for version in ("v1", "v2"):
        directory = root / version
        directory.mkdir(exist_ok=True)
        for name in ("tickets.json", "labels.json"):
            shutil.copyfile(base / name, directory / name)
        try:
            os.chdir(directory)
            if run(provider, model, version, retry=True):
                raise ValueError(f"Inspect invalid results in {directory}")
        finally:
            os.chdir(base)
    summary = comparison(root)
    if provider == "mock":
        summary = "Offline simulation only. Mock rules ignore prompts.\n\n" + summary
    (root / "report.md").write_text(summary, encoding="utf8")
    print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--provider", choices=["mock", "openai"], default="mock")
    parser.add_argument("--model", default="gpt-4.1-mini")
    args = parser.parse_args()
    try:
        compare(args.provider, args.model)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
