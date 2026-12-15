"""Run from the directory containing tickets.json and labels.json."""
import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

from classifier import VERSION, classify
from evaluation import OPTIONS, decode, errors, evaluate, report


def load_inputs():
    tickets = json.loads(Path("tickets.json").read_text(encoding="utf8"))
    labels = json.loads(Path("labels.json").read_text(encoding="utf8"))
    if not isinstance(tickets, list) or not tickets or not isinstance(labels, dict):
        raise ValueError("Expected a nonempty ticket array and a label object")
    seen = set()
    for ticket in tickets:
        if not isinstance(ticket, dict) or not all(
            isinstance(ticket.get(k), str) for k in ("ticket_id", "subject", "message", "channel")
        ):
            raise ValueError("Each ticket needs four string fields")
        key = ticket["ticket_id"]
        if not key.strip() or any(c in key for c in "/\\\0\r\n") or key.casefold() in seen:
            raise ValueError("Unsafe or duplicate ticket ID")
        seen.add(key.casefold())
        if not isinstance(labels.get(key), dict) or any(
            labels[key].get(k) not in choices for k, choices in OPTIONS.items()
        ):
            raise ValueError(f"Missing or invalid labels for {key}")
    return tickets, labels


def configure_key():
    if not os.getenv("OPENAI_API_KEY") and Path(".env").is_file():
        for line in Path(".env").read_text(encoding="utf8").splitlines():
            key, _, value = line.partition("=")
            if key.strip() == "OPENAI_API_KEY":
                os.environ[key.strip()] = value.strip().strip(chr(39) + chr(34))
    if not os.getenv("OPENAI_API_KEY"):
        raise ValueError("Set OPENAI_API_KEY or use --provider mock")


def save(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf8")


def run(provider, model, version=VERSION, retry=None):
    if retry is None:
        retry = version == "v2"
    print("LOAD_INPUTS")
    tickets, labels = load_inputs()
    if provider == "openai":
        configure_key()
    else:
        model = "keyword-rules"
    print("CLASSIFY", provider, model)
    Path("predictions").mkdir(exist_ok=True)
    predictions, logs = {}, {}
    with Path("llm_calls.jsonl").open("w", encoding="utf8") as stream:
        for ticket in tickets:
            key = ticket["ticket_id"]
            path = f"predictions/{key}.json"
            for attempt in (1, 2):
                log = dict(stage="classify", ticket_id=key, provider=provider, model=model,
                           timestamp=datetime.now(timezone.utc).isoformat(), prompt_version=version, attempt=attempt,
                           output_artifact=path, repaired=False)
                try:
                    raw = classify(ticket, provider, model, version, attempt == 2)
                    prediction, log["repaired"] = decode(raw)
                    issues = errors(key, prediction)
                except (ValueError, TypeError):
                    prediction = None
                    log["error"] = "invalid JSON"
                    issues = ["invalid JSON"]
                except (RuntimeError, OSError) as exc:
                    prediction = None
                    log["error"] = str(exc) if isinstance(exc, RuntimeError) else "network failure"
                    issues = []
                    print(key, log["error"], file=sys.stderr)
                again = bool(retry and attempt == 1 and issues)
                if again:
                    log["retry_reason"] = issues
                    log["output_artifact"] = f"attempts/{key}.json"
                    Path("attempts").mkdir(exist_ok=True)
                    save(log["output_artifact"], prediction)
                print(json.dumps(log), file=stream, flush=True)
                if not again:
                    break
            save(path, prediction)
            predictions[key], logs[key] = prediction, log
    print("VALIDATE -> SCORE")
    validation, metrics = evaluate(predictions, labels, logs)
    save("validation.json", validation)
    save("metrics.json", metrics)
    print("REPORT")
    summary = report(validation, metrics, next(iter(logs.values())))
    Path("report.md").write_text(summary, encoding="utf8")
    print(summary)
    return int(bool(validation["invalid"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--provider", choices=["mock", "openai"], default="mock")
    parser.add_argument("--model", default="gpt-4.1-mini")
    parser.add_argument("--prompt", choices=["v1", "v2"], default="v1")
    parser.add_argument("--retry", action=argparse.BooleanOptionalAction, default=None)
    args = parser.parse_args()
    try:
        sys.exit(run(args.provider, args.model, args.prompt, args.retry))
    except (OSError, ValueError) as exc:
        sys.exit(f"Pipeline failed: {exc}")
