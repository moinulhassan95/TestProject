"""Check saved artifacts independently of the LLM."""
import json
import sys
from datetime import datetime
from pathlib import Path

from evaluation import OPTIONS, evaluate, report


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise ValueError(f"{path}: {exc}") from exc


def read_logs(path, ids):
    logs = {}
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        row = json.loads(line)
        where = f"{path.name} line {number}"
        require(isinstance(row, dict), f"{where}: expected object")
        for field in ("ticket_id", "provider", "model", "prompt_version", "timestamp"):
            require(isinstance(row.get(field), str) and row[field].strip(),
                    f"{where}: missing or invalid {field}")
        key = row["ticket_id"]
        require(key in ids and key not in logs, f"{where}: unexpected or duplicate ID {key}")
        require(row.get("stage") == "classify", f"{where}: invalid stage")
        require(row.get("output_artifact") == f"predictions/{key}.json",
                f"{where}: wrong prediction path")
        require(isinstance(row.get("repaired"), bool), f"{where}: invalid repair flag")
        datetime.fromisoformat(row["timestamp"].replace("Z", "+00:00"))
        logs[key] = row
    require(logs.keys() == ids, f"Missing call logs for {sorted(ids - logs.keys())}")
    return logs


def validate(root=Path(".")):
    tickets = load(root / "tickets.json")
    labels = load(root / "labels.json")
    require(isinstance(tickets, list) and tickets, "Expected a nonempty ticket list")
    keys = [ticket["ticket_id"] for ticket in tickets]
    require(all(isinstance(k, str) and k and Path(k).name == k for k in keys),
            "Invalid ticket ID")
    ids = set(keys)
    require(len(keys) == len(ids), "Duplicate ticket IDs")
    require(isinstance(labels, dict), "Expected labels keyed by ticket ID")
    for key in keys:
        require(isinstance(labels.get(key), dict) and
                all(labels[key].get(f) in choices for f, choices in OPTIONS.items()),
                f"{key}: missing or invalid gold labels")
    logs = read_logs(root / "llm_calls.jsonl", ids)
    predictions = {key: load(root / "predictions" / f"{key}.json") for key in keys}
    summary, metrics = evaluate(predictions, labels, logs)
    for name, expected in (("validation.json", summary), ("metrics.json", metrics)):
        require(load(root / name) == expected, f"{name} differs from recomputed results")
    expected_report = report(summary, metrics, logs[keys[0]])
    require((root / "report.md").read_text(encoding="utf-8") == expected_report,
            "report.md differs from recomputed results")
    require(not summary["invalid"], "Invalid predictions found. See validation.json")
    return len(keys)


if __name__ == "__main__":
    try:
        print(f"Verified artifacts for {validate()} tickets.")
    except (ValueError, TypeError, KeyError, OSError) as exc:
        sys.exit(f"Validation failed: {exc}")
