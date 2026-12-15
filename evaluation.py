"""Pure validation, scoring and report generation."""
import json
from collections import Counter

OPTIONS = {
    "category": ["payment_issue", "account_verification", "login_access", "trading_problem", "other"],
    "priority": ["low", "medium", "high"],
    "sentiment": ["neutral", "frustrated", "urgent"],
}


def decode(raw):
    """Allow one repair for a single Markdown code fence."""
    try:
        return json.loads(raw), False
    except json.JSONDecodeError:
        lines = raw.strip().splitlines()
        if len(lines) >= 3 and lines[0].lower() in ("\x60\x60\x60json", "\x60\x60\x60") and lines[-1] == "\x60\x60\x60":
            return json.loads("\n".join(lines[1:-1])), True
        raise


def errors(key, prediction):
    if not isinstance(prediction, dict):
        return ["expected JSON object"]
    issues = []
    if set(prediction) - set(OPTIONS) - {"ticket_id", "reasoning"}:
        issues.append("unexpected fields")
    if prediction.get("ticket_id") != key:
        issues.append("missing or mismatched ID")
    for field, allowed in OPTIONS.items():
        if prediction.get(field) not in allowed:
            issues.append("missing or invalid " + field)
    reason = prediction.get("reasoning")
    if not isinstance(reason, str) or not reason.strip():
        issues.append("missing or invalid reasoning")
    return issues


def evaluate(predictions, labels, logs):
    checks, rows = {}, {}
    counts = Counter()
    for key, prediction in predictions.items():
        log = logs[key]
        issues = [log["error"]] if log.get("error") else errors(key, prediction)
        checks[key] = {"valid": not issues, "errors": issues, "repaired": log["repaired"]}
        matches = {f: not issues and prediction[f] == labels[key][f] for f in OPTIONS}
        matches["exact_match"] = all(matches.values())
        counts.update(matches)
        rows[key] = {"pass": matches["exact_match"], "matches": matches}
    total = len(rows)
    valid = sum(c["valid"] for c in checks.values())
    rates = {f + "_accuracy": counts[f] / total for f in OPTIONS}
    rates["exact_match_rate"] = counts["exact_match"] / total
    return ({"valid": valid, "invalid": total - valid, "tickets": checks},
            {"total": total, "rates": rates, "tickets": rows})


def report(validation, metrics, log):
    lines = ["# Support ticket evaluation", "",
             f"Provider **{log['provider']}** · Model **{log['model']}** · Prompt **{log['prompt_version']}**", "",
             f"{metrics['total']} tickets processed · {validation['valid']} valid · {validation['invalid']} invalid", ""]
    if log["provider"] == "mock":
        lines += ["Offline simulation. These scores describe the local rules only.", ""]
    lines += ["| Metric | Score |", "|---|---:|"]
    for field, value in metrics["rates"].items():
        lines.append(f"| {field.replace('_', ' ').capitalize()} | {value:.1%} |")
    lines += ["", "## Ticket results", "", "| Ticket | Result | Errors |", "|---|---|---|"]
    failures = Counter()
    for key, row in metrics["tickets"].items():
        issues = validation["tickets"][key]["errors"] or [
            f + " mismatch" for f in OPTIONS if not row["matches"][f]]
        failures.update(issues)
        safe = key.replace("|", "&#124;").replace("<", "&lt;")
        lines.append(f"| {safe} | {'Pass' if row['pass'] else 'Fail'} | {', '.join(issues) or '—'} |")
    lines += ["", "## Error analysis", ""]
    lines += [f"- {s} ({n})" for s, n in failures.most_common()] or ["No errors observed in this batch."]
    lines += ["", "## Next improvements", "",
              "- Add contrasting examples for neutral requests and explicit frustration.",
              "- Test tickets with both payment and verification issues to check which category takes precedence.",
              "- Add a regression set with missing fields and mismatched IDs before changing the prompt."]
    return "\n".join(lines) + "\n"
