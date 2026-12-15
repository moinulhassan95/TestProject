"""Pure validation, scoring and report generation."""
import json
from collections import Counter

OPTIONS = {
    "category": ["payment_issue", "account_verification", "login_access", "trading_problem", "other"],
    "priority": ["low", "medium", "high"],
    "sentiment": ["neutral", "frustrated", "urgent"],
}


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise json.JSONDecodeError("duplicate JSON key", key, 0)
        result[key] = value
    return result


def _reject_constant(value):
    raise json.JSONDecodeError("non-finite JSON number", value, 0)


def decode(raw):
    """Strip one complete Markdown fence without guessing missing fields."""
    lines = raw.strip().splitlines()
    repaired = (len(lines) >= 3 and lines[0].lower() in ("```json", "```")
                and lines[-1] == "```")
    if repaired:
        raw = "\n".join(lines[1:-1])
    value = json.loads(raw, object_pairs_hook=_unique_object, parse_constant=_reject_constant)
    return value, repaired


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
    if not total:
        raise ValueError("At least one ticket is required for scoring")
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
    repaired = sum(check["repaired"] for check in validation["tickets"].values())
    lines += [f"Removed Markdown fences from {repaired} responses. "
              "Invalid outputs count as misses on every metric.", ""]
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
    lines += ["", "## Next improvements", ""]
    if validation["invalid"]:
        lines.append("- Inspect failed calls and replay invalid outputs through the schema validator.")
    if failures["priority mismatch"]:
        lines.append("- Define priority thresholds for blocked funds, access issues and routine requests.")
    if failures["sentiment mismatch"] and log.get("prompt_version") == "v1":
        lines.append("- Compare V1 with V2’s sentiment examples on the same tickets. Check whether priority changes too.")
    else:
        lines.append("- Check whether neutral descriptions and explicit complaints stay distinct across repeated runs.")
    if failures["category mismatch"]:
        lines.append("- Review category errors against the stated blocker before changing the category rules.")
    else:
        lines.append("- Extend the payment and verification checks to cases where the cause of the hold is unclear.")
    return "\n".join(lines) + "\n"
