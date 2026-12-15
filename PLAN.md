# Support ticket evaluation — 60-minute MVP

The tool reads customer support tickets and asks AI to identify the problem, its priority, and how the customer feels.
It compares those answers with known correct answers and reports what the AI got right and where it made mistakes.

## Build order

| Minutes | Work | Completion check |
|---|---|---|
| 0–10 | Initialize Git, protect secrets, load tickets.json and labels.json | Accept new ticket IDs and text without code changes |
| 10–25 | Connect OpenAI and an explicit offline simulator | Save one prediction per ticket and one log entry per call |
| 25–40 | Validate, score and render report.md | Show valid and invalid counts, four scores, mistakes and improvements |
| 40–50 | Add validate.py and unit tests | Detect corrupt files, missing calls, incorrect scores and mismatched IDs |
| 50–60 | Document setup, test a clean checkout and commit | Run the demo below and inspect the report before pushing |

## Implementation decisions

- Use Python 3.10+ and the standard library. Keep the API key in OPENAI_API_KEY or an ignored local .env file.
- Run LOAD_INPUTS → CLASSIFY → VALIDATE → SCORE → REPORT. Only classification uses AI. Never include gold labels in prompts.
- Make one call per ticket. Log the ticket ID, UTC timestamp, provider, model, prompt version, stage and prediction path in llm_calls.jsonl.
- Strip one enclosing Markdown code fence if needed. Check required fields, types, allowed values and source ID. Record failures in validation.json.
- Count invalid predictions as misses across all three fields. Write category, priority and sentiment accuracy, exact-match rate and ticket outcomes to metrics.json.
- Recompute scores from saved predictions during validation. Check artifacts against the current inputs and logs without calling the model again.
- Label mock runs clearly. Use them to demonstrate the pipeline without credentials. Only live results measure model performance.

## Planned demo

1. Run `python3 run.py --provider mock` from a clean checkout.
2. Run `python3 validate.py` and `python3 -m unittest`.
3. With credentials configured, run `python3 run.py --provider openai` and validate again.
4. Open a prediction in `predictions/`, trace its log entry and show the ticket result in `report.md`.
5. Confirm no credentials are staged before publishing to GitHub.

Defer comparing two prompt versions until the clean-checkout demo passes.
