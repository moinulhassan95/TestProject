# Support ticket evaluation

**V1 is the default prompt. V2 is an experimental candidate.** In the [three-ticket comparison before the shared category clarification and V2 sentiment revision](comparison/report.md), V2 matched V1 on sentiment but scored lower on priority and exact match. We keep V1 as the baseline while we evaluate V2 further.

For a live V1 evaluation, run `python3 run.py --provider openai`. To try V2, explicitly add `--prompt v2`. Running without a provider uses the offline simulator.

Run from the repository root with Python 3.10 or newer. No package installation is required.

```sh
python3 run.py
python3 validate.py
python3 -m unittest
python3 mutation_test.py
```

The default provider is an offline keyword simulator. The checked-in report demonstrates the file format. Mock scores do not measure AI performance. The mutation checks run offline in disposable copies.

## Live run

Set OPENAI_API_KEY in the environment or put a single line `OPENAI_API_KEY=your-key` in the ignored local .env file. Environment variables take precedence. Use a funded API project. The default V1 command sends each ticket to OpenAI once and may incur charges.

```sh
python3 run.py --provider openai --model gpt-4.1-mini
python3 validate.py
```

Replace tickets.json and labels.json together using the supplied examples. IDs must be unique and safe as filenames. Only the original ticket and classification instructions go to the model. Gold labels stay local.

## Invalid JSON handling

V1 uses **deterministic repair** to keep each ticket to one model call. V2 tries the same local repair first and allows one additional model call only if parsing or schema validation fails. Use `--retry` or `--no-retry` to override either default.

1. If the entire response is wrapped in one complete Markdown code fence (plain or labeled JSON), remove the fence and parse the contents. A successful repair sets `repaired` to `true` in `llm_calls.jsonl` and `validation.json`.
2. Reject malformed JSON, duplicate keys, nonstandard constants such as NaN, and extra text. If parsing fails, save JSON `null` in the prediction file and log the error.
3. Check parsed predictions against the schema and source ticket ID. Keep schema violations intact for inspection. Record failures in `validation.json` and count invalid predictions as misses on every metric.

4. With retries enabled, save a failed first prediction under `attempts/` and log its reason. Send the original ticket again with stricter JSON instructions and no gold labels. Log both calls separately. Only the final attempt is scored. Provider errors and valid predictions with wrong labels never trigger retries.

## Compare prompts

```sh
python3 run.py --provider openai --prompt v2
python3 compare.py --provider openai
```

The first command replaces the root run. The second keeps it intact and writes separate runs to `comparison/v1/` and `comparison/v2/` plus a [comparison report](comparison/report.md). It makes two to four calls per ticket across both prompts. Run `python3 ../../validate.py` from either version directory to verify it offline.

V2 adds sentiment examples and defaults to neutral when emotional evidence is weak. The comparison enables one retry for both versions and holds the model, inputs, category rules, priority rules and scoring constant. Valid predictions can still vary across calls. The supplied tickets informed prompt design, so these results are exploratory. For an independent evaluation, reserve unseen, de-identified tickets, have two reviewers label them without model outputs and resolve disagreements before running either prompt.

## Mutation testing

Run `python3 mutation_test.py` to check whether the existing tests detect three deliberate bugs. After a passing baseline, the script changes one rule at a time in a temporary copy.

| Deliberate bug | Expected detection |
|---|---|
| Accept any matching label as an exact match | The partial-match test fails |
| Skip Markdown fence removal | The JSON repair test fails |
| Disable retries | The retry and replay test fails |

The script prints the expected failures and exits successfully only when all three bugs are caught. It leaves the working files unchanged.

## Inspect a run

1. Open predictions/{ticket_id}.json and find the corresponding entry in llm_calls.jsonl. Each run replaces the log and overwrites predictions for current IDs. Older files for unrelated IDs are ignored.
2. Check validation.json for missing fields, extra fields, invalid values and wrong IDs. One complete Markdown fence can be stripped. Unreadable responses and provider failures are saved as JSON null with a logged error.
3. Read metrics.json for ticket outcomes and report.md for aggregate scores. Invalid outputs count as misses on every field. Exact match requires all three labels. A valid but incorrect prediction lowers accuracy without failing the command.
4. Run validate.py to recompute results locally and detect missing, invalid or inconsistent artifacts. Invalid predictions cause both commands to exit nonzero. Never interpret provider failures as a measure of model quality.

The three examples are a smoke test. Use a larger independently labeled set before relying on observed accuracy. Review generated files for sensitive data before sharing.

## Tickets with overlapping issues

V1 and V2 both choose one category based on what is blocking the customer. A withdrawal held for identity checks belongs to account verification. A duplicate debit after verification has cleared belongs to payments.

The offline suite checks both examples. Run `RUN_LIVE_OVERLAP=1 python3 -m unittest -v test_overlap` to also check V1 and V2 against OpenAI with four paid calls. These isolated test fixtures do not change the evaluation dataset or its scores.
