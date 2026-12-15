# Support ticket evaluation

Run from the repository root with Python 3.10 or newer. No package installation is required.

```sh
python3 run.py
python3 validate.py
python3 -m unittest
python3 mutation_test.py
```

The default provider is an offline keyword simulator. The checked-in report demonstrates the file format. Mock scores do not measure AI performance. The mutation check runs a passing baseline, changes exact match from all fields to any field in a disposable copy and expects a specific assertion to fail. The command succeeds only if the test detects the bug.

## Live run

Set OPENAI_API_KEY in the environment or put a single line `OPENAI_API_KEY=your-key` in the ignored local .env file. Environment variables take precedence. Use a funded API project. The following sends each ticket to OpenAI once and may incur charges.

```sh
python3 run.py --provider openai --model gpt-4.1-mini
python3 validate.py
```

Replace tickets.json and labels.json together using the supplied examples. IDs must be unique and safe as filenames. Only the original ticket and classification instructions go to the model. Gold labels stay local.

## Inspect a run

1. Open predictions/{ticket_id}.json and find the corresponding entry in llm_calls.jsonl. Each run replaces the log and overwrites predictions for current IDs. Older files for unrelated IDs are ignored.
2. Check validation.json for missing fields, extra fields, invalid values and wrong IDs. One complete Markdown fence can be stripped. Unreadable responses and provider failures are saved as JSON null with a logged error.
3. Read metrics.json for ticket outcomes and report.md for aggregate scores. Invalid outputs count as misses on every field. Exact match requires all three labels. A valid but incorrect prediction lowers accuracy without failing the command.
4. Run validate.py to recompute results locally and detect missing, invalid or inconsistent artifacts. Invalid predictions cause both commands to exit nonzero. Never interpret provider failures as a measure of model quality.

The three examples are a smoke test. Use a larger independently labeled set before relying on observed accuracy. Review generated files for sensitive data before sharing.
