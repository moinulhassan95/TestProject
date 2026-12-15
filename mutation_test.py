"""Verify that tests catch scoring and JSON repair regressions."""
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


def suite(root):
    return subprocess.run([sys.executable, "-B", "-m", "unittest", "discover"],
                          cwd=root, capture_output=True, text=True)


def main():
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        for source in Path(__file__).resolve().parent.glob("*.py"):
            shutil.copy(source, root)
        baseline = suite(root)
        if baseline.returncode:
            sys.exit(baseline.stderr)
        mutations = [
            ("evaluation.py", "exact match", "all(matches.values())", "any(matches.values())",
             "test_live_contract_and_partial_match"),
            ("evaluation.py", "JSON repair", "if repaired:", "if False:",
             "test_decode_repairs_only_complete_fences"),
            ("run.py", "retry disabled", "retry and attempt == 1", "False and attempt == 1",
             "test_retry_and_replay"),
        ]
        for filename, name, before, after, expected in mutations:
            module = root / filename
            source = module.read_text()
            if source.count(before) != 1:
                sys.exit(f"{name} mutation target has changed")
            module.write_text(source.replace(before, after))
            mutant = suite(root)
            module.write_text(source)
            print(mutant.stderr)
            detected = any(line.startswith((f"FAIL: {expected} ", f"ERROR: {expected} "))
                           for line in mutant.stderr.splitlines())
            if mutant.returncode != 1 or not detected:
                sys.exit(f"{name} mutation was not caught by {expected}")
            print(f"Mutation caught: {name}")
        print("All mutations caught. The original source is unchanged.")


if __name__ == "__main__":
    main()
