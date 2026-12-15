"""Check that a partial match cannot pass as an exact match."""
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
        module = root / "evaluation.py"
        source = module.read_text()
        before = "all(matches.values())"
        if source.count(before) != 1:
            sys.exit("Exact-match mutation target has changed")
        module.write_text(source.replace(before, "any(matches.values())"))
        mutant = suite(root)
        print(mutant.stderr)
        if mutant.returncode != 1 or "FAIL: test_live_contract_and_partial_match" not in mutant.stderr:
            sys.exit("Mutation was not caught by the partial-match test")
        print("Mutation caught. The original source is unchanged.")


if __name__ == "__main__":
    main()
