"""Run all delivery acceptance checks and retain machine-readable evidence."""
import importlib.metadata
import io
import platform
import sys
import unittest
from datetime import datetime, timezone

from threadpoolctl import threadpool_limits

from .data import CFG, ROOT, digest, write_json


def verify():
    output = ROOT / "results/verification"
    output.mkdir(parents=True, exist_ok=True)
    versions, mismatches = {}, []
    for line in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines():
        name, wanted = line.split("==")
        installed = importlib.metadata.version(name)
        versions[name] = installed
        if installed != wanted:
            mismatches.append(f"{name}: expected {wanted}, found {installed}")
    if sys.version_info[:2] != (3, 11):
        mismatches.append("Python 3.11 required")
    stream = io.StringIO()
    suite = unittest.defaultTestLoader.discover(str(ROOT / "tests"))
    with threadpool_limits(limits=1):
        result = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
    log = stream.getvalue()
    (output / "tests.txt").write_text(log, encoding="utf-8")
    files = [ROOT / "main.py", ROOT / "requirements.txt", ROOT / "README.md"]
    for folder in ("configs", "src", "tests", "docs", "data", "results/metrics", "results/models", "results/figures"):
        files.extend(p for p in (ROOT / folder).rglob("*") if p.is_file() and "__pycache__" not in p.parts)
    report = {
        "run_id": CFG["run_id"], "verified_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "passed" if result.wasSuccessful() and not mismatches else "failed",
        "tests_run": result.testsRun, "failures": len(result.failures), "errors": len(result.errors),
        "python": sys.version, "platform": platform.platform(), "packages": versions,
        "environment_mismatches": mismatches,
        "sha256": {p.relative_to(ROOT).as_posix(): digest(p) for p in sorted(set(files))},
    }
    write_json(output / "verification.json", report)
    print(log, end="")
    print("Environment:", "matched" if not mismatches else mismatches)
    return report["status"] == "passed"


if __name__ == "__main__":
    sys.exit(0 if verify() else 1)
