"""Staged, deterministic CPU run. Execute from the repository root."""
import argparse
import os

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "LOKY_MAX_CPU_COUNT"):
    os.environ[key] = "1"

from src.data import CFG, prepare
from src.final import final
from src.search import cv, extras, select
from src.analysis import comparison, stability


def figures():
    from src.figures import render
    render()


STAGES = {step.__name__: step for step in (prepare, cv, select, extras, final, figures)}
STAGES.update({"stability": stability, "comparison": comparison})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=[*STAGES, "all"])
    stage = parser.parse_args().stage
    for name, step in STAGES.items():
        if stage == name or (stage == "all" and name not in ("stability", "comparison")):
            print(CFG["run_id"], name, flush=True)
            step()
