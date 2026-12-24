"""Reproduce everything with one command on macOS, Linux or Windows.

    python -m skillguard.pipeline              # everything, including the evasion gate
    python -m skillguard.pipeline train        # one stage: data, train or evaluate
"""
from __future__ import annotations

import argparse
import subprocess
import sys

STAGES = {"data": ["data", "embeddings", "dedup"], "train": ["train", "gate"],
          "evaluate": ["evaluate", "shift", "challenge", "report"]}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", nargs="?", choices=["all", *STAGES], default="all")
    chosen = p.parse_args().stage
    for stage, modules in STAGES.items():
        if chosen in ("all", stage):
            for m in modules:
                print(f"== {m}", flush=True)
                # A new process per step, so memory is returned before the next one starts.
                code = subprocess.call([sys.executable, "-m", f"skillguard.{m}"])
                if code:
                    return code
    return 0


if __name__ == "__main__":
    sys.exit(main())
