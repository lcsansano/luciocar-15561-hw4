"""Regenerate every table, figure and the webpage from the ticket data.

Run from the project root:
    .venv/bin/python run_all.py

Steps are added to ``STEPS`` as the pipeline is built.
"""

import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "processed" / "tickets.csv"

RAW = ROOT / "data" / "raw" / "party_tickets_anonymized_with_weather.csv"

STEPS = [
    # Only the organizer has the raw export; everyone else starts from the
    # published data/processed/tickets.csv, so this step is skipped for them.
    ("Prepare public ticket table", ["-m", "src.prepare"], {}),
    # Each analysis runs for both setups (A: parties 1-6 -> 7-8;
    # B: party 8 left out, 1-5 -> 6-7). See src/config.py.
    ("Setup A: train and evaluate models", ["-m", "src.evaluate"], {"NOSHOW_SETUP": "A"}),
    ("Setup A: explain", ["-m", "src.explain"], {"NOSHOW_SETUP": "A"}),
    ("Setup A: door-ticket decision", ["-m", "src.decision"], {"NOSHOW_SETUP": "A"}),
    ("Setup B: train and evaluate models", ["-m", "src.evaluate"], {"NOSHOW_SETUP": "B"}),
    ("Setup B: explain", ["-m", "src.explain"], {"NOSHOW_SETUP": "B"}),
    ("Setup B: door-ticket decision", ["-m", "src.decision"], {"NOSHOW_SETUP": "B"}),
    ("Setup C: train and evaluate models", ["-m", "src.evaluate"], {"NOSHOW_SETUP": "C"}),
    ("Setup C: explain", ["-m", "src.explain"], {"NOSHOW_SETUP": "C"}),
    ("Setup C: door-ticket decision", ["-m", "src.decision"], {"NOSHOW_SETUP": "C"}),
    ("Build webpage", ["-m", "src.build_site"], {"NOSHOW_SETUP": "A"}),
]


def run_step(name, args, env_extra):
    """Run one pipeline step with the current Python interpreter.

    Args:
        name (str): Label printed before the step runs.
        args (list[str]): Arguments after the interpreter, e.g. ``-m``
            plus a module name.
        env_extra (dict[str, str]): Extra environment variables, e.g.
            the setup to run.

    Returns:
        None.

    Raises:
        SystemExit: If the step exits with a non-zero code; the
            remaining steps are not run.
    """
    print(f"==> {name}", flush=True)
    start = time.time()
    result = subprocess.run([sys.executable, *args], cwd=ROOT,
                            env={**os.environ, **env_extra})
    if result.returncode != 0:
        raise SystemExit(f"Step failed: {name} (exit {result.returncode})")
    print(f"    done in {time.time() - start:.1f}s", flush=True)


def main():
    """Run all pipeline steps in order.

    Returns:
        None.
    """
    if not STEPS:
        print("Pipeline not built yet: no steps registered in run_all.py.")
        return
    for name, args, env_extra in STEPS:
        if args == ["-m", "src.prepare"] and (DATA.exists() or not RAW.exists()):
            print(f"==> {name}: skipped (using existing {DATA.relative_to(ROOT)})")
            continue
        run_step(name, args, env_extra)


if __name__ == "__main__":
    main()
