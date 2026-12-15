"""
One-Click End-to-End Reproduction Runner (2026 CUMCM Problem C)
=================================================================
Executes the complete causal modeling, optimization, sensitivity sweep,
independent physical/billing audit, LaTeX table/figure build, and optional
XeLaTeX PDF compilation pipeline without writing Python bytecode caches.

Usage:
  python -B run_all.py [--workdir PATH] [--skip-sensitivity] [--with-pdf]
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import List


PIPELINE_SCRIPTS: List[str] = [
    "src/preprocess.py",
    "src/benchmark_jan.py",
    "src/problem1_lp.py",
    "src/problem2_saa.py",
    "src/problem3_mpc.py",
    "src/problem4_price.py",
    "src/eda_stats.py",
    "src/run_sensitivity.py",
    "src/audit.py",
    "src/build_tables.py",
    "src/plot_figures.py",
    "src/optimization_extensions.py",
]


def resolve_workdir(cli_workdir: str | None) -> Path:
    if cli_workdir:
        p = Path(cli_workdir).resolve()
        if not (p / "附件").exists() or not (p / "src").exists():
            raise FileNotFoundError(
                f"Specified --workdir '{p}' must contain both '附件/' (read-only) and 'src/'."
            )
        return p

    here = Path(__file__).resolve().parent
    cwd = Path.cwd().resolve()
    candidates = [here, cwd, here.parent.parent]
    for cand in candidates:
        if (cand / "附件").exists() and (cand / "src").exists():
            return cand
    raise FileNotFoundError(
        "Could not locate a working root containing both '附件/' and 'src/'. "
        "Please place read-only '附件/' alongside 'src/' or pass --workdir PATH."
    )


def run_step(cmd: List[str], cwd: Path, env: dict[str, str], label: str) -> None:
    print(f"\n[RUN] {label}: {' '.join(cmd)}", flush=True)
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=str(cwd), env=env)
    elapsed = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"Step failed ({label}) with exit code {proc.returncode}")
    print(f"[OK]  {label} ({elapsed:.2f}s)", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="One-click reproduction for 2026 CUMCM Problem C")
    parser.add_argument("--workdir", type=str, default=None, help="Root directory containing 附件/ and src/")
    parser.add_argument("--skip-sensitivity", action="store_true", help="Skip 334-day sensitivity sweep")
    parser.add_argument("--with-pdf", action="store_true", help="Also run latexmk -xelatex on paper/main.tex")
    args = parser.parse_args()

    workdir = resolve_workdir(args.workdir)
    print(f"Working directory: {workdir}")
    print(f"Python executable: {sys.executable}")

    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"

    t_all = time.perf_counter()
    for rel_script in PIPELINE_SCRIPTS:
        if args.skip_sensitivity and rel_script in ("src/run_sensitivity.py", "src/optimization_extensions.py"):
            print(f"\n[SKIP] {rel_script} (--skip-sensitivity)")
            continue
        script_path = workdir / rel_script
        run_step([sys.executable, "-B", str(script_path)], cwd=workdir, env=env, label=rel_script)

    if args.with_pdf:
        paper_dir = workdir / "paper"
        if not (paper_dir / "main.tex").exists():
            raise FileNotFoundError(f"Missing LaTeX source: {paper_dir / 'main.tex'}")
        run_step(
            ["latexmk", "-xelatex", "-interaction=nonstopmode", "-cd", "paper/main.tex"],
            cwd=workdir,
            env=env,
            label="latexmk paper/main.tex",
        )

    print(f"\nALL STEPS COMPLETED SUCCESSFULLY in {time.perf_counter() - t_all:.2f}s.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
