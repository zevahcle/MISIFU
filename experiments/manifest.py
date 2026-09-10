"""The one way a run records its numbers.

Every experiment writes exactly one manifest per (system, dataset, config,
seed) via write_manifest(). The `macros` dict is the contract with the
paper: tools/numbers.py merges the macros of every manifest under
experiments/results/v4/ into paper/numbers.tex, and duplicate keys with
disagreeing values fail the build — the Table-2-vs-Table-7 class of bug
becomes a build error.

Macro keys are free-form paths, e.g. "sift1m/misi/qps@0.99" or
"deep100m/build/graft-quality-s". Values: numbers or short strings.
"""
import json
import pathlib
import platform
import subprocess
import time
import uuid

RESULTS_DIR = pathlib.Path(__file__).resolve().parent / "results" / "v4"


def _git_state(repo=None):
    repo = repo or pathlib.Path(__file__).resolve().parent.parent
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                                cwd=repo, capture_output=True, text=True,
                                check=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain"],
                                    cwd=repo, capture_output=True, text=True,
                                    check=True).stdout.strip())
    except Exception:
        commit, dirty = "unknown", True
    return commit, dirty


def write_manifest(name, *, system, dataset, config, results, seed=None,
                   macros=None, queries=None, hardware=None, notes=""):
    """Write experiments/results/v4/<name>.json and return its path.

    name     : file stem, unique per (system, dataset, config, seed)
    system   : {"name": "misi|hnswlib|napp|graft|diskann", ...}
    dataset  : {"name", "n", "d", "metric"}
    config   : full configuration — every knob that affects the numbers
    results  : the measurements
    macros   : {"path/like/this": value} — what the paper may cite
    """
    commit, dirty = _git_state()
    doc = {
        "run_id": str(uuid.uuid4()),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "system": {**system, "commit": commit, "dirty": dirty},
        "dataset": dataset,
        "queries": queries or {},
        "hardware": hardware or {          # machine class only: no hostname in a released record
            "machine": platform.machine(),
            "platform": platform.platform(),
        },
        "config": config,
        "seed": seed,
        "results": results,
        "macros": macros or {},
        "notes": notes,
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / f"{name}.json"
    path.write_text(json.dumps(doc, indent=1, sort_keys=False))
    return path
