"""Run the publication checks and emit an observed, machine-readable test summary."""

from argparse import ArgumentParser
from importlib.metadata import version
import json
from pathlib import Path
import platform
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

from verify_evidence import HERE, ROOT


def run_summary():
    python = sys.executable
    result = {"environment": {"python": platform.python_version(), "os": platform.system(),
                             "versions": {name: version(name) for name in
                                          ("numpy","pandas","scipy","scikit-learn","h5py","matplotlib","python-docx")}},
              "head": subprocess.check_output(["git","rev-parse","HEAD"], cwd=ROOT, text=True).strip(),
              "checks": []}
    with TemporaryDirectory() as temporary:
        config = [
            ("Published release", ["model_training/rail_care/check_benchmark_release.py"]),
            ("Historical aggregate audit", ["model_training/rail_care/audit_published_evidence.py"]),
            ("Phase II evidence", ["research/phase2/summarize_evidence.py"]),
            ("Phase III full public aggregate", ["research/phase3/summarize_phase3.py","--require-full","--output",temporary]),
            ("Phase IV archive replay", ["research/phase4/replay_statistics.py","--check"]),
            ("Phase V frozen evidence", ["research/submission/reproduction/verify_evidence.py","--check"]),
        ]
        for label, pattern in (("Selector", "test_referral_selection.py"), ("Phase II", "test_phase2*.py"),
                               ("Phase III", "test_phase3*.py"), ("Phase IV", "test_phase4*.py"),
                               ("Phase V", "test_submission.py")):
            directory = "research/submission/reproduction" if label == "Phase V" else "model_training/rail_care"
            config.append((f"{label} tests", ["-m","unittest","discover","-s",directory,"-p",pattern,"-v"]))
        for label, argv in config:
            start = perf_counter()
            proc = subprocess.run([python,*argv], cwd=ROOT, capture_output=True, text=True,
                                  encoding="utf-8", errors="replace")
            found = re.search(r"Ran (\d+) tests?", proc.stderr)
            check = {"label": label, "exit_code": proc.returncode, "seconds": round(perf_counter()-start, 3),
                     "tests": int(found.group(1)) if found else None}
            result["checks"].append(check)
            print(label, proc.returncode, check["seconds"], check["tests"], flush=True)
            if proc.returncode:
                print(proc.stdout + proc.stderr, file=sys.stderr)
    return result


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE/"reproduction/test_summary.json")
    args = parser.parse_args()
    data = run_summary()
    args.output.write_text(json.dumps(data, indent=2, sort_keys=True)+"\n", encoding="utf-8")
    raise SystemExit(int(any(check["exit_code"] for check in data["checks"])))
