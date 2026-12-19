from __future__ import annotations

import csv
import os
import statistics
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HEAT = ROOT / "heat"

ENV = os.environ.copy()
ENV.setdefault("OMP_DYNAMIC", "FALSE")
ENV.setdefault("OMP_PROC_BIND", "close")
ENV.setdefault("OMP_PLACES", "cores")

# Part B rule:
# If a run exceeds 60 seconds, it must be treated as a timeout.
TIMEOUT_SECONDS = 60


def H():
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count() or 1


def thread_counts(h):
    return sorted(set(x for x in [1, 2, 3, 4, 8, h] if x <= h))


def parse_kv(s):
    d = {}
    for line in s.splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            d[k.strip()] = v.strip()
    return d


def run_heat(version, R, C, N, repeat=1):
    cmd = [
        str(HEAT),
        version,
        str(R),
        str(C),
        str(N),
        "--repeat",
        str(repeat),
    ]

    try:
        p = subprocess.run(
            cmd,
            cwd=ROOT,
            env=ENV,
            text=True,
            capture_output=True,
            timeout=TIMEOUT_SECONDS,
        )
    except subprocess.TimeoutExpired as exc:
        stdout = exc.stdout or ""
        stderr = exc.stderr or ""

        # Depending on Python version/platform, TimeoutExpired output may
        # occasionally be bytes even when text=True.
        if isinstance(stdout, bytes):
            stdout = stdout.decode(errors="replace")
        if isinstance(stderr, bytes):
            stderr = stderr.decode(errors="replace")

        # Raise a clear error so callers can distinguish timeout from a
        # normal non-zero exit and record status=timeout where appropriate.
        raise TimeoutError(
            f"command timed out after {TIMEOUT_SECONDS} seconds: {' '.join(cmd)}\n"
            f"STDOUT:\n{stdout}\n"
            f"STDERR:\n{stderr}"
        ) from exc

    if p.returncode:
        raise RuntimeError(
            f"command failed: {' '.join(cmd)}\n"
            f"STDOUT:\n{p.stdout}\n"
            f"STDERR:\n{p.stderr}"
        )

    return parse_kv(p.stdout)


def choose_repeat(G, threads, target=0.1):
    # Same repeat for all directly compared versions at a given G.
    pilots = []

    pilots.append(float(run_heat("sequential", G, G, 1, 1)["time_s"]))

    for version in ["data-parallel", "functional-parallel"]:
        for n in threads:
            pilots.append(float(run_heat(version, G, G, n, 1)["time_s"]))

    fastest = max(min(pilots), 1e-9)

    return max(
        1,
        min(
            200000,
            int(target / fastest + 0.999999),
        ),
    )


def write_csv(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_environment():
    out = ROOT / "results/environment.txt"

    parts = [
        (
            f"OMP_DYNAMIC={ENV['OMP_DYNAMIC']}\n"
            f"OMP_PROC_BIND={ENV['OMP_PROC_BIND']}\n"
            f"OMP_PLACES={ENV['OMP_PLACES']}\n"
            f"TASK6_TIMEOUT_SECONDS={TIMEOUT_SECONDS}\n"
        )
    ]

    cmds = [
        (
            "affinity_count",
            [
                "python3",
                "-c",
                "import os; print(len(os.sched_getaffinity(0)))",
            ],
        ),
        ("taskset", ["taskset", "-pc", str(os.getpid())]),
        ("lscpu", ["lscpu"]),
        ("lscpu_e", ["lscpu", "-e"]),
        ("gcc_version", ["gcc", "--version"]),
        ("nproc", ["nproc"]),
    ]

    for name, cmd in cmds:
        try:
            p = subprocess.run(
                cmd,
                text=True,
                capture_output=True,
                env=ENV,
                timeout=TIMEOUT_SECONDS,
            )
            parts.append(
                f"\n## {name}\n"
                f"$ {' '.join(cmd)}\n"
                f"{p.stdout}{p.stderr}"
            )
        except subprocess.TimeoutExpired:
            parts.append(
                f"\n## {name}\n"
                f"TIMEOUT after {TIMEOUT_SECONDS} seconds\n"
            )
        except FileNotFoundError as exc:
            parts.append(
                f"\n## {name}\n"
                f"UNAVAILABLE: {exc}\n"
            )

    out.write_text("".join(parts))
    return out
