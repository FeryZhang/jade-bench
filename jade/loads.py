"""Co-located CPU load generators that emulate a shared embedded processor core."""
from __future__ import annotations

import os
import subprocess
import sys
import time

LOADS = ("idle", "contended", "bursty")
_CONTENDED = "while True: pass"
_BURSTY = ("import time,random\nrandom.seed({seed})\nwhile True:\n"
           "    t=time.perf_counter()+random.expovariate(1/{busy})\n"
           "    while time.perf_counter()<t: pass\n"
           "    time.sleep(random.expovariate(1/{idle}))\n")


def pin_current_process(cpu) -> None:
    """Pin the calling process to one core (no-op when ``cpu`` is None or unsupported)."""
    if cpu is not None and hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, {int(cpu)})


def start(load: str, cpu=None, busy_s: float = 1.5, idle_s: float = 1.5, seed: int = 7, settle_s: float = 0.5):
    """Start the co-located load of a condition: ``idle`` (none), ``contended`` (a CPU-bound process
    for the whole run) or ``bursty`` (exponential busy/sleep periods)."""
    if load == "idle":
        return None
    if load == "contended":
        code = _CONTENDED
    elif load == "bursty":
        code = _BURSTY.format(seed=seed, busy=busy_s, idle=idle_s)
    else:
        raise ValueError(f"unknown load condition {load!r}; expected one of {LOADS}")
    pre = (lambda: pin_current_process(cpu)) if cpu is not None else None
    proc = subprocess.Popen([sys.executable, "-c", code], preexec_fn=pre)
    time.sleep(settle_s)
    return proc


def stop(proc) -> None:
    if proc is not None:
        proc.kill()
        proc.wait()
