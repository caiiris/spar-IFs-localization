"""Runs lanes of commands, one after the other inside a lane, lanes in parallel. At most 2 lanes per GPU.

    python runner.py LANES.txt [--price 1.95] [--dry]

LANES.txt: one job per line, `LANE GPU COMMAND...`; blank lines and # comments ignored. Jobs with the same LANE run in file
order on that GPU; a failed job is recorded and the lane goes on to the next. Each job's output goes to
<results>/_runner/logs/<lane>_<nn>.log; every start and end (time, exit code, seconds, command) goes to
<results>/_runner/runner.log. With --price (dollars per hour for the machine) the log also carries the cost since the
runner started. A file <results>/_runner/STOP makes every lane stop before its next job (running jobs finish).
"""
import argparse
import os
import subprocess
import threading
import time
from collections import OrderedDict

import common as C

D = C.RES / "_runner"
lock = threading.Lock()


def log(msg):
    with lock:
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S %Z')} {msg}"
        print(line, flush=True)
        with open(D / "runner.log", "a") as f:
            f.write(line + "\n")


def lane(name, gpu, cmds, t0, price):
    for i, cmd in enumerate(cmds):
        if (D / "STOP").exists():
            log(f"{name} STOPPED before job {i} (STOP file)")
            return
        path = D / "logs" / f"{name}_{i:02d}.log"
        log(f"{name} gpu{gpu} START {i} :: {cmd} :: {path.name}")
        t = time.time()
        with open(path, "w") as f:
            rc = subprocess.call(cmd, shell=True, stdout=f, stderr=subprocess.STDOUT, env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu)))
        cost = f" :: ${price * (time.time() - t0) / 3600:.2f} since start" if price else ""
        log(f"{name} gpu{gpu} {'END' if rc == 0 else 'FAIL'} {i} exit {rc} {time.time() - t:.0f}s{cost}")
    log(f"{name} LANE_DONE")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("file")
    ap.add_argument("--price", type=float, default=0)
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    lanes = OrderedDict()
    for line in open(a.file):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        name, gpu, cmd = line.split(None, 2)
        lanes.setdefault(name, (int(gpu), []))
        assert lanes[name][0] == int(gpu), f"lane {name} is on two GPUs"
        lanes[name][1].append(cmd)
    per_gpu = {}
    for name, (gpu, _) in lanes.items():
        per_gpu.setdefault(gpu, []).append(name)
    assert all(len(v) <= 2 for v in per_gpu.values()), f"more than 2 lanes on a GPU: {per_gpu}"
    if a.dry:
        for name, (gpu, cmds) in lanes.items():
            print(f"{name} (gpu {gpu}):")
            for c in cmds:
                print("   ", c)
        return
    (D / "logs").mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    log(f"RUNNER START {a.file}, lanes {dict((k, v[0]) for k, v in lanes.items())}, price ${a.price}/h")
    ts = [threading.Thread(target=lane, args=(n, g, c, t0, a.price)) for n, (g, c) in lanes.items()]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    log(f"RUNNER DONE {(time.time() - t0) / 3600:.2f} h" + (f", ${a.price * (time.time() - t0) / 3600:.2f}" if a.price else ""))


if __name__ == "__main__":
    main()
