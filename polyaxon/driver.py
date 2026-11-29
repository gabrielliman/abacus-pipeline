#!/usr/bin/env python3
"""Campaign driver for abacus-pipe jobs (polyax.md rules): resumable TSV state, submits while at most MAX_ACTIVE
abacus-pipe jobs are active and the node is not crowded (counting every user's runs), downloads finished jobs ONE AT
A TIME into a fresh directory, checks the pod uuid in environment.txt, extracts bundle.tar.gz and records the run in
polyaxon/runs.tsv.

Usage (from the repo root; run it as a systemd user unit, see driver_start.sh):
    driver.py QUEUE.tsv STATE.tsv RAW_DIR [--dry]
QUEUE lines: suffix<TAB>ABACUS_JOB_ENV[<TAB>gpus]
"""
import csv
import datetime as dt
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import time

PLX = os.environ.get("ABACUS_PLX", "/mnt/scratch/scheduler/prism-research/polyaxon/plx_main_host.py")
PROJ = "kunumi/hpc4ai"
PREFIX = "abacus-pipe-"
MAX_ACTIVE = int(os.environ.get("ABACUS_MAX_ACTIVE", 2))
NODE_MAX = int(os.environ.get("ABACUS_NODE_MAX", 6))  # do not submit while >= this many runs (any user) are active
FINAL = {"succeeded", "failed", "stopped", "upstream_failed", "skipped", "done"}
ACTIVE = {"created", "compiled", "queued", "scheduled", "starting", "running", "processing", "on_schedule", "warning", "retrying"}
COLS = ["suffix", "gpus", "env", "uuid", "submitted_utc", "status", "downloaded"]


def log(msg):
    print(f"{dt.datetime.now(dt.timezone.utc):%m-%d %H:%M:%S} {msg}", flush=True)


def load(path):
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        return {r["suffix"]: r for r in csv.DictReader(f, delimiter="\t")}


def save(path, st):
    tmp = path + ".tmp"
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, COLS, delimiter="\t")
        w.writeheader()
        w.writerows(st.values())
    os.replace(tmp, path)


def queue(path):
    q = []
    for line in open(path):
        if not line.strip() or line.startswith("#"):
            continue
        parts = line.rstrip("\n").split("\t")
        q.append((parts[0], parts[1], parts[2] if len(parts) > 2 and parts[2] else "1"))
    return q


def runs():
    out = subprocess.run([PLX, "ops", "ls", "-p", PROJ, "--limit", "80", "-o", "json"], capture_output=True, text=True, timeout=300).stdout
    return json.loads(out[out.index("{"):])["results"]


def submit(suffix, env, gpus):
    e = dict(os.environ, ABACUS_JOB_SUFFIX=suffix, ABACUS_JOB_ENV=env, ABACUS_GPUS=gpus)
    out = subprocess.run(["polyaxon/submit.sh"], env=e, capture_output=True, text=True, timeout=1800)
    m = re.search(r"([0-9a-f]{32})", (out.stdout + out.stderr).replace("\n", ""))
    if not m:
        raise RuntimeError(f"submit {suffix} failed: {out.stdout[-600:]} {out.stderr[-600:]}")
    git = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    cmd = f'ABACUS_JOB_SUFFIX={suffix} ABACUS_GPUS={gpus} ABACUS_DATA_DIR={os.environ.get("ABACUS_DATA_DIR", "")} ABACUS_JOB_ENV="{env}" polyaxon/submit.sh'
    with open("polyaxon/runs.tsv", "a") as f:
        f.write(f"{suffix}\t{m.group(1)}\t{dt.datetime.now(dt.timezone.utc):%Y-%m-%dT%H:%M:%SZ}\t{git}\t{cmd}\n")
    return m.group(1)


def download(r, raw):
    dest = os.path.join(raw, f"{r['suffix']}-{r['uuid'][:8]}")
    shutil.rmtree(dest, ignore_errors=True)  # retries start from an empty directory
    os.makedirs(dest)
    subprocess.run([PLX, "ops", "artifacts", "-p", PROJ, "-uid", r["uuid"], "-d", "outputs", "--path", dest],
                   capture_output=True, text=True, timeout=3600, check=True)
    env_txt = os.path.join(dest, "outputs", "environment.txt")
    bundle = os.path.join(dest, "outputs", "bundle.tar.gz")
    if os.path.exists(bundle):
        ext = os.path.join(dest, "bundle")
        os.makedirs(ext)
        with tarfile.open(bundle) as t:
            t.extractall(ext, filter="data")  # untrusted archive: no absolute paths / links outside
        env_txt = os.path.join(ext, "environment.txt") if os.path.exists(os.path.join(ext, "environment.txt")) else env_txt
    uuids = set(re.findall(r"run_uuid: ([0-9a-f]{32})", open(env_txt, errors="replace").read()))
    if uuids != {r["uuid"]}:
        raise RuntimeError(f"{r['suffix']}: environment.txt uuid {uuids} != {r['uuid']} (mixed artifacts?)")
    log(f"{r['suffix']}: downloaded to {dest} ({'bundle' if os.path.exists(bundle) else 'no bundle'})")


def main():
    qpath, spath, raw = sys.argv[1:4]
    os.makedirs(raw, exist_ok=True)
    st = load(spath)
    q = [x for x in queue(qpath) if x[0] not in st]
    log(f"{len(st)} jobs in state, {len(q)} to submit (max active {MAX_ACTIVE}, node max {NODE_MAX})")
    if "--dry" in sys.argv:
        for x in q:
            print(*x, sep="\t")
        return
    while True:
        try:
            rs = runs()
        except Exception as e:  # noqa: BLE001
            log(f"ops ls failed: {e}")
            time.sleep(120)
            continue
        by_uuid = {x["uuid"]: x for x in rs}
        for r in st.values():
            if r["uuid"] in by_uuid:
                r["status"] = by_uuid[r["uuid"]]["status"]
        save(spath, st)
        for r in st.values():  # sequential downloads only
            if r["status"] in FINAL and r["downloaded"] not in ("1", "err3"):
                try:
                    download(r, raw)
                    r["downloaded"] = "1"
                except Exception as e:  # noqa: BLE001
                    n = int(r["downloaded"][3:]) + 1 if r["downloaded"].startswith("err") else 1
                    r["downloaded"] = f"err{n}"
                    log(f"download {r['suffix']} failed ({n}): {e}")
                save(spath, st)
        node_active = [x for x in rs if x["status"] not in FINAL]
        mine = [x for x in node_active if x["name"].startswith(PREFIX)]
        while q and len(mine) < MAX_ACTIVE and len(node_active) < NODE_MAX:
            suffix, env, gpus = q.pop(0)
            uid = submit(suffix, env, gpus)
            st[suffix] = {"suffix": suffix, "gpus": gpus, "env": env, "uuid": uid, "downloaded": "0", "status": "created",
                          "submitted_utc": f"{dt.datetime.now(dt.timezone.utc):%Y-%m-%d %H:%M}"}
            save(spath, st)
            mine.append({"uuid": uid})
            node_active.append({"uuid": uid})
            log(f"submitted {suffix} {uid[:8]} ({len(mine)} mine, {len(node_active)} on node)")
            time.sleep(30)
        if not q and all(r["status"] in FINAL and r["downloaded"] in ("1", "err3") for r in st.values()):
            log("campaign done")
            return
        time.sleep(180)


if __name__ == "__main__":
    main()
