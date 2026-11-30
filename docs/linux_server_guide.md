# Code Golf Benchmark 2.2.0 — Linux Server Deployment and Run Guide

See the root README for runtime commands and defaults. This guide covers Linux deployment and resource planning. Historical model probes and audit conclusions are stored separately in `analysis/`; they are not deployment requirements or guarantees of current endpoint behavior.

For an existing working installation, see [the 2.2.0 upgrade checklist](release_2.2.0.md). The image recipe and pinned host dependencies are unchanged, so a matching existing agent image can be reused.

## 1. System requirements and resource planning

| Item | Requirement | Notes |
|------|-------------|-------|
| OS / Docker | Linux x86_64 + Docker Engine ≥20.10 | The code always uses `--add-host host.docker.internal:host-gateway` (natively supported by Engine ≥20.10 / Docker Desktop); the harness has no Windows-only paths (the `MSYS_NO_PATHCONV` branch is a no-op on Linux) |
| Host Python | ≥3.10 | `pip install -r requirements.txt` (on servers in China configure a PyPI mirror first); the image provides Python 3.11.9; all candidate parsing, validation and execution use its /usr/local/bin/python3, while host Python only orchestrates |
| Memory / CPU | `--docker-memory 2g` + `--cpus 2.0` per container by default | `--parallel` is converged automatically by the harness, see §4 |
| Disk | Size depends on unique reasoning, tool output, sources and verification logs; leave room for incomplete runs and archives | 2.1.4 stores unique transcript content in a compressed SQLite database. Historical JSON arrays could exceed 1 GB per task; old pilot averages are not a sizing ceiling. Archive the manifest and its database together. |
| Network | The server can reach the target API endpoint directly | At run time containers only allow bridge+DNS (evaluation semantics); **building the image** additionally needs access to deb.nodesource.com and registry.npmjs.org (for restricted networks see the save/load channel in §2) |

## 2. Deployment steps (one-off)

The public checkout includes the task manifests, generators, and SHA-256 checksums. Follow the [data preparation steps](../README.en.md#prepare-the-data) to download the competition archive from Kaggle and extract it outside the checkout. Replace `REPOSITORY_URL` with the GolfBench repository URL. If the archive extracts to a nested directory, adjust `--source` to point to the directory that directly contains the original `taskNNN.json` files.

```bash
# 0) Clone the source and enter the checkout
git clone REPOSITORY_URL golfbench
cd golfbench

# 1) Host-side dependencies
pip install -r requirements.txt

# 2) Import the extracted Kaggle task files
python -m tools.install_task_data --source ../golfbench-data --original-numbering

# 3) Build the image (claude-code@2.1.250 / codex@0.150.1 / minimal-agent, versions
#    pinned in Dockerfile.agent)
#    Server / restricted network: just run the one-shot script in the repository —
#    it probes reachable registries for the base image (bypassing the dead mirror
#    entries in daemon.json), builds with CN mirror parameters and smoke-tests;
#    the equivalent manual commands are in the next section:
./docker-build-on-server.sh            # or ./docker-build-on-server.sh my-tag:v1

# 4) Development self-check (no model calls or Docker; loopback HTTP required)
python -m unittest discover -s tests -p 'test_*.py' -v

# 5) API key — never write it into the repository/scripts (or pass --api-key per command)
export CG_API_KEY=sk-xxx

# 6) Smoke test: first run 1 task × the target combination (§3), confirm connectivity /
#    quota / curve, then scale out
```

On a successful import the tool prints `Verified 120 task files`. It checks both datasets before copying the files. The 96 `base` files go into `Start_test/tasks/` and the 24 `extra` files go into `Start_test/extra/tasks/`. For a complete local copy of the 2.2.0 task data, see the [local import instructions](task_data.md).

**Manual build behind a China-side network** (equivalent to the commands `docker-build-on-server.sh` runs internally; every image-source parameter in the Dockerfile can be overridden, see the header comment of Dockerfile.agent; use aliyun or tuna for apt/pip and npmmirror for node/npm):

```bash
docker build -f Dockerfile.agent -t code-golf-agent:latest \
    --build-arg APT_MIRROR=mirrors.tuna.tsinghua.edu.cn \
    --build-arg PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple \
    --build-arg NODE_TARBALL_URL=https://registry.npmmirror.com/-/binary/node/v22.23.2/node-v22.23.2-linux-x64.tar.xz \
    --build-arg NPM_REGISTRY=https://registry.npmmirror.com/ \
    .
```

Step [1/4] of `docker-build-on-server.sh` fetches the base image automatically (manual equivalent): it first tries docker.io directly, and if that fails it probes the public proxies one by one (docker.m.daocloud.io and others), does `docker pull <host>/library/python:3.11.9-slim-bookworm` with an **explicit hostname** and then `docker tag`s it back to `python:3.11.9-slim-bookworm` — the explicit hostname **bypasses the registry-mirrors in daemon.json** (registry-mirrors only apply to the bare docker.io name), so dead mirror-site entries need no changes; once an image of that name exists locally, the FROM in `docker build` no longer pulls anything. When every source is unreachable: name a source explicitly with `BASE_IMAGE_REMOTE=<host> ./docker-build-on-server.sh` (e.g. a personal Aliyun accelerator), or pre-load it via save/load (`docker load` injects it straight into the local store, likewise bypassing the registry). Only if the build still fails should you fall back to save/load of the whole image.

## 3. Run modes

```bash
# One process per combination (agent × model): task list + in-process parallelism K
# (task-level exceptions are already isolated as ERR and do not abort later tasks)
python run.py --agent codex --model deepseek-flash \
    --api-url "https://api.deepseek.com/v1" --api-key "$CG_API_KEY" \
    --max-output-tokens 3000000 --sample-interval 20000 \
    --target-level hard --tasks 1,2,3,4,5,6 \
    --parallel 4 --timeout 28800 \
    --output-dir step2/codex-dsf --log-file step2/codex-dsf.log

# Tool-using GPT runs use Codex with the Responses API.
python run.py --agent codex --model gpt-5.6-luna \
    --api-url "https://api.openai.com/v1" --api-key "$CG_API_KEY" \
    --max-output-tokens 3000000 --target-level hard --limit 10 \
    --output-dir step2/codex-gpt

# For long runs prefer tmux (attach any time to watch; the stdout task-progress
# lines flush in real time, so redirection works just as well)
nohup python run.py … > step2/codex-dsf.out 2>&1 &
```

Key points:
- Use tmux/nohup for long runs. Interrupted tasks are recorded with their retained artifacts; restarting the benchmark creates a fresh trial and does not automatically resume an interrupted CLI session;
- A non-empty `--output-dir` is preserved: each run creates a new `run_<timestamp>_<id>/` subdirectory instead of overwriting earlier runs. Use a fresh directory per round only when you want one output tree per round;
- K is min(machine ceiling, backend quota) (§4); start small and grow: 1-task smoke test → 3-task trial → full scale-out;
- Default time controls (normally no need to change): task wall clock 8h (`--timeout`/`TASK_TIMEOUT`), verify watchdog 180s (`VERIFY_TIMEOUT`), bridge httpx read 2h, disconnect-drain idle 600s — the first two can be overridden by env. In the pilot, a single run had a median of ~1.1h and a p90 of ~4.3h (the long tail of hard tasks can approach the 8h wall clock), so leave margin when scheduling;
- End-of-run quality gate: check `artifact_save.complete`, including the database referenced by the v2 `messages.json` manifest. Archive the whole task directory with its final source and progress curve; historical `candidates/` and `samples/` are no longer persisted in 2.1.4. The message manifest alone contains no transcript text. `Final.py` is required for a passed result, while incomplete/failed tasks still retain their evidence.

## 4. Parallelism ceiling and sizing

Each experiment may run its Agent and its independent judge together. With the default 2 GiB/2 CPU Agent and 2 GiB/2 CPU judge, `--parallel K` is converged to
`max(1, min(⌊0.7 × RAM_GiB / 4⌋, ⌊0.7 × cores / 4⌋))`; for a custom Agent memory limit use `Agent_GiB + 2` as the RAM denominator (a 70% ceiling on both the memory and the CPU axis: it prevents an OOM from restarting the whole batch, and prevents the verify watchdog from a false 124 under CPU contention; when `docker info` is unreadable it fails open, does not converge, and WARNs).

| Host spec | Formula result K | Notes |
|-----------|------------------|-------|
| 16 GiB / 8 cores | min(2, 1) = 1 | Enough for smoke tests |
| 32 GiB / 16 cores | min(5, 2) = 2 | |
| 64 GiB / 32 cores | min(11, 5) = 5 | **CPU hits the ceiling first**; requires backend quota ≥K |

API requests are FIFO only inside each experiment/trial; different experiments can have requests in flight together. Cooldown, circuit breaking and terminal authentication failures belong to that experiment, including repeated runs of the same task. Judge workers likewise serialize only within one experiment. The shared 3-second startup gate staggers container admission before experiments start; it is not a global API queue. Provider-side quota and shared CPU/disk/network can still affect measured latency; size K to the provider quota and machine limit. Each experiment handles its own 429/backoff without pausing siblings.

## 5. Common Linux issues

| Symptom | Diagnosis / handling |
|---------|----------------------|
| `docker build` reports `load metadata for docker.io/...` + `no such host` / `dial tcp` | The `registry-mirrors` in `/etc/docker/daemon.json` point at a mirror site that has shut down (e.g. the NetEase mirror `hub-mirror.c.163.com` is NXDOMAIN now), and docker.io is unreachable directly. **Building this image needs no change to daemon.json**: just run `./docker-build-on-server.sh` — the script pulls+retags from a proxy source probed reachable using an explicit hostname, bypassing registry-mirrors (which only apply to the bare docker.io name). You only need to fix daemon.json if the server also does day-to-day `docker pull` of bare-name images (clear that entry, or switch to a working source such as a personal Aliyun accelerator) |
| `docker build` breaks at deb.nodesource.com / registry.npmjs.org | On a CN network the build also needs these two to be reachable (Node installation inside the Dockerfile). Rather than configuring a proxy/mirror per source, **the recommended option is to skip the server-side build entirely**: on a machine with internet access, `docker build` and then `docker save code-golf-agent:latest \| gzip > agent-image.tar.gz` → copy to the server and `docker load` (the image contains all CLIs and dependencies, solving the base image + Node + npm network needs in one shot) |
| Container won't start / no network inside the container | Engine <20.10 has no `host-gateway` → upgrade Engine |
| `egress_firewall` not active in the summary | The firewall needs iptables in the image (already installed by the Dockerfile) and `NET_ADMIN`/`NET_RAW` capabilities; the agent container is **not** `--privileged` (2.1.2+), so a `:ro` host bind cannot be remounted by the agent. On failure the firewall **fails open**, not blocking the agent but recorded faithfully — check that field first before deciding whether to re-run |
| The log says "docker resource guard skipped" | `docker info` is unreadable (daemon/permissions) and parallelism was not converged → control K manually |
| Leftover containers | A normal exit removes them automatically with `docker rm -f`; when the parent process is killed with -9 they linger → `docker ps -a --filter name=cgbm-` then `docker rm -f` |
| Bursts of 429 | §4; start with a 1-task smoke test to observe the remaining quota |
| Disk fills up | 2.1.4 deduplicates transcript text in `messages-*.sqlite`; archive the whole task directory. Legacy arrays can be copied to the compact format with `python -m tools.compact_transcript OLD_TRIAL --output NEW_EMPTY_TRIAL`; original files are preserved. |
| A single run approaches the 8h wall clock | The long tail of hard tasks (the pilot also has 6h+ records); look at `timed_out` in the summary and the tail of the curve, and confirm whether it is making progress or hung before deciding to adjust `--timeout` |

## 6. Windows/macOS dev machine ⇄ Linux server

- The same source checkout and `requirements.txt` work on both hosts. Prepare the task data in each checkout using §2. Container paths are POSIX (`MSYS_NO_PATHCONV` prevents path rewriting in Windows Git Bash).
- Docker Desktop's resource allocation (as reflected by `docker info`) also feeds the convergence formula in §4, behaving the same as on Linux; plan K and the number of concurrent processes on the server using the spec table.
- Reusing the image across machines: build on the dev machine → `docker save` → `docker load` on the server (avoiding the server's npm network dependency).
- Summary/log timestamps are the local time of the machine that ran them: compare across machines in the running machine's time; the evaluation chunks (scheduled so that a batch does not drift across days) are timed in the server's time zone.
