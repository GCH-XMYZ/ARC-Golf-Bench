#!/usr/bin/env bash
# Code Golf Benchmark 2.2.0 — one-shot agent-image build for a Linux server
# ==========================================================================
# Solves the two classes of problem on restricted networks (e.g. a server in
# China), entirely on the server, with no cross-machine shipping:
#   1) The base image python:3.11.9-slim-bookworm is pulled by the Docker
#      daemon (if the registry-mirrors in daemon.json point at a mirror site
#      that has shut down it reports "no such host") — this script bypasses
#      the daemon config, doing docker pull explicitly from a "registry host
#      probed reachable" and then retagging; once an image of that name
#      exists locally, the FROM in docker build no longer pulls anything.
#   2) Inside the Dockerfile, apt/node/npm/pip go through CN mirrors (build
#      arguments, default tuna/npmmirror, see the header comment of
#      Dockerfile.agent; all overridable with same-named env vars).
#
# Usage:  ./docker-build-on-server.sh [tag]
#         tag defaults to code-golf-agent:latest
#   Optional env vars (overriding the defaults):
#       APT_MIRROR / PIP_INDEX_URL / NODE_TARBALL_URL / NPM_REGISTRY  image build args
#       BASE_IMAGE_REMOTE  explicitly set the base-image source host, e.g.:
#                           BASE_IMAGE_REMOTE=xxxx.mirror.aliyuncs.com (personal Aliyun
#                           accelerator, without https://; /library/ is appended
#                           automatically) — setting it skips auto-probing
# Prerequisites: this directory contains Dockerfile.agent and
# examples/minimal_agent.py (the build context needs only these two)

set -euo pipefail

TAG="${1:-code-golf-agent:latest}"
BASE=python:3.11.9-slim-bookworm
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# ── Build args (CN mirrors by default; all overridable via env) ─────────
APT_MIRROR="${APT_MIRROR:-mirrors.tuna.tsinghua.edu.cn}"
PIP_INDEX_URL="${PIP_INDEX_URL:-https://pypi.tuna.tsinghua.edu.cn/simple}"
NODE_TARBALL_URL="${NODE_TARBALL_URL:-https://registry.npmmirror.com/-/binary/node/v22.23.2/node-v22.23.2-linux-x64.tar.xz}"
NPM_REGISTRY="${NPM_REGISTRY:-https://registry.npmmirror.com/}"

# ── 0) Self-check the base image ────────────────────────────────────────
echo "[1/4] checking base image ${BASE} ..."
if docker image inspect "${BASE}" >/dev/null 2>&1; then
    echo "      already present locally, skipping pull"
else
    # hosts never carry a scheme (for docker pull); curl probing adds https://
    reachable() {  # $1 = bare host
        local code
        code="$(curl -sI --connect-timeout 6 --max-time 10 -o /dev/null \
                 -w '%{http_code}' "https://$1/v2/" 2>/dev/null || true)"
        case "$code" in 200|301|302|307|308|401|403) return 0;; *) return 1;; esac
    }
    pull_and_tag() {  # $1 = bare host; returns 0 after a successful retag
        local full="$1/library/${BASE}"
        echo "      trying ${full} ..."
        if docker pull "${full}" >/dev/null 2>&1; then
            docker tag "${full}" "${BASE}"
            echo "      ready: ${BASE}"
            return 0
        fi
        echo "      (pull of ${full} failed, trying the next source)"
        return 1
    }
    if [ -n "${BASE_IMAGE_REMOTE:-}" ]; then
        # explicit source (e.g. a personal Aliyun accelerator): strip the
        # scheme / trailing slash, then use it as-is
        host="${BASE_IMAGE_REMOTE#https://}"; host="${host#http://}"; host="${host%/}"
        if ! pull_and_tag "$host"; then exit 1; fi
    elif reachable registry-1.docker.io; then
        echo "      docker.io reachable directly ..."
        if ! docker pull "${BASE}" >/dev/null; then
            echo "      docker.io pull failed, trying mirror proxies ..."
            for host in docker.m.daocloud.io docker.1ms.run hub.rat.dev; do
                reachable "$host" && pull_and_tag "$host" && break
            done
        fi
    else
        # docker.io unreachable directly: probe the public proxies one by one
        # (reachability varies with the network; the first one that works wins)
        for host in docker.m.daocloud.io docker.1ms.run hub.rat.dev; do
            if reachable "$host"; then pull_and_tag "$host" && break; fi
        done
    fi
    if ! docker image inspect "${BASE}" >/dev/null 2>&1; then
        echo
        echo "[ERROR] No registry source is reachable. Options:"
        echo "  1) Export BASE_IMAGE_REMOTE pointing at a reachable mirror source"
        echo "     (e.g. a personal Aliyun accelerator):"
        echo "       BASE_IMAGE_REMOTE=xxxx.mirror.aliyuncs.com ./docker-build-on-server.sh"
        echo "  2) On a machine with internet access, docker pull ${BASE} then"
        echo "     pre-load it via save/load:"
        echo "       docker save ${BASE} | gzip > py-base.tar.gz   # machine with internet"
        echo "       gunzip -c py-base.tar.gz | docker load         # this server"
        exit 1
    fi
fi

# ── 1) Build (context needs only: Dockerfile.agent + examples/minimal_agent.py) ──
echo "[2/4] docker build -t ${TAG} (apt=${APT_MIRROR}, pip/tuna, node/npm/npmmirror)"
docker build -f "${HERE}/Dockerfile.agent" -t "${TAG}" \
    --build-arg "APT_MIRROR=${APT_MIRROR}" \
    --build-arg "PIP_INDEX_URL=${PIP_INDEX_URL}" \
    --build-arg "NODE_TARBALL_URL=${NODE_TARBALL_URL}" \
    --build-arg "NPM_REGISTRY=${NPM_REGISTRY}" \
    "${HERE}"

# ── 2) Smoke test ───────────────────────────────────────────────────────
echo "[3/4] smoke test (component versions inside the image) ..."
docker run --rm --entrypoint "" "${TAG}" bash -lc '
    node --version; npm --version;
    claude --version 2>&1 | head -1;
    codex --version 2>&1 | head -1;
    python3 -c "import numpy; print(\"numpy\", numpy.__version__)"'

echo "[4/4] done: ${TAG} is ready (per-task containers are created/removed automatically, no other image needed)"
