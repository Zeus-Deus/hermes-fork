#!/usr/bin/env bash
# Create the test lab on THIS machine: N isolated containers, each with its own checkout,
# HOME and toolchain, so test runs can never touch the real ~/.hermes or a running Hermes.
#
#   setup-lab.sh [--slots N] [--base TAG] [--reference /path/to/a/full/clone]
#
# Rootless podman, no --privileged, user namespace keep-id (files stay owned by you).
# Everything lives under $HERMES_FORK_LAB (default ~/.cache/hermes-fork-lab); delete that
# directory and the hfl-slot* containers to remove the lab.
set -euo pipefail

LAB="${HERMES_FORK_LAB:-$HOME/.cache/hermes-fork-lab}"
UPSTREAM_URL="https://github.com/NousResearch/hermes-agent.git"
IMAGE="localhost/hermes-fork-lab:1"
SLOTS=3
BASE=""
REFERENCE=""
CPUS="${HERMES_FORK_LAB_CPUS:-4}"
MEMORY="${HERMES_FORK_LAB_MEMORY:-14g}"

while [ $# -gt 0 ]; do
  case "$1" in
    --slots) SLOTS="$2"; shift 2 ;;
    --base) BASE="$2"; shift 2 ;;
    --reference) REFERENCE="$2"; shift 2 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
done

command -v podman >/dev/null || { echo "podman is required" >&2; exit 1; }
mkdir -p "$LAB"

# 1. One bare mirror of upstream; the slots borrow its objects.
if [ ! -d "$LAB/mirror.git" ]; then
  echo "== cloning upstream mirror"
  if [ -n "$REFERENCE" ]; then
    git clone --quiet --bare --reference "$REFERENCE" --dissociate "$UPSTREAM_URL" "$LAB/mirror.git"
  else
    git clone --quiet --bare "$UPSTREAM_URL" "$LAB/mirror.git"
  fi
fi
git -C "$LAB/mirror.git" fetch --quiet --tags origin '+refs/heads/main:refs/heads/main'
[ -n "$BASE" ] || BASE="$(git -C "$LAB/mirror.git" tag --list 'v[0-9]*' --sort=-v:refname | grep -E '^v[0-9]{1,3}\.[0-9]+\.[0-9]+$' | head -1)"
echo "== base $BASE"

# 2. The image: a plain Debian with a compiler and git. Hermes provisions its own pinned
#    Python, Node, pnpm and uv into the slot's HOME.
if ! podman image exists "$IMAGE"; then
  echo "== building image"
  podman build --quiet -t "$IMAGE" -f - "$LAB" <<'EOF'
FROM docker.io/library/debian:trixie-slim
RUN apt-get update && apt-get install -y --no-install-recommends \
      bash ca-certificates curl git openssh-client build-essential pkg-config python3 python3-venv \
      xz-utils unzip zip bzip2 jq ripgrep procps rsync sqlite3 less file locales tzdata \
      libssl-dev libffi-dev \
    && rm -rf /var/lib/apt/lists/* \
    && sed -i 's/^# *en_US.UTF-8/en_US.UTF-8/' /etc/locale.gen && locale-gen
ENV LANG=C.UTF-8
EOF
fi

# 3. The slots.
for n in $(seq 1 "$SLOTS"); do
  slot="$LAB/slot$n"
  mkdir -p "$slot/home"
  if [ ! -d "$slot/src/.git" ]; then
    echo "== slot$n: checkout"
    git clone --quiet --shared --no-checkout "$LAB/mirror.git" "$slot/src"
    git -C "$slot/src" checkout --quiet --detach "$BASE"
    git -C "$slot/src" config user.name lab
    git -C "$slot/src" config user.email lab@localhost
  fi
  if ! podman container exists "hfl-slot$n"; then
    echo "== slot$n: container"
    # --init: PID 1 must reap exited children; with `sleep infinity` zombies pile up and keep their
    # kernel session keyrings, until the per-user key quota (200) makes every `podman exec` fail.
    podman run -d --init --name "hfl-slot$n" --userns=keep-id --cpus "$CPUS" --memory "$MEMORY" \
      --pids-limit 8192 \
      -v "$slot/src:/work" -v "$slot/home:/home/lab" -v "$LAB/mirror.git:$LAB/mirror.git:ro" \
      -e HOME=/home/lab -e LAB_SLOT="$n" -w /work "$IMAGE" sleep infinity >/dev/null
  fi
  podman start "hfl-slot$n" >/dev/null
  # Sourced by rt before every command: the checkout's pinned toolchain, a Node heap large
  # enough for the Desktop typecheck (the 2 GB default runs out), and the pinned uv on PATH
  # (plugin tests refuse to run without a real uv).
  printf '%s\n' 'source /work/activate >/dev/null 2>&1 || true' 'export CI=1' \
    'export NODE_OPTIONS=--max-old-space-size=8192' \
    'for d in /home/lab/.hermes/tools/uv-*; do [ -d "$d" ] && PATH="$d:$PATH"; done; export PATH' > "$slot/home/.lab-env"
done
echo "== first use of a slot: rt --slot N -- 'bash setup-hermes.sh --runtime-only --test-environment && pnpm install --frozen-lockfile'"
echo "== lab ready: $SLOTS slot(s) at $LAB on $BASE"
