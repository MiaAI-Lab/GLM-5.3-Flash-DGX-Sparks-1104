#!/usr/bin/env bash
# The container runtime every recipe command goes through, so one cookbook runs this pair on Docker (the upstream
# default) or on rootful podman.
#
#   CONTAINER_RT=docker|podman      which runtime the recipe speaks to (default docker)
#   CONTAINER_RT_SUDO=1             run podman under `sudo -n` (rootful). Rootful is not a preference: the worker's
#                                   read-only NFS volume cannot be mounted from a rootless container, and a system
#                                   slice (MemorySwapMax=0) is root's. With CONTAINER_RT=docker this must stay 0.
#   CGROUP_PARENT=tensorfold.slice  --cgroup-parent on every rank container, both runtimes, when set (the slice is
#                                   created by the service that runs the stack; it is only naming a systemd scope).
#
# Sourced by config.sh after local.sh/.env, before anything uses a runtime, so every entry point inherits it.
# Everything here is self-contained (calls no other helper): the worker gets these functions sent over ssh
# (remote_ctr) and must resolve the same way there. Any script that names docker or podman directly is a bug —
# scripts/tests/runtime.sh greps for it.
[[ "${_GLM_RUNTIME_LOADED:-0}" == 1 ]] && return 0
_GLM_RUNTIME_LOADED=1

CONTAINER_RT="${CONTAINER_RT:-docker}"
CONTAINER_RT_SUDO="${CONTAINER_RT_SUDO:-0}"
CGROUP_PARENT="${CGROUP_PARENT:-}"

# RT_BIN: the runtime binary (docker|podman) - safe inside word lists where `$(rtc)` would expand to two words
# (sudo -n podman). RT: the words that run a runtime command, as an array (also what a dry run prints). ctr(): the
# same as a function, so it survives `declare -f` to the worker and is what the ssh one-liners and the memory guard
# can call.
rt_reload() {
  if [[ "$CONTAINER_RT" == podman ]]; then
    RT=(); [[ "$CONTAINER_RT_SUDO" != 1 ]] || RT=(sudo -n)
    RT+=(podman)
    RT_BIN=podman
  else
    RT=(docker)
    RT_BIN=docker
  fi
}
rt_reload

ctr() {
  case "$CONTAINER_RT" in
    podman) if [[ "$CONTAINER_RT_SUDO" == 1 ]]; then sudo -n podman "$@"; else podman "$@"; fi ;;
    *) docker "$@" ;;
  esac
}

# runtime_env: export the runtime settings — as `export`, not a `VAR=x` prefix: a remote process that re-execs itself
# (setsid nohup "$0" run, the guard) drops a prefix but keeps an export.
runtime_env() { printf 'export CONTAINER_RT=%q CONTAINER_RT_SUDO=%q\n' "$CONTAINER_RT" "$CONTAINER_RT_SUDO"; }
# remote_ctr: the shell text that makes ctr and the helpers it needs mean the same thing on the worker (the ssh
# wrappers prepend it, so a remote `ctr …` is the runtime-appropriate command).
remote_ctr() { runtime_env; declare -f ctr rt_root rt_df rt_free_gb rt_needs_root rt_has_gpu; }
# remote_load_cmd: the text that loads an image archive from stdin on a worker — the remote_ctr preamble plus
# `ctr load`. A bare `ctr load` there would hit containerd's CLI, whose ctr has no `load` subcommand
# ('No help topic for load'); the wrapper exists so no call site can forget the preamble.
remote_load_cmd() { printf '%s\n' "$(remote_ctr)" 'ctr load'; }

# rt_present: the runtime answers. rt_require: the same, as a boolean for an if.
rt_present() {
  case "$CONTAINER_RT" in
    podman) command -v podman >/dev/null 2>&1 && ctr info >/dev/null 2>&1 ;;
    *) command -v docker >/dev/null 2>&1 && docker info >/dev/null 2>&1 ;;
  esac
}
rt_require() { rt_present; }

# rt_needs_root: a store even the login user cannot read (rootful podman: /var/lib/containers, 0700 root) — every
# command that reads it must go through sudo -n.
rt_needs_root() { [[ "$CONTAINER_RT" == podman && "$CONTAINER_RT_SUDO" == 1 ]]; }

# rt_df: df, through sudo -n when the store is root's.
rt_df() {
  if rt_needs_root; then sudo -n df "$@"; else df "$@"; fi
}
# rt_exists: test -e, through sudo -n when the store is root's (0700 root makes the path invisible to the login user).
rt_exists() {
  if rt_needs_root; then sudo -n test -e "$1"; else test -e "$1"; fi
}
# rt_free_gb <path>: free GiB under a path, read as the runtime reads it. Prints one line.
rt_free_gb() {
  local path=$1
  rt_df -Pk -- "$path" 2>/dev/null | awk 'END {printf "%d\n", $4 / 1048576}'
}
# rt_root: the runtime's image store root (DockerRootDir has no podman equivalent; Store.GraphRoot does).
rt_root() {
  case "$CONTAINER_RT" in
    podman) ctr info --format '{{.Store.GraphRoot}}' 2>/dev/null ;;
    *) docker info --format '{{.DockerRootDir}}' 2>/dev/null ;;
  esac
}

# rt_has_gpu: the runtime can give a container the GPU. Docker: an nvidia runtime registered with the daemon, or the
# NVIDIA Container Toolkit's prestart hook (what DGX OS ships, where `docker info` lists no nvidia runtime at all).
# Podman: the toolkit hook/CDI is what `--gpus` uses; there is no runtime table to inspect.
rt_has_gpu() {
  [[ -x /usr/bin/nvidia-container-runtime-hook || -x /usr/bin/nvidia-ctk ]] && return 0
  [[ "$CONTAINER_RT" == podman ]] && return 1
  ctr info --format '{{json .Runtimes}}' 2>/dev/null | grep -q '"nvidia"'
}

# rt_save: an image to the other Spark as an archive. Podman's default format is not Docker's, so the worker (which
# may still run Docker) is given docker-archive explicitly.
rt_save() {
  local image=$1
  if [[ "$CONTAINER_RT" == podman ]]; then
    "${RT[@]}" save --format docker-archive "$image"
  else
    docker save "$image"
  fi
}
# rt_build_net: the build context's network flag — podman's build container cannot reach systemd-resolved's
# 127.0.0.53 stub, so it needs host networking for the Dockerfile's first download.
rt_build_net() { [[ "$CONTAINER_RT" == podman ]] && printf '%s' '--network host'; }

# rtc: the runtime word(s) `ctr` stands for, for messages and the README.
rtc() {
  case "$CONTAINER_RT" in
    podman) if [[ "$CONTAINER_RT_SUDO" == 1 ]]; then printf 'sudo -n podman'; else printf 'podman'; fi ;;
    *) printf 'docker' ;;
  esac
}
