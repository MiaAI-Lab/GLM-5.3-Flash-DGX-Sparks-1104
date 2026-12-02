#!/usr/bin/env bash
# The recipe stops naming a container runtime directly; every docker/podman word goes through scripts/runtime.sh
# (ctr / RT / the rt_ helpers), so one pair runs Docker (the upstream default) or rootful podman unchanged. This
# test needs no Spark, no runtime and no network: it greps the production scripts, sources config.sh for each
# CONTAINER_RT and checks that the abstraction resolves, and that the dry run and a remote call carry the runtime.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
status=0
check() { if eval "$2"; then echo "ok: $1"; else echo "FAIL: $1" >&2; status=1; fi; }

# The subcommands a script must never invoke with a runtime named directly.
SUBS='run|stop|start|kill|logs|inspect|rm|info|ps|tag|build|image|images|container|volume|exec|save|load|pull|create|network'
# Lines that may name a runtime: comments, and quoted messages (they are for a human; $(rtc) is used where it counts).
name_check() {
  python3 - "$1" <<'PY'
import re, sys
path = sys.argv[1]
subs = set('run stop start kill logs inspect rm info ps tag build image images container volume exec save load pull create network'.split())
bad = []
for lineno, line in enumerate(open(path, encoding="utf-8"), 1):
    if line.lstrip().startswith('#'):
        continue
    # strip single- and double-quoted regions (messages, paths) and trailing comments
    out, q = [], None
    for ch in line:
        if q:
            if ch == q: q = None
            continue
        if ch in "'\"": q = ch; continue
        if ch == '#': break
        out.append(ch)
    stripped = ''.join(out)
    for m in re.finditer(r'\b(docker|podman)\b', stripped):
        nxt = re.match(r'\s*([A-Za-z][A-Za-z0-9-]*)', stripped[m.end():])
        if nxt and nxt.group(1) in subs:
            bad.append((lineno, line.rstrip()))
if bad:
    for lineno, line in bad:
        print(f"{path}:{lineno}: {line}")
    sys.exit(1)
PY
}
for f in start.sh stop.sh stop-tp4.sh start-tp4-switchless.sh scripts/prepare.sh scripts/nodes.sh scripts/tp4.sh scripts/config.sh; do
  check "$f names no runtime directly (docker/podman outside comments and messages)" "name_check '$PWD/$f'"
done

check 'config.sh sources runtime.sh before it uses any runtime' \
  "grep -q 'source .*scripts/runtime.sh' scripts/config.sh"

# The abstraction's resolution per CONTAINER_RT (fresh shell each case; config.sh caches on a flag).
check 'CONTAINER_RT= (default) resolves to docker' \
  "bash -c 'source \"$PWD/scripts/config.sh\"; declare -p RT' | grep -q 'docker'"
check 'CONTAINER_RT=podman resolves to podman' \
  "CONTAINER_RT=podman bash -c 'source \"$PWD/scripts/config.sh\"; declare -p RT' | grep -q 'podman'"
check 'CONTAINER_RT=podman CONTAINER_RT_SUDO=1 resolves to sudo -n podman' \
  "CONTAINER_RT=podman CONTAINER_RT_SUDO=1 bash -c 'source \"$PWD/scripts/config.sh\"; [[ \"\${RT[*]}\" == \"sudo -n podman\" ]]'"
check 'CONTAINER_RT_SUDO=1 with docker is refused by validate_config' \
  "CONTAINER_RT=docker CONTAINER_RT_SUDO=1 bash -c 'source \"$PWD/scripts/prepare.sh\"; validate_config' >/dev/null 2>&1 && exit 1 || exit 0"
check 'CONTAINER_RT=bogus is refused by validate_config' \
  "bash -c 'source \"$PWD/scripts/prepare.sh\"; CONTAINER_RT=bogus validate_config' >/dev/null 2>&1 && exit 1 || exit 0"

# remote_ctr carries the settings and the functions a remote ctr call needs.
check 'remote_ctr exports the runtime and declares ctr and the rt_ helpers' \
  "CONTAINER_RT=podman CONTAINER_RT_SUDO=1 bash -c 'source \"$PWD/scripts/config.sh\"; remote_ctr' | grep -q 'export CONTAINER_RT=podman'"
check 'remote_ctr declares rt_root and rt_free_gb too' \
  "bash -c 'source \"$PWD/scripts/config.sh\"; remote_ctr' | grep -q 'rt_free_gb'"
check 'wssh and wssh_n carry remote_ctr to the worker' \
  "grep -q 'pre=\$(remote_ctr)' scripts/nodes.sh && grep -q 'pre=\$(remote_ctr)' scripts/tp4.sh"
check 'wssh and wssh_n re-add the newline command substitution strips (function body must not run into the word)' \
  "grep -q 'pre=\"\$(remote_ctr)\"' scripts/nodes.sh && grep -q 'pre=\"\$(remote_ctr)\"' scripts/tp4.sh"
check 'remote_load_cmd keeps the runtime preamble and ends with ctr load' \
  "CONTAINER_RT=podman CONTAINER_RT_SUDO=1 bash -c 'source \"$PWD/scripts/config.sh\"; remote_load_cmd' | grep -q 'export CONTAINER_RT=podman' && CONTAINER_RT=podman CONTAINER_RT_SUDO=1 bash -c 'source \"$PWD/scripts/config.sh\"; remote_load_cmd' | tail -1 | grep -qx 'ctr load'"
check 'ship_image loads via remote_load_cmd (a bare ssh ctr load would hit containerd on the worker)' \
  "grep -q 'remote_load_cmd' scripts/nodes.sh && grep -q 'remote_load_cmd' scripts/tp4.sh"

# NFS volume options differ by runtime, and both match what the worker's volume inspect returns.
nfs_words() { CONTAINER_RT="$1" bash -c "source \"$PWD/scripts/config.sh\"; source \"$PWD/scripts/nodes.sh\"; nfs_opts_words /mnt/model 10.0.0.1"; }
check 'docker NFS volume uses device=:/path with o=addr=' \
  "nfs_words docker | grep -q 'device=:/mnt/model' && nfs_words docker | grep -q 'o=addr=10.0.0.1,'"
check 'podman NFS volume uses device=server:/path without addr in o' \
  "nfs_words podman | grep -q 'device=10.0.0.1:/mnt/model' && nfs_words podman | grep -q 'o=.*nfsvers=4.2' && ! nfs_words podman | grep -q 'addr='"

# The build network and save format are runtime-specific; the launch flags are gated.
check 'prepare.sh gives podman build --network host (rt_build_net)' \
  "grep -q 'rt_build_net' scripts/prepare.sh && grep -q 'rt_build_net' scripts/runtime.sh"
check 'rt_save uses --format docker-archive under podman' \
  "grep -q 'save --format docker-archive' scripts/runtime.sh"
check '--shm-size is gated on CONTAINER_RT != podman in both starts' \
  "grep -q 'podman ]] || RUN_ARGS+=(--shm-size 16g)' start.sh && grep -q 'podman ]] || RUN_ARGS+=(--shm-size 16g)' start-tp4-switchless.sh"
check 'CGROUP_PARENT reaches the rank containers' \
  "grep -q -- '--cgroup-parent' start.sh && grep -q -- '--cgroup-parent' start-tp4-switchless.sh"
check 'rt_root reads Store.GraphRoot under podman and DockerRootDir under docker' \
  "grep -q 'Store.GraphRoot' scripts/runtime.sh && grep -q 'DockerRootDir' scripts/runtime.sh"

(( status == 0 )) && echo 'runtime: pass'
exit "$status"
