# Podman instead of Docker

Docker is the upstream default and stays that way: a pair that sets nothing runs `docker`, exactly as before. Set
three keys and the same recipe runs the ranks under **rootful podman**:

```sh
# scripts/local.sh
CONTAINER_RT=podman
CONTAINER_RT_SUDO=1          # rootful: sudo -n podman
CGROUP_PARENT=tensorfold.slice   # --cgroup-parent for the rank containers (your service's slice)
```

`scripts/runtime.sh` is the whole abstraction: `ctr()` (the command, also sent to the workers over ssh), `RT`
(its words, as an array), and the `rt_*` helpers (`rt_present`, `rt_root`, `rt_df`, `rt_free_gb`, `rt_exists`,
`rt_has_gpu`, `rt_save`, `rt_build_net`, `rt_needs_root`, `remote_ctr`). Every production script goes through it;
`scripts/tests/runtime.sh` proves no script names a runtime directly. Values are read in the usual precedence
(exported environment > `scripts/local.sh` > `.env` > defaults).

## Why rootful

- The worker's read-only **NFS volume** is mounted from the rank container; a rootless container cannot mount NFS.
- The stack runs in a **systemd slice** (`tensorfold.slice`, `MemorySwapMax=0`); joining it is root's.
- `CONTAINER_RT_SUDO=1` needs `sudo -n` (passwordless); `check_platform` refuses a pair that sets it without it.
- Rootless podman (`CONTAINER_RT=podman` without `CONTAINER_RT_SUDO=1`) is not offered: the NFS path fails at mount.

## Where podman is not a drop-in (each is handled in the scripts)

1. **Build network** — `podman build --network host` (`rt_build_net`). The build container cannot reach
   systemd-resolved's `127.0.0.53` stub, so the Dockerfile's first download would not resolve.
2. **Image archive** — `podman save --format docker-archive` (`rt_save`): the worker may still run Docker, and
   podman's default format is not Docker's. The identity check (diffIDs + config) is the same on both stores.
3. **`--shm-size` with `--ipc=host`** — podman refuses the pair, Docker accepts it. The flag is added only when
   `CONTAINER_RT != podman`; host IPC already exposes the host's `/dev/shm`.
4. **NFS volume spelling** — Docker's local volume driver takes `device=:/path` + `o=addr=<server>,…`; podman hands
   `device` to mount.nfs, so it must be `device=<server>:/path` and the server is not in `o` (`nfs_opts_words`).
   A volume left by the other runtime is refused with a message naming the `volume rm` that clears it, never reused.
5. **The image store** — `docker info -f '{{.DockerRootDir}}'` has no podman equivalent (`rt_root` reads
   `{{.Store.GraphRoot}}`), and the store is `0700 root`, invisible to the login user. Every read of it (the disk
   checks, the same-filesystem probe) goes through `sudo -n` when `CONTAINER_RT_SUDO=1` — locally and on the worker
   (`rt_df`, `rt_free_gb`, `rt_exists`, sent with the same `remote_ctr` preamble as `ctr`).
6. **Bind-mount sources must already exist** — docker creates a missing `-v` source directory, podman refuses with
   `statfs <path>: no such file or directory`. The launch already `mkdir`s the per-rank state on both Sparks before
   the run, so nothing is lost; keep it that way in a port of any new mount.
7. **Worker-side runtime** — the ssh wrappers (`wssh`, `wsh`, `wfn`, `wssh_n`, `wsh_n`, `wfn_n`) prepend
   `remote_ctr` (the exported `CONTAINER_RT`/`CONTAINER_RT_SUDO` plus the function definitions), so a remote `ctr …`
   means the same runtime there. A worker that re-execs itself (`setsid nohup "$0" run`) keeps the settings because
   they are *exported*, not a `VAR=x` prefix.
8. **Short-name image references** — the Dockerfile's `FROM nvidia/cuda:…` depends on the host resolving short
   names; podman refuses them without a `containers-registries.conf` that lists docker.io
   (`short-name … did not resolve to an alias and no containers-registries.conf(5) was found`). One-time host prep:
   ```sh
   sudo mkdir -p /etc/containers/registries.conf.d
   printf 'unqualified-search-registries = ["docker.io"]\n' | sudo tee /etc/containers/registries.conf.d/000-docker.conf
   ```
   A malformed drop-in makes `podman info` fail, which shows up as `[E_DOCKER] Cannot talk to sudo -n podman` —
   check the drop-in first if the platform check passes but the build immediately refuses.
9. **Stage shells in the Dockerfile** — with the Ubuntu base every stage's default shell is dash unless it sets
   `SHELL ["/bin/bash", …]`, and SHELL is *not* inherited across `FROM` stages. The recipe's build stage runs
   bashisms (`shopt`, arrays, `[[ ]]`), so any stage that uses them needs its own `SHELL` line; the fork sets it on
   `codecs`, `build` and `video` (docker fails the same way — see the Dockerfile's comment).

## Verifying a port on the pair

```sh
DRY_RUN=1 ./start.sh            # the plan prints the exact words, e.g. `sudo -n podman build --network host …`
./stop.sh                       # the old stack, whichever runtime ran it
scripts/prepare.sh --image      # first real build (and its --version probe) as $(rtc)
./start.sh                      # then the real run: prepare, volumes, both ranks, smoke test
```

Then check the ground truth, never the plan:

```sh
sudo -n podman inspect -f '{{.HostConfig.CgroupParent}}' glm53-spark     # the slice
sudo -n podman ps --filter name=glm53-spark                               # both ranks
curl -s localhost:8020/v1/models                                          # the served name
sudo -n podman logs --tail 50 glm53-spark                                 # rank 0's output
```

The dry run proves the printed command line and nothing else: the store-privilege empty `df`, the wrong NFS
spelling and a missing mount source all sit after it, in `prepare.sh` or the first real launch. When one of them
fails, fix it in the fork with a test asserting the correct form — each is the abstraction failing on a privilege
or lifetime difference between the runtimes.

## Moving an existing image (no rebuild)

The recipe builds locally, so a fresh podman pair simply builds. To reuse an image already in Docker:

```sh
sudo -n docker save <image> | sudo -n podman load                     # head
sudo -n podman save --format docker-archive <image> | ssh <worker> 'sudo -n podman load'
```

Identify by the recipe's own label (`tf.patches`), not the top-level image ID — docker and podman store different
IDs for the same content. Recreate the worker's NFS volumes in podman's store after the first `detect_link`
(`NFS_SERVER` is the link address): the recipe's `check` in `nfs_volume` refuses a volume created by the other
runtime rather than reusing it.

## One unit, either runtime

`spark-tensorfold.service` (or whatever runs the stack) starts `./start.sh` with the settings above and `ExecStop`
runs `./stop.sh`; both resolve `CONTAINER_RT` from the same `scripts/local.sh`, so a stop→start round trip through
the unit is the proof a reboot will come back up on podman too. Rollback is deleting the three settings: the
Docker image and container names were never touched (separate store, same names).
