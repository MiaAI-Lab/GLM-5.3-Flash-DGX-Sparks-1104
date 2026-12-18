#!/usr/bin/env bash
# The default image has no libtfvideo.so (WITH_VIDEO=0), so a video_url part gets HTTP 500, yet the engine plans
# (image + video tokens) x 8 KiB of rows a stream whenever the checkpoint has video token ids (issue #34). start.sh
# passes --vision-video-tokens 64, the CLI floor, unless WITH_VIDEO=1 or VISION=0. Each case runs `DRY_RUN=1 ./start.sh`
# from the defaults, given here so that scripts/local.sh and .env cannot change them, and reads the serve arguments of
# the planned rank 0 and rank 1 commands. start-tp4-switchless.sh's dry run needs a Spark's ip(8), so its
# build_serve_args is checked on its own, as l2pf-env.sh does.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
fails=0
check() { # check <name> <want: 64|absent> [VAR=value]...
  local name=$1 want=$2 out lines got
  shift 2
  out=$(env -i PATH="$PATH" HOME="$HOME" WORKER=user@worker.invalid DRY_RUN=1 VISION=1 WITH_VIDEO=0 SERVE_EXTRA_ARGS= "$@" \
    bash ./start.sh 2>&1) || true
  lines=$(grep -E '^ +env TF_GLM_RANK=[01] .* serve /model ' <<< "$out" || true)
  if [[ $(grep -c . <<< "$lines") != 2 ]]; then got='no rank 0 and rank 1 plan'
  elif grep -q -- '--vision-video-tokens 64 ' <<< "$lines"; then
    [[ $(grep -c -- '--vision-video-tokens 64 ' <<< "$lines") == 2 ]] && got=64 || got='on one rank only'
  elif grep -q -- '--vision-video-tokens' <<< "$lines"; then got='another value'
  else got=absent; fi
  if [[ "$got" == "$want" ]]; then echo "vision-video-tokens: $name: pass"
  else echo "vision-video-tokens: $name: FAIL (got $got, want $want)" >&2; fails=1; fi
}
check 'the defaults (WITH_VIDEO=0) pass 64' 64
check 'WITH_VIDEO=1 keeps the engine default' absent WITH_VIDEO=1
check 'VISION=0 passes nothing' absent VISION=0
check_tp4() { # check_tp4 <name> <want: 64|absent> <VISION> <WITH_VIDEO>
  local name=$1 want=$2 got
  # shellcheck disable=SC2016  # the inner script expands its own variables
  got=$(env -i PATH="$PATH" VISION="$3" WITH_VIDEO="$4" bash -c '
    eval "$(awk "/^build_serve_args\\(\\) \\{/,/^\\}/" start-tp4-switchless.sh)"
    SERVED_NAME=GLM HOST=0.0.0.0 PORT=8020 PARALLEL=4 MAX_TOKENS=1 KV=fp8 THINKING=0 REASONING_EFFORT= VISION_MAX_IMAGES=50
    TEMPLATE_FILE= DRAFTER=none PROMPT_CACHE_GIB= LEARN_GIB=0 SERVE_EXTRA_ARGS=
    build_serve_args 1048576
    printf "%s\\n" "${SERVE_ARGS[@]}" | grep -A1 -x -- --vision-video-tokens | tail -n +2')
  [[ -n "$got" ]] || got=absent
  if [[ "$got" == "$want" ]]; then echo "vision-video-tokens (start-tp4-switchless.sh): $name: pass"
  else echo "vision-video-tokens (start-tp4-switchless.sh): $name: FAIL (got $got, want $want)" >&2; fails=1; fi
}
check_tp4 'WITH_VIDEO=0 passes 64' 64 1 0
check_tp4 'WITH_VIDEO=1 keeps the engine default' absent 1 1
check_tp4 'VISION=0 passes nothing' absent 0 0
exit $fails
