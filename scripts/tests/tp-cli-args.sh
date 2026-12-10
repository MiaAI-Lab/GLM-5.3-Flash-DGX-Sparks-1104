#!/usr/bin/env bash
# TensorFold 1.4.0+ replaced TF_GLM_WORLD/TF_GLM_RANK with --tp/--rank/--master/--master-port.
# Ensure neither launcher emits the removed env vars and both pass the CLI flags.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
fails=0

for script in start.sh start-tp4-switchless.sh; do
  got=$(env -i PATH="$PATH" bash -c '
    eval "$(awk "/^bits\(\) \{/" "$1")"
    eval "$(awk "/^build_env_args\(\) \{/,/^\}/" "$1")"
    MANAGED_ENV=" " EXTRA_EOS=none THINK_OFF_SPLIT=0 DENSE=q8 HEAD=bf16 TP=2 LINK_SELF=10.10.10.1 MASTER_ADDR=10.10.10.1 NCCL_PORT=29583
    build_env_args
    printf "%s\n" "${ENV_ARGS[@]}"' _ "$script" 2>/dev/null || true)
  if grep -qE "^TF_GLM_(WORLD|RANK)=" <<<"$got"; then
    echo "tp-cli-args ($script): FAIL (still emits TF_GLM_WORLD/TF_GLM_RANK)" >&2
    fails=1
  else
    echo "tp-cli-args ($script): no TF_GLM_WORLD/RANK in ENV_ARGS: pass"
  fi
  if grep -q -- "--tp \"\$TP\" --rank " "$script" && grep -q -- "--master-port \"\$NCCL_PORT\"" "$script"; then
    echo "tp-cli-args ($script): passes --tp/--rank/--master/--master-port: pass"
  else
    echo "tp-cli-args ($script): FAIL (missing --tp/--rank/--master/--master-port)" >&2
    fails=1
  fi
done

if grep -q -- "TF_GLM_RANK=" start.sh start-tp4-switchless.sh scripts/tp4.sh; then
  echo "tp-cli-args: FAIL (TF_GLM_RANK still assigned)" >&2
  fails=1
else
  echo "tp-cli-args: no TF_GLM_RANK assignments: pass"
fi

exit $fails
