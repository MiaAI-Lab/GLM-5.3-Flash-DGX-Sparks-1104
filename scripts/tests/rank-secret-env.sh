#!/usr/bin/env bash
# On TensorFold 1.3.7 and later a rank on more than one host without a shared key fails the liveness handshake
# (RankAuthKeyRequired), so the launchers must carry TF_RANK_SECRET_FILE to every rank when RANK_SECRET_FILE is set,
# and must not invent one when it is not.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
fails=0
check() { # check <launcher> <RANK_SECRET_FILE or ''> <want: the TF_RANK_SECRET_FILE value or ''>
  local script=$1 secret=$2 want=$3 got
  got=$(env -i PATH="$PATH" RANK_SECRET_FILE="$secret" RANK_SECRET_MOUNT=/state/.rank-secret bash -c '
    eval "$(awk "/^bits\(\) \{/" "$1")"
    eval "$(awk "/^build_env_args\(\) \{/,/^\}/" "$1")"
    MANAGED_ENV=" TF_RANK_SECRET_FILE " EXTRA_EOS=none THINK_OFF_SPLIT=0 DENSE=q8 HEAD=bf16
    build_env_args
    for a in "${ENV_ARGS[@]}"; do [[ "$a" != TF_RANK_SECRET_FILE=* ]] || echo "${a#TF_RANK_SECRET_FILE=}"; done' _ "$script" 2>/dev/null || true)
  if [[ "$got" == "$want" ]]; then echo "rank-secret-env ($script): RANK_SECRET_FILE=${secret:+set}: pass"
  else echo "rank-secret-env ($script): RANK_SECRET_FILE=${secret:+set}: FAIL (got '${got}', want '${want}')" >&2; fails=1; fi
}
# tp4.sh: both tp4_rank_env branches carry the env when set, neither when unset
check_tp4() { # check_tp4 <set|unset>
  local got
  got=$(env -i PATH="$PATH" RANK_SECRET_FILE="$1" RANK_SECRET_MOUNT=/state/.rank-secret FABRIC_EXPECT=ring RING_NCCL_ALGO=Ring NCCL_CHANNELS=4 NCCL_IB_HCA=x NCCL_IB_GID_INDEX=3 RING_PREFIX=24 ROCE_RING=off bash -c '
    eval "$(awk "/^tp4_rank_env\(\) \{/,/^\}/" scripts/tp4.sh)"
    for r in 0 1; do tp4_rank_env "$r"; for a in "${RANK_ENV[@]}"; do [[ "$a" != TF_RANK_SECRET_FILE=* ]] || echo "${a#TF_RANK_SECRET_FILE=}"; done; done' _ 2>/dev/null || true)
  local want=""
  if [[ -n "$1" ]]; then want="/state/.rank-secret
/state/.rank-secret"; fi
  if [[ "$got" == "$want" ]]; then echo "rank-secret-env (scripts/tp4.sh): RANK_SECRET_FILE=${1:+set}: pass"
  else echo "rank-secret-env (scripts/tp4.sh): RANK_SECRET_FILE=${1:+set}: FAIL (got '${got}', want '${want}')" >&2; fails=1; fi
}
tmp=$(mktemp); printf 'not-a-real-key' > "$tmp"
for s in start.sh start-tp4-switchless.sh; do
  check "$s" "$tmp" /state/.rank-secret
  check "$s" "" ""
done
check_tp4 "$tmp"
check_tp4 ""
rm -f "$tmp"
exit $fails
