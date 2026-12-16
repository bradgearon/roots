#!/usr/bin/env bash
# Dedicated fresh owner, >=65 MiB budget, no mixed_data publication.
set -euo pipefail
image="$1"
sock="$2"
uidgid="$(id -u):$(id -g)"
docker_cli=(docker)
if [[ "${ROOTS_DOCKER_SUDO:-0}" == 1 ]]; then docker_cli=(sudo docker); fi
tmp=$(mktemp -d "$sock/mixed.XXXXXX")
trap 'rm -rf "$tmp"' EXIT
inside="/fabric/$(basename "$tmp")"
submit(){
  "${docker_cli[@]}" run --rm --user "$uidgid" --network none --read-only \
    --cap-drop ALL --security-opt no-new-privileges \
    --mount "type=bind,src=$sock,dst=/fabric,readonly" \
    --entrypoint /usr/local/bin/fabric-submit "$image" /fabric/owner.sock "$1"
}
success(){
  local out
  out=$(submit "$1") || return 1
  printf '%s\n' "$out" >&2
  grep -q '^OK .*allocated_bytes=0 validated=yes' <<<"$out" || return 1
  printf '%s\n' "$out"
}
generation(){ sed -nE 's/^OK .* generation=([0-9a-f]{32})$/\1/p' <<<"$1"; }
smoke=$(success /programs/mixed-smoke.rfa)
cuda=0
if grep -q '^OK .*backend=cuda0 ' <<<"$smoke"; then cuda=1; fi
if ((cuda)); then
  [[ $(grep -c '^batch=.*dispatch=mixed_table' <<<"$smoke") == 3 ]]
  grep -q 'commands=4 descriptors=256 kernel_launches=1 result_slots=0 scalar_readback_bytes=0' <<<"$smoke"
  grep -q 'commands=5 descriptors=320 kernel_launches=1 result_slots=2 scalar_readback_bytes=16' <<<"$smoke"
  grep -q 'commands=4 descriptors=256 kernel_launches=1 result_slots=4 scalar_readback_bytes=32' <<<"$smoke"
  grep -q 'object=x .*result=50331648 validated=yes' <<<"$smoke"
  grep -q 'object=y .*result=88080384 validated=yes' <<<"$smoke"
fi
printf 'alloc.segmented x 64 64\nbatch.begin\nfill x 0xffffffff\nsum x 72057594021150720\ncheck x 0xffffffff\nbatch.submit\nfree x\n' >"$tmp/limit.rfa"
limit=$(success "$inside/limit.rfa")
if ((cuda)); then
  [[ $(grep -c '^batch=.*descriptors=1024 kernel_launches=1' <<<"$limit") == 3 ]]
fi
printf 'alloc.segmented x 64 256\nbatch.begin\nfill x 7\ncheck x 7\nbatch.submit\npublish x mixed_data\n' >"$tmp/publish.rfa"
published=$(success "$inside/publish.rfa")
old=$(generation "$published")
[[ "$old" =~ ^[0-9a-f]{32}$ ]]
printf 'acquire.write.range x mixed_data %s 4 8\nbatch.begin\nexec.range x 4 8 add:5\ncheck.range x 4 8 0\nbatch.submit\ncommit x\n' "$old" >"$tmp/rollback.rfa"
if failed=$(submit "$inside/rollback.rfa"); then echo "unexpected commit" >&2; exit 1; fi
printf '%s\n' "$failed" >&2
grep -q '^ERR .*word mismatch.*allocated_bytes=0 retained_bytes=67108864' <<<"$failed"
if ((cuda)); then grep -q 'word mismatch count=2' <<<"$failed"; fi
printf 'acquire x mixed_data %s\nbatch.begin\nsum x 117440512\ncheck x 7\nbatch.submit\nrelease x\n' "$old" >"$tmp/old.rfa"
success "$inside/old.rfa" >/dev/null
printf 'acquire.write.range x mixed_data %s 4 8\nbatch.begin\nexec.range x 4 8 add:5\nsum.range x 4 8 24\ncheck.range x 4 8 12\nbatch.submit\ncommit x\n' "$old" >"$tmp/commit.rfa"
committed=$(success "$inside/commit.rfa")
new=$(generation "$committed")
[[ "$new" =~ ^[0-9a-f]{32}$ && "$new" != "$old" ]]
grep -q 'copy_bytes=262144 provider_copy=yes staged_bytes=0' <<<"$committed"
printf 'acquire x mixed_data %s\nbatch.begin\nsum x 117440522\ncheck.range x 0 4 7\ncheck.range x 4 8 12\ncheck.range x 12 67108852 7\nbatch.submit\nrelease x\n' "$new" >"$tmp/verify.rfa"
success "$inside/verify.rfa" >/dev/null
printf 'destroy mixed_data %s\n' "$new" >"$tmp/destroy.rfa"
destroyed=$(success "$inside/destroy.rfa")
grep -q '^OK .*retained_bytes=0' <<<"$destroyed"
echo "mixed_table_validated=yes cuda_metrics=$cuda max_descriptors=1024 rollback=yes retained_bytes=0"
