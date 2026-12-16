#!/usr/bin/env bash
# Dedicated owner with >=65 MiB payload budget and no register_data publication.
set -euo pipefail
image="$1"
sock="$2"
uidgid="$(id -u):$(id -g)"
docker_cli=(docker)
if [[ "${ROOTS_DOCKER_SUDO:-0}" == 1 ]]; then docker_cli=(sudo docker); fi
tmp=$(mktemp -d "$sock/registers.XXXXXX")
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
smoke=$(success /programs/register-smoke.rfa)
grep -q 'register=r3 result=10485774 result_bytes=8' <<<"$smoke"
cuda=0
if grep -q '^OK .*backend=cuda0 ' <<<"$smoke"; then cuda=1; fi
if ((cuda)); then
  [[ $(grep -c 'dispatch=device_register .*scalar_readback_bytes=0' <<<"$smoke") == 6 ]]
  grep -q 'register=r0 .*register_op=reduce .*segments_dispatched=2 scalar_readback_bytes=0' <<<"$smoke"
  grep -q 'register=r3 result=10485774 result_bytes=8 scalar_readback_bytes=8' <<<"$smoke"
fi
# 64-bit reductions/addition, explicit low-32-bit conversion, all 1024 regions.
printf 'alloc.segmented x 64 64\nbatch.begin\nfill x 0xffffffff\nbatch.submit\nreduce.range x 0 8 r0\nreg.add r1 r0 r0\nexec.reg.range x 4 4 add r1\nreg.check r1 17179869180\nreduce x r2\nbatch.begin\ncheck.range x 4 4 0xfffffffb\nbatch.submit\nfree x\nreturn r2\n' >"$tmp/wide.rfa"
wide=$(success "$inside/wide.rfa")
grep -q 'register=r2 result=72057594021150716 result_bytes=8' <<<"$wide"
if ((cuda)); then grep -q 'register=r2 .*register_op=reduce .*segments_dispatched=1024 scalar_readback_bytes=0' <<<"$wide"; fi
# Registers are job-private; a prior job's names cannot be used.
printf 'return r2\n' >"$tmp/stale.rfa"
if failed=$(submit "$inside/stale.rfa"); then echo "unexpected register reuse" >&2; exit 1; fi
grep -q '^ERR .*undefined register.*allocated_bytes=0 retained_bytes=0' <<<"$failed"
printf 'alloc.segmented x 64 256\nbatch.begin\nfill x 7\nbatch.submit\npublish x register_data\n' >"$tmp/publish.rfa"
published=$(success "$inside/publish.rfa")
old=$(generation "$published")
[[ "$old" =~ ^[0-9a-f]{32}$ ]]
printf 'acquire.write.range x register_data %s 4 8\nreduce.range x 0 4 r0\nexec.reg.range x 4 8 mul r0\nreduce.range x 4 8 r1\nreg.check r1 99\ncommit x\n' "$old" >"$tmp/rollback.rfa"
if failed=$(submit "$inside/rollback.rfa"); then echo "unexpected commit" >&2; exit 1; fi
printf '%s\n' "$failed" >&2
grep -q '^ERR .*register mismatch.*allocated_bytes=0 retained_bytes=67108864' <<<"$failed"
printf 'acquire x register_data %s\nbatch.begin\ncheck x 7\nbatch.submit\nrelease x\n' "$old" >"$tmp/old.rfa"
success "$inside/old.rfa" >/dev/null
printf 'acquire.write.range x register_data %s 4 8\nreduce.range x 0 4 r0\nexec.reg.range x 4 8 mul r0\nreduce.range x 4 8 r1\nreg.check r1 98\ncommit x\n' "$old" >"$tmp/commit.rfa"
committed=$(success "$inside/commit.rfa")
new=$(generation "$committed")
[[ "$new" =~ ^[0-9a-f]{32}$ && "$new" != "$old" ]]
grep -q 'copy_bytes=262144 provider_copy=yes staged_bytes=0' <<<"$committed"
printf 'acquire x register_data %s\nbatch.begin\nsum x 117440596\ncheck.range x 0 4 7\ncheck.range x 4 8 49\ncheck.range x 12 67108852 7\nbatch.submit\nrelease x\n' "$new" >"$tmp/verify.rfa"
success "$inside/verify.rfa" >/dev/null
printf 'destroy register_data %s\n' "$new" >"$tmp/destroy.rfa"
destroyed=$(success "$inside/destroy.rfa")
grep -q '^OK .*retained_bytes=0' <<<"$destroyed"
echo "resident_registers_validated=yes cuda_metrics=$cuda intermediate_scalar_readback_bytes=0 rollback=yes retained_bytes=0"
