#!/usr/bin/env bash
# Dedicated owner with >=65 MiB budget and no graph_data publication.
# Pass ROOTS_GRAPH_SERIAL=1 when testing CUDA owner with serial mode enabled.
set -euo pipefail
image="$1"
sock="$2"
uidgid="$(id -u):$(id -g)"
docker_cli=(docker)
if [[ "${ROOTS_DOCKER_SUDO:-0}" == 1 ]]; then docker_cli=(sudo docker); fi
tmp=$(mktemp -d "$sock/graphs.XXXXXX")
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
smoke=$(success /programs/graph-smoke.rfa)
grep -q 'register=r3 result=10485774 result_bytes=8' <<<"$smoke"
grep -q 'register=r5 result=10485794 result_bytes=8' <<<"$smoke"
cuda=0
if grep -q '^OK .*backend=cuda0 ' <<<"$smoke" && [[ "${ROOTS_GRAPH_SERIAL:-0}" != 1 ]]; then cuda=1; fi
if ((cuda)); then
  grep -q 'dispatch=stream_graph commands=9 stages=6 descriptors=25 kernel_launches=6 completion_waits=1 zero_operations=3 descriptor_upload_bytes=800 scalar_readback_bytes=0' <<<"$smoke"
  grep -q 'dispatch=stream_graph commands=2 stages=2 descriptors=2 kernel_launches=2 completion_waits=1 zero_operations=0 descriptor_upload_bytes=64 scalar_readback_bytes=0' <<<"$smoke"
  [[ $(grep -c '^graph=.*dispatch=stream_graph' <<<"$smoke") == 2 ]]
fi
# Maximum stage width with two independent reductions into distinct slots.
printf 'alloc.segmented x 32 64\nalloc.segmented y 32 64\ngraph.begin\nfill x 0xffffffff\nfill y 2\nreduce x r0\nreduce y r1\nreg.add r2 r0 r1\nexec.reg.range y 0 4 add r2\nreduce y r3\ngraph.submit\nreg.check r0 36028797010575360\nreg.check r1 16777216\nreg.check r2 36028797027352576\nreg.check r3 25165824\nfree x\nfree y\n' >"$tmp/width.rfa"
# r2 low word = 8388608. Only one word in y is changed.
wide=$(success "$inside/width.rfa")
if ((cuda)); then
  grep -q 'dispatch=stream_graph commands=7 stages=5 descriptors=2562 kernel_launches=5 completion_waits=1 zero_operations=3' <<<"$wide"
fi
# Exercise full 8192-descriptor graph on hardware. No register bank required.
# The RAM owner's shared-work cap is 512 MiB; the additional check exceeds it.
if ((cuda)); then
  {
    printf 'alloc.segmented x 64 64\ngraph.begin\nfill x 1\n'
    for i in $(seq 1 7); do printf 'exec x add:1\n'; done
    printf 'graph.submit\nbatch.begin\ncheck x 8\nbatch.submit\nfree x\n'
  } >"$tmp/max.rfa"
  full=$(success "$inside/max.rfa")
  grep -q 'dispatch=stream_graph commands=8 stages=8 descriptors=8192 kernel_launches=8 completion_waits=1 zero_operations=0 descriptor_upload_bytes=262144 scalar_readback_bytes=0' <<<"$full"
fi
# Transactional completion precedes assertions, commits and reclamation.
printf 'alloc.segmented x 64 256\ngraph.begin\nfill x 7\ngraph.submit\npublish x graph_data\n' >"$tmp/publish.rfa"
published=$(success "$inside/publish.rfa")
old=$(generation "$published")
[[ "$old" =~ ^[0-9a-f]{32}$ ]]
printf 'acquire.write.range x graph_data %s 4 8\ngraph.begin\nreduce.range x 0 4 r0\nexec.reg.range x 4 8 mul r0\nreduce.range x 4 8 r1\ngraph.submit\nreg.check r1 99\ncommit x\n' "$old" >"$tmp/rollback.rfa"
if failed=$(submit "$inside/rollback.rfa"); then echo "unexpected commit" >&2; exit 1; fi
printf '%s\n' "$failed" >&2
grep -q '^ERR .*register mismatch.*allocated_bytes=0 retained_bytes=67108864' <<<"$failed"
printf 'acquire x graph_data %s\nbatch.begin\ncheck x 7\nbatch.submit\nrelease x\n' "$old" >"$tmp/old.rfa"
success "$inside/old.rfa" >/dev/null
printf 'acquire.write.range x graph_data %s 4 8\ngraph.begin\nreduce.range x 0 4 r0\nexec.reg.range x 4 8 mul r0\nreduce.range x 4 8 r1\ngraph.submit\nreg.check r1 98\ncommit x\n' "$old" >"$tmp/commit.rfa"
committed=$(success "$inside/commit.rfa")
new=$(generation "$committed")
[[ "$new" =~ ^[0-9a-f]{32}$ && "$new" != "$old" ]]
grep -q 'copy_bytes=262144 provider_copy=yes staged_bytes=0' <<<"$committed"
if ((cuda)); then grep -q 'dispatch=stream_graph commands=3 stages=3 descriptors=3 kernel_launches=3 completion_waits=1 zero_operations=2' <<<"$committed"; fi
printf 'acquire x graph_data %s\nbatch.begin\nsum x 117440596\ncheck.range x 0 4 7\ncheck.range x 4 8 49\ncheck.range x 12 67108852 7\nbatch.submit\nrelease x\n' "$new" >"$tmp/verify.rfa"
success "$inside/verify.rfa" >/dev/null
printf 'destroy graph_data %s\n' "$new" >"$tmp/destroy.rfa"
destroyed=$(success "$inside/destroy.rfa")
grep -q '^OK .*retained_bytes=0' <<<"$destroyed"
echo "stream_graph_validated=yes cuda_metrics=$cuda intermediate_scalar_readback_bytes=0 rollback=yes retained_bytes=0"
