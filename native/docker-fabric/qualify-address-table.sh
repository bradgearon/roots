#!/usr/bin/env bash
# Dedicated owner, >=65 MiB payload budget, no table_data publication.
# RAM verifies numerical/lifetime parity; CUDA also verifies launch/cache metrics.
set -euo pipefail
image="$1"
sock="$2"
uidgid="$(id -u):$(id -g)"
docker_cli=(docker)
if [[ "${ROOTS_DOCKER_SUDO:-0}" == 1 ]]; then docker_cli=(sudo docker); fi
tmp=$(mktemp -d "$sock/address-table.XXXXXX")
trap 'rm -rf "$tmp"' EXIT
inside="/fabric/$(basename "$tmp")"
submit(){
  "${docker_cli[@]}" run --rm --user "$uidgid" --network none --read-only \
    --cap-drop ALL --security-opt no-new-privileges \
    --mount "type=bind,src=$sock,dst=/fabric,readonly" \
    --entrypoint /usr/local/bin/fabric-submit "$image" /fabric/owner.sock "$inside/$1"
}
success(){
  local out
  out=$(submit "$1")
  printf '%s\n' "$out" >&2
  grep -q '^OK .*allocated_bytes=0 validated=yes' <<<"$out"
  printf '%s\n' "$out"
}
generation(){ sed -nE 's/^OK .* generation=([0-9a-f]{32})$/\1/p' <<<"$1"; }
printf 'alloc.segmented x 64 256\nfill x 7\nexec x add:5\nsum x 201326592\nsum x 201326592\npublish x table_data\n' >"$tmp/publish.rfa"
published=$(success publish.rfa)
old=$(generation "$published")
[[ "$old" =~ ^[0-9a-f]{32}$ ]]
cuda=0
if grep -q '^OK .*backend=cuda0 ' <<<"$published"; then cuda=1; fi
if ((cuda)); then
  grep -q 'instructions=1 kernel_launches=1 segments_dispatched=256 .*dispatch=address_table descriptor_cache_hit=no descriptor_upload_bytes=4096' <<<"$published"
  [[ $(grep -c 'instructions=0 kernel_launches=1 segments_dispatched=256 .*dispatch=address_table descriptor_cache_hit=yes descriptor_upload_bytes=0 .*scalar_readback_bytes=8' <<<"$published") == 2 ]]
fi
printf 'acquire x table_data %s\nsum x 201326592\nrelease x\n' "$old" >"$tmp/read.rfa"
reader=$(success read.rfa)
if ((cuda)); then grep -q 'dispatch=address_table descriptor_cache_hit=yes descriptor_upload_bytes=0' <<<"$reader"; fi
printf 'acquire.write.range x table_data %s 4 8\nexec.range x 4 8 add:5\nsum.range x 4 8 34\ncommit x\n' "$old" >"$tmp/commit.rfa"
committed=$(success commit.rfa)
new=$(generation "$committed")
[[ "$new" =~ ^[0-9a-f]{32}$ && "$new" != "$old" ]]
grep -q 'copy_bytes=262144 provider_copy=yes staged_bytes=0' <<<"$committed"
printf 'acquire x table_data %s\nsum x 201326602\nsum x 201326602\ncheck.range x 0 4 12\ncheck.range x 4 8 17\ncheck.range x 12 67108852 12\nrelease x\n' "$new" >"$tmp/updated.rfa"
updated=$(success updated.rfa)
if ((cuda)); then
  # Single-segment update leaves the cached whole-object table in place.
  # New segment registration must invalidate that table before reuse.
  grep -q 'kernel_launches=1 segments_dispatched=256 .*dispatch=address_table descriptor_cache_hit=no descriptor_upload_bytes=4096 .*scalar_readback_bytes=8' <<<"$updated"
  grep -q 'kernel_launches=1 segments_dispatched=256 .*dispatch=address_table descriptor_cache_hit=yes descriptor_upload_bytes=0 .*scalar_readback_bytes=8' <<<"$updated"
fi
printf 'destroy table_data %s\n' "$new" >"$tmp/destroy.rfa"
destroyed=$(success destroy.rfa)
grep -q '^OK .*retained_bytes=0' <<<"$destroyed"
# Maximum region count, unsigned wraparound, and a two-region range.
printf 'alloc.segmented x 64 64\nfill x 0xffffffff\nsum x 72057594021150720\nexec.range x 65532 8 add:1\nsum.range x 65532 8 0\nsum x 72057585431216130\nfree x\n' >"$tmp/limit.rfa"
limit=$(success limit.rfa)
if ((cuda)); then
  grep -q 'kernel_launches=1 segments_dispatched=1024 .*dispatch=address_table .*scalar_readback_bytes=8' <<<"$limit"
  grep -q 'instructions=1 kernel_launches=1 segments_dispatched=2 .*dispatch=address_table' <<<"$limit"
fi
echo "address_table_validated=yes cuda_metrics=$cuda max_regions=1024 retained_bytes=0"
