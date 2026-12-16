#!/usr/bin/env bash
# Dedicated owner with >=65 MiB budget and no segmented_data publication.
set -euo pipefail
image="$1"
sock="$2"
uidgid="$(id -u):$(id -g)"
docker_cli=(docker)
if [[ "${ROOTS_DOCKER_SUDO:-0}" == 1 ]]; then docker_cli=(sudo docker); fi
tmp=$(mktemp -d "$sock/segments.XXXXXX")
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
reject(){
  local out
  if out=$(submit "$1"); then echo "unexpected success: $1" >&2; exit 1; fi
  printf '%s\n' "$out" >&2
  grep -q '^ERR .*allocated_bytes=0 retained_bytes=67108864' <<<"$out"
  grep -Fq "$2" <<<"$out"
}
generation(){ sed -nE 's/^OK .* generation=([0-9a-f]{32})$/\1/p' <<<"$1"; }
printf 'alloc.segmented x 64 256\nfill x 7\npublish x segmented_data\n' >"$tmp/publish.rfa"
published=$(success publish.rfa)
old=$(generation "$published")
[[ "$old" =~ ^[0-9a-f]{32}$ ]]
grep -q 'segments=256 ' <<<"$published"
printf 'acquire.write.range x segmented_data %s 4 8\nexec.range x 4 8 add:100\ncheck.range x 4 8 0\ncommit x\n' "$old" >"$tmp/rollback.rfa"
reject rollback.rfa 'word mismatch'
printf 'acquire.write.range x segmented_data %s 4 8\nexec.range x 0 4 add:1\ncommit x\n' "$old" >"$tmp/outside.rfa"
reject outside.rfa 'outside declared writable range'
printf 'acquire x segmented_data %s\nsum x 117440512\nrelease x\n' "$old" >"$tmp/original.rfa"
success original.rfa >/dev/null
printf 'acquire.write.range x segmented_data %s 4 8\nexec.range x 4 8 add:5\nsum.range x 4 8 24\nfree x\n' "$old" >"$tmp/abort.rfa"
aborted=$(success abort.rfa)
grep -q 'copy_bytes=262144 provider_copy=yes staged_bytes=0' <<<"$aborted"
success original.rfa >/dev/null
printf 'acquire.write.range x segmented_data %s 4 8\nexec.range x 4 8 add:5\nsum.range x 4 8 24\ncommit x\n' "$old" >"$tmp/commit.rfa"
committed=$(success commit.rfa)
new=$(generation "$committed")
[[ "$new" =~ ^[0-9a-f]{32}$ && "$new" != "$old" ]]
grep -q 'copy_bytes=262144 provider_copy=yes staged_bytes=0' <<<"$committed"
grep -q 'copied_segments=1 reused_segments=255' <<<"$committed"
grep -q 'allocated_bytes=67371008' <<<"$committed"
grep -q 'replaced_bytes=262144' <<<"$committed"
reject original.rfa 'stale publication generation'
printf 'acquire.write.range x segmented_data %s 262140 8\nexec.range x 262140 8 add:3\nsum.range x 262140 8 20\ncommit x\n' "$new" >"$tmp/cross.rfa"
cross=$(success cross.rfa)
fresh=$(generation "$cross")
[[ "$fresh" =~ ^[0-9a-f]{32}$ && "$fresh" != "$new" ]]
grep -q 'copy_bytes=524288 provider_copy=yes staged_bytes=0' <<<"$cross"
grep -q 'copied_segments=2 reused_segments=254' <<<"$cross"
grep -q 'allocated_bytes=67633152' <<<"$cross"
printf 'acquire x segmented_data %s\nsum x 117440528\ncheck.range x 0 4 7\ncheck.range x 4 8 12\ncheck.range x 12 262128 7\ncheck.range x 262140 8 10\ncheck.range x 262148 66846716 7\nrelease x\n' "$fresh" >"$tmp/verify.rfa"
success verify.rfa >/dev/null
printf 'destroy segmented_data %s\n' "$fresh" >"$tmp/destroy.rfa"
destroyed=$(success destroy.rfa)
grep -q '^OK .*retained_bytes=0' <<<"$destroyed"
echo "segmented_write_validated=yes single_copy_bytes=262144 cross_copy_bytes=524288 rollback=yes retained_bytes=0"
