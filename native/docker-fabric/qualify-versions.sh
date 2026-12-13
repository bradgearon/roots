#!/usr/bin/env bash
# Run against a fresh v0.5 owner with >=128 MiB free budget and no shared_data.
set -euo pipefail
image="$1"
sock="$2"
uidgid="$(id -u):$(id -g)"
docker_cli=(docker)
if [[ "${ROOTS_DOCKER_SUDO:-0}" == 1 ]]; then docker_cli=(sudo docker); fi
tmp=$(mktemp -d "$sock/versions.XXXXXX")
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
  out=$(submit "$1")
  printf '%s\n' "$out" >&2
  grep -q '^OK .*allocated_bytes=0 validated=yes' <<<"$out"
  printf '%s\n' "$out"
}
reject(){
  local out
  if out=$(submit "$1"); then echo "unexpected success: $1" >&2; exit 1; fi
  printf '%s\n' "$out" >&2
  grep -q "^ERR .*allocated_bytes=0 retained_bytes=$2" <<<"$out"
  grep -Fq "$3" <<<"$out"
}
generation(){
  sed -nE 's/^OK .* generation=([0-9a-f]{32})$/\1/p' <<<"$1"
}
published=$(success /programs/persistent-publish.rfa)
old=$(generation "$published")
[[ "$old" =~ ^[0-9a-f]{32}$ ]]
printf 'acquire.write x shared_data %s\nexec x add:100\ncheck.range x 0 4 0\ncommit x\n' "$old" >"$tmp/rollback.rfa"
reject "$inside/rollback.rfa" 67108864 'word mismatch'
printf 'acquire.write x shared_data %s\nexec x add:100\nfree x\n' "$old" >"$tmp/abort.rfa"
success "$inside/abort.rfa" | grep -q 'retained_bytes=67108864'
printf 'acquire x shared_data %s\nsum x 117440512\nrelease x\n' "$old" >"$tmp/old-read.rfa"
success "$inside/old-read.rfa" >/dev/null
printf 'acquire.write x shared_data %s\nexec.range x 4 8 add:5\nsum x 117440522\ncommit x\n' "$old" >"$tmp/commit.rfa"
committed=$(success "$inside/commit.rfa")
new=$(generation "$committed")
[[ "$new" =~ ^[0-9a-f]{32}$ && "$new" != "$old" ]]
grep -q 'provider_copy=yes staged_bytes=0' <<<"$committed"
grep -q '^OK .*retained_bytes=67108864' <<<"$committed"
reject "$inside/old-read.rfa" 67108864 'stale publication generation'
reject "$inside/commit.rfa" 67108864 'stale publication generation'
printf 'destroy shared_data %s\n' "$old" >"$tmp/old-destroy.rfa"
reject "$inside/old-destroy.rfa" 67108864 'stale publication generation'
printf 'acquire x shared_data %s\nsum x 117440522\ncheck.range x 0 4 7\ncheck.range x 4 8 12\ncheck.range x 12 67108852 7\nrelease x\n' "$new" >"$tmp/new-read.rfa"
success "$inside/new-read.rfa" >/dev/null
printf 'destroy shared_data %s\n' "$new" >"$tmp/destroy.rfa"
success "$inside/destroy.rfa" | grep -q '^OK .*retained_bytes=0'
republished=$(success /programs/persistent-publish.rfa)
fresh=$(generation "$republished")
[[ "$fresh" =~ ^[0-9a-f]{32}$ && "$fresh" != "$old" && "$fresh" != "$new" ]]
reject "$inside/old-read.rfa" 67108864 'stale publication generation'
reject "$inside/new-read.rfa" 67108864 'stale publication generation'
printf 'destroy shared_data %s\n' "$fresh" >"$tmp/destroy.rfa"
success "$inside/destroy.rfa" | grep -q '^OK .*retained_bytes=0'
echo "versioned_write_lease_validated=yes rollback=yes stale_generation_rejected=yes retained_bytes=0"
