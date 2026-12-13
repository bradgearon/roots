#!/usr/bin/env bash
# Publish a synthetic moving BGRA test card, then update the upper 256x64 band.
# Run while the tuner is open. The test card is not captured desktop video.
set -euo pipefail
image="$1"; sock="$2"
uidgid="$(id -u):$(id -g)"
docker_cli=(docker)
if [[ "${ROOTS_DOCKER_SUDO:-0}" == 1 ]]; then docker_cli=(sudo docker); fi
tmp=$(mktemp -d "$sock/video-demo.XXXXXX"); trap 'rm -rf "$tmp"' EXIT
inside="/fabric/$(basename "$tmp")"
submit(){
  "${docker_cli[@]}" run --rm --user "$uidgid" --network none --read-only \
    --cap-drop ALL --security-opt no-new-privileges \
    --mount "type=bind,src=$sock,dst=/fabric,readonly" \
    --entrypoint /usr/local/bin/fabric-submit "$image" /fabric/owner.sock "$inside/$1"
}
{
  printf 'alloc.segmented x 1 64\nfill x 0xff204080\n'
  for i in $(seq 0 7); do
    printf 'exec.range x %s 8192 mad:0:%s\n' "$((i*8192))" "$((0xff000000+i*0x00202010))"
  done
  printf 'publish x video_demo\n'
} >"$tmp/publish.rfa"
result=$(submit publish.rfa); printf '%s\n' "$result"
gen=$(sed -nE 's/^OK .* generation=([0-9a-f]{32})$/\1/p' <<<"$result")
[[ "$gen" =~ ^[0-9a-f]{32}$ ]]
echo "Tune video_demo as 256x256:bgra at offset 0. Ctrl-C stops updates; publication remains."
while :; do
  printf 'acquire.write.range x video_demo %s 0 65536\ngraph.begin\nexec.range x 0 65536 add:257\ngraph.submit\ncommit x\n' "$gen" >"$tmp/update.rfa"
  result=$(submit update.rfa)
  gen=$(sed -nE 's/^OK .* generation=([0-9a-f]{32})$/\1/p' <<<"$result")
  [[ "$gen" =~ ^[0-9a-f]{32}$ ]]
  sleep .2
done
