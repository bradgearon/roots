#!/usr/bin/env bash
# Run against a fresh owner with ROOTS_FABRIC_WATCH=1 and >=2 MiB budget.
set -euo pipefail
image="$1"
sock="$2"
uidgid="$(id -u):$(id -g)"
docker_cli=(docker)
if [[ "${ROOTS_DOCKER_SUDO:-0}" == 1 ]]; then docker_cli=(sudo docker); fi
tmp=$(mktemp -d "$sock/video-test.XXXXXX")
trap 'rm -rf "$tmp"' EXIT
inside="/fabric/$(basename "$tmp")"
submit(){
  "${docker_cli[@]}" run --rm --user "$uidgid" --network none --read-only \
    --cap-drop ALL --security-opt no-new-privileges \
    --mount "type=bind,src=$sock,dst=/fabric,readonly" \
    --entrypoint /usr/local/bin/fabric-submit "$image" /fabric/owner.sock "$inside/$1"
}
printf 'alloc.segmented x 1 64\nfill x 7\npublish x video_test\n' >"$tmp/publish.rfa"
published=$(submit publish.rfa)
old=$(sed -nE 's/^OK .* generation=([0-9a-f]{32})$/\1/p' <<<"$published")
[[ "$old" =~ ^[0-9a-f]{32}$ ]]
python3 "$(dirname "$0")/video-watch-check.py" "$sock/owner.sock"
printf 'acquire.write.range x video_test %s 65532 8\nexec.range x 65532 8 add:5\ncommit x\n' "$old" >"$tmp/update.rfa"
updated=$(submit update.rfa)
new=$(sed -nE 's/^OK .* generation=([0-9a-f]{32})$/\1/p' <<<"$updated")
[[ "$new" =~ ^[0-9a-f]{32}$ && "$new" != "$old" ]]
python3 - "$(dirname "$0")" "$sock/owner.sock" "$old" "$new" <<'PY'
import importlib.util,sys
from pathlib import Path
s=importlib.util.spec_from_file_location("fabric_video",Path(sys.argv[1])/"fabric-video.py")
v=importlib.util.module_from_spec(s);sys.modules[s.name]=v;s.loader.exec_module(v)
r=next(x for x in v.regions(sys.argv[2]) if x.name=="video_test")
assert r.generation==sys.argv[4] and r.instance==sys.argv[3]
assert (r.hot,r.hot_length,r.commits)==(65532,8,1)
assert v.snapshot(sys.argv[2],r,65532,8,True)[0]==bytes([12,0,0,0])*2
PY
printf 'destroy video_test %s\n' "$new" >"$tmp/destroy.rfa"
destroyed=$(submit destroy.rfa)
grep -q '^OK .*retained_bytes=0' <<<"$destroyed"
echo "video_watch_validated=yes committed_change=yes retained_bytes=0"
