#!/usr/bin/env bash
# Smoke test against a running server: 11 API cases on sk_coffee.png, a multi-view and a video case on the
# stereo pair, and 9 bad requests. MODEL=4B ./smoke.sh tests the other model. JSON saved to results/ (8B) or results/$MODEL/.
set -euo pipefail
URL=${URL:-http://127.0.0.1:8000/api/generate}
MODEL=${MODEL:-8B}
cd "$(dirname "$0")"
[ "$MODEL" = 8B ] && OUT=${OUT:-results} || OUT=${OUT:-results/$MODEL}  # OUT: another folder, e.g. for another node
mkdir -p "$OUT"
IMG=test-images/sk_coffee.png

run() {  # name prompt [points-json] [max_new_tokens] [more curl arguments: other images, times]
  local args=(-sf -F "image=@$IMG" --form-string "model=$MODEL" --form-string "prompt=$2" --form-string "max_new_tokens=${4:-512}" "${@:5}")
  [ -n "${3:-}" ] && args+=(--form-string "points=$3")
  local tmp; tmp=$(mktemp "$OUT/.$1.XXXXXX")  # same folder, so the final mv is an atomic rename
  if ! curl "${args[@]}" "$URL" > "$tmp" || ! python3 -c "import json,sys; d=json.load(open(sys.argv[1])); assert d['model'] == sys.argv[3], d['model']; print(f\"{sys.argv[2]:10s} {d['seconds']:6.1f}s {d['new_tokens']:4d}tok\", [e['type'] for e in d['multi_modal']], d['text'][:90].replace(chr(10),' '))" "$tmp" "$1" "$MODEL"; then
    rm -f "$tmp"; echo "$1: request or answer failed; $OUT/$1.json left unchanged"; exit 1
  fi
  mv "$tmp" "$OUT/$1.json"
}
expect() {  # HTTP code, then curl arguments: the server must reject the request with that code
  local want=$1; shift; local code
  code=$(curl -s -o /dev/null -w '%{http_code}' --form-string "prompt=Point to the cup." "$@" "$URL")
  [ "$code" = "$want" ] || { echo "expected HTTP $want for $*, got $code"; exit 1; }
}
bad() { expect 400 -F "image=@$IMG" --form-string "$1"; }  # one form field that the server must reject

GRID=$(python3 -c "import json; n=8; print(json.dumps([{'x_norm':(i+.5)/n,'y_norm':(j+.5)/n} for j in range(n) for i in range(n)]))")
run caption  "Describe this image." "" 256
run point    "Point to the spoon."
run count    "How many cups are there?"
run segment  "Segment the cup."
run depthobj "Point to the spoon and tell me how far each is from the camera."
run normal   "Point to the table and give the surface normal at each."
run fov      "Give the horizontal and vertical field of view of this image, in degrees." "" 64
run box3d    "Find the 3D boxes for cup."
run afford   "Point to where I should grasp the cup."
run dopoints "Give step-by-step instructions, with points, to put the spoon in the cup." "" 400
request_id="smoke-$$-$RANDOM"
run depthgrid "What is the depth of {points}?" "$GRID" 1600 --form-string "request_id=$request_id"
curl -sf "${URL%/generate}/progress?request_id=$request_id" | python3 -c '
import json, sys; p = json.load(sys.stdin); d = json.load(open(sys.argv[1]))
assert p == {"tokens": d["new_tokens"], "max_new_tokens": 1600}, p' "$OUT/depthgrid.json" || { echo "progress count does not match the depth grid answer"; exit 1; }
# 12x12 in one request returned no depths on a photo; chunks of 36 points run as one batch of 4.
GRID12=$(python3 -c "import json; print(json.dumps([{'x_norm': (i + .5) / 12, 'y_norm': (j + .5) / 12} for j in range(12) for i in range(12)]))")
run depthgrid12 "What is the depth of {points}?" "$GRID12" 928 --form-string chunk=36
python3 -c '
import json, sys; d = json.load(open(sys.argv[1])); c = [x for e in d["multi_modal"] if e["type"] == "points_3d" for x in e["coordinates"] if x["depth"] > 0]
assert d["chunks"] == 4 and len(c) >= 108, (d["chunks"], len(c))' "$OUT/depthgrid12.json" || { echo "chunked 12x12 grid: too few depths"; exit 1; }
bad 'points=[{"x_norm":-0.1,"y_norm":0.5}]'
bad 'points=[{"x_norm":0.1,"y_norm":"NaN"}]'
bad 'chunk=-1'
bad 'model=16B'
bad 'points=[{"x_norm":0.5,"y_norm":0.5,"mm_ix":1}]'  # only one image was sent
bad 'times=[0,0.5]'                                    # two times for one frame
bad 'times=soon'
EIGHT=(); for _ in 1 2 3 4 5 6 7 8; do EIGHT+=(-F "image=@$IMG"); done
expect 400 "${EIGHT[@]}"                                  # more than 7 images
BIG=$(mktemp "$OUT/.big.XXXXXX")                        # a PNG header that claims 6000x6000 px (36 MP)
python3 - "$BIG" <<'PNG'
import struct, sys, zlib
chunk = lambda t, d: struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d))
open(sys.argv[1], "wb").write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 6000, 6000, 8, 2, 0, 0, 0)) + chunk(b"IEND", b""))
PNG
expect 413 -F "image=@$BIG;type=image/png"; rm -f "$BIG"  # refused from the header, before any decoding
# Rectified stereo pair: a point of the left image is on the same row of the right image, and not further right.
IMG=test-images/sk_motorcycle_left.png; RIGHT=(-F image=@test-images/sk_motorcycle_right.png)
run multiview "Track this point from Image 1 through all 2 images: {points}" '[{"x_norm":0.725,"y_norm":0.31,"mm_ix":0}]' 128 "${RIGHT[@]}"
pair=("${RIGHT[@]}" -F "image=@$IMG")
run multiview7 "Track this point from Image 1 through all 7 images: {points}" '[{"x_norm":0.725,"y_norm":0.31,"mm_ix":0}]' 256 "${pair[@]}" "${pair[@]}" "${pair[@]}"
run video "Track the motorcycle." "" 256 "${RIGHT[@]}" --form-string 'times=[0,0.5]'  # the pair as two video frames
python3 - "$OUT" <<'PY'
import json, sys
els = lambda name: json.load(open(f"{sys.argv[1]}/{name}.json"))["multi_modal"]
g = [e for e in els("depthgrid") if e["type"] == "points_3d"]
assert g and len(g[0]["coordinates"]) >= 48, "depth grid returned too few points"
assert any(e["type"] == "dopoints" for e in els("dopoints")), "no dopoints decoded"
right = [c for e in els("multiview") if e["type"] == "points" for c in e["coordinates"] if c["mm_ix"] == 1]
assert right and abs(right[0]["y_norm"] - 0.31) < 0.03 and right[0]["x_norm"] < 0.725 + 0.01, f"multi-view point not on the epipolar row: {right}"
seven = json.load(open(f"{sys.argv[1]}/multiview7.json"))
assert all(f"Image {i}:" in seven["text"] for i in range(1, 8)), seven["text"]
track = [c for e in els("video") if e["type"] in ("video_tracks", "video_points") for c in e["coordinates"]]
assert track and all(c["time"] in (0, 0.5) for c in track), f"no video points at the frame times: {track}"
print("depth grid points:", len(g[0]["coordinates"]), "| dopoints ok | multi-view x", round(right[0]["x_norm"], 3), "| video points:", len(track))
PY
