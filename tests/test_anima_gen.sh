#!/usr/bin/env bash
# test_anima_gen.sh — Anima end to end on a converted pack: load by path (`image` capability), txt2img -> a PNG of the
# requested size, the pack's OWN recipe when the body names none (`<recommended_steps> steps, cfg <recommended_cfg>`
# on the engagement line), CFG by ENGAGEMENT (the line reads `cfg 4.00` and the render differs from cfg 1.0) with
# `negative_prompt` steering the uncond branch, variation at strength 0.15 keeping a split source's structure while
# 0.9 diverges past it (the SDEdit gradient: a no-op encoder fails the second arm, an encoder of garbage the first),
# `mode:"edit"` refused by name, and a second server on an encoder-stripped copy of the pack declining variation BY
# NAME. Alive + no MLX error. The wire contract, never picture quality.
#
#   ANIMA_MODEL=<dir> ./tests/test_anima_gen.sh [port]
#
# The dir is a `scripts/convert_anima_weights.py` pack (config.json + transformer/text_encoder/vae shards +
# tokenizer/ + t5_tokenizer/); there is no public download to default to, so this SKIPs without the env var.
# Parity: tests/dump_anima_*_fixtures.py + the env-gated oracles in src/plugins/anima/anima.zig.

set -uo pipefail
source "$(dirname "$0")/lib/server.sh"
PORT="${1:-11398}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="$ROOT/zig-out/bin/mlx-serve"
[ -x "$BIN" ] || { echo "FAIL: build first (zig build -Doptimize=ReleaseFast)"; exit 1; }
MODEL="${ANIMA_MODEL:-}"
[ -n "$MODEL" ] && [ -f "$MODEL/config.json" ] && [ -f "$MODEL/transformer.safetensors" ] \
  || { echo "SKIP: no Anima pack (set ANIMA_MODEL to a scripts/convert_anima_weights.py dir)"; exit 0; }

# The variant's own recipe: the fallback arm greps these, so the script runs on turbo (10 / 1.0) and base alike.
read -r REC_STEPS REC_CFG <<<"$(python3 - "$MODEL/config.json" <<'PY'
import json, sys
c = json.load(open(sys.argv[1]))
print(c.get("recommended_steps") or 10, "%.2f" % float(c.get("recommended_cfg") or 1.0))
PY
)"

OUT="$(mktemp -d)"
LOG="$OUT/server.log"
"$BIN" --serve --model-dir "$OUT" --port "$PORT" >"$LOG" 2>&1 &
SRV=$!
SRV2=""
trap 'kill $SRV $SRV2 2>/dev/null' EXIT
srv_wait_health "http://127.0.0.1:$PORT" 60 1 "$SRV" || kill -0 "$SRV" 2>/dev/null || { echo "FAIL: server did not start"; tail -5 "$LOG"; exit 1; }
FAILS=0
pass() { echo "PASS: $1"; }
fail() { echo "FAIL: $1"; FAILS=$((FAILS + 1)); }
ID="$(basename "$MODEL")"
gen() { # gen <out.json> <json fields> -> http code
  curl -s -m 3600 "http://127.0.0.1:$PORT/v1/images/generations" -H 'Content-Type: application/json' \
    -d "{\"model\":\"$ID\",\"size\":\"512x512\",$2}" -o "$1" -w '%{http_code}'
}
png_check() { python3 - "$1" <<'PY'
import sys, json, base64, struct
b = base64.b64decode(json.load(open(sys.argv[1]))["data"][0]["b64_json"])
assert b[:8] == b"\x89PNG\r\n\x1a\n", "not a PNG"
assert struct.unpack(">II", b[16:24]) == (512, 512), "wrong size"
assert b[25] == 2, "wrong PNG color type (want RGB)"
PY
}

# metrics.py: mean |R| split of the reply (dark-left/bright-right retention) and the mean abs RGB difference vs
# the source PNG — the SDEdit arms compare these, so no absolute quality threshold is involved.
cat > "$OUT/metrics.py" <<'PY'
import sys, json, base64, zlib, struct

def rgb(path, is_json):
    b = base64.b64decode(json.load(open(path))["data"][0]["b64_json"]) if is_json else open(path, "rb").read()
    assert b[:8] == b"\x89PNG\r\n\x1a\n", "not a PNG"
    pos, idat, w, h = 8, b"", 0, 0
    while pos < len(b):
        ln, typ = struct.unpack(">I4s", b[pos:pos+8]); d = b[pos+8:pos+8+ln]; pos += 12 + ln
        if typ == b"IHDR": w, h, _, ct = struct.unpack(">IIBB", d[:10]); assert ct == 2
        elif typ == b"IDAT": idat += d
    raw, stride = zlib.decompress(idat), w * 3
    prev, out = bytearray(stride), []
    for y in range(h):
        f = raw[y*(stride+1)]
        line = bytearray(raw[y*(stride+1)+1:(y+1)*(stride+1)])
        for i in range(stride):
            a = line[i-3] if i >= 3 else 0
            b = prev[i]
            c = prev[i-3] if i >= 3 else 0
            if f == 1: line[i] = (line[i]+a) & 0xFF
            elif f == 2: line[i] = (line[i]+b) & 0xFF
            elif f == 3: line[i] = (line[i]+(a+b)//2) & 0xFF
            elif f == 4:
                pr = a + b - c
                pa, pb, pc = abs(pr-a), abs(pr-b), abs(pr-c)
                r = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                line[i] = (line[i]+r) & 0xFF
        prev = line
        out.append(line)
    return w, h, out

w1, h1, rows = rgb(sys.argv[1], True)
w2, h2, src = rgb(sys.argv[2], False)
assert (w1, h1) == (w2, h2), "canvas differs from the source"
left = right = nl = 0
for y in range(0, h1, 16):
    for x in range(0, w1//2, 8): left += rows[y][x*3]; nl += 1
    for x in range(w1//2, w1, 8): right += rows[y][x*3]; nl += 1
total = n = 0
for y in range(0, h1, 4):
    line, srcline = rows[y], src[y]
    for x in range(0, w1, 4):
        i = x * 3
        total += abs(line[i]-srcline[i]) + abs(line[i+1]-srcline[i+1]) + abs(line[i+2]-srcline[i+2])
        n += 1
print("%d %d %.1f" % (left//nl, right//nl, total/(3.0*n)))
PY

curl -s "http://127.0.0.1:$PORT/v1/load-model" -H 'Content-Type: application/json' -d "{\"model\":\"$MODEL\"}" >/dev/null
curl -s "http://127.0.0.1:$PORT/v1/models" | python3 -c "
import sys, json
m = [x for x in json.load(sys.stdin)['data'] if x['id'] == '$ID']
assert m and m[0]['state'] == 'ready' and 'image' in m[0]['capabilities'], m" \
  && pass "load by path -> ready with the image capability" || fail "pack did not load as an image model"

[ "$(gen "$OUT/a.json" '"prompt":"a red apple on a wooden table, simple illustration","steps":2,"seed":7')" = 200 ] \
  && png_check "$OUT/a.json" && pass "txt2img (2 steps) -> 512x512 PNG" || fail "txt2img"

# No steps, no guidance_scale: the engine must fall back to the pack's own recipe, and say so.
[ "$(gen "$OUT/recipe.json" '"prompt":"a red apple on a wooden table, simple illustration","seed":7')" = 200 ] \
  && png_check "$OUT/recipe.json" && pass "recipe-fallback request -> PNG" || fail "recipe fallback"
grep -q "anima: 512x512, $REC_STEPS steps, cfg $REC_CFG" "$LOG" \
  && pass "the pack's recipe engaged ($REC_STEPS steps, cfg $REC_CFG)" || fail "no engagement line for the pack's recipe"

# CFG: guidance_scale 4 runs the two-forward path (the engagement line carries it) and changes the render;
# at the same scale and seed, a negative prompt changes it again — the uncond branch is steered, not ignored.
[ "$(gen "$OUT/g1.json" '"prompt":"a red apple on a wooden table, simple illustration","steps":2,"seed":7,"guidance_scale":4')" = 200 ] \
  && png_check "$OUT/g1.json" && pass "guided txt2img -> PNG" || fail "guided txt2img"
grep -q "anima: 512x512, 2 steps, cfg 4.00" "$LOG" \
  && pass "guidance_scale engaged (cfg 4.00 on the log line)" || fail "cfg 4.00 never logged"
cmp -s "$OUT/a.json" "$OUT/g1.json" && fail "guidance did not change the render" || pass "guidance changes the render"
[ "$(gen "$OUT/g2.json" '"prompt":"a red apple on a wooden table, simple illustration","steps":2,"seed":7,"guidance_scale":4,"negative_prompt":"blurry, low quality"')" = 200 ] \
  && pass "negative_prompt request -> 200" || fail "negative_prompt request"
cmp -s "$OUT/g1.json" "$OUT/g2.json" && fail "negative_prompt had no effect at fixed cfg/seed" || pass "negative_prompt changes the render"

# ── variation: a synthetic dark-left/bright-right source; 0.15 must keep it, 0.9 must diverge.
python3 - "$OUT/src.png" <<'PY'
import sys, struct, zlib
W = H = 512
rows = b""
for _ in range(H):
    row = bytearray([0])
    for x in range(W):
        row += bytes([10 + 230 * x // (W - 1), 40, 90])
    rows += bytes(row)
def chunk(t, d):
    return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d))
open(sys.argv[1], "wb").write(b"\x89PNG\r\n\x1a\n"
    + chunk(b"IHDR", struct.pack(">IIBBBBB", W, H, 8, 2, 0, 0, 0))
    + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))
PY
python3 -c 'import base64,sys; open(sys.argv[2],"w").write(base64.b64encode(open(sys.argv[1],"rb").read()).decode())' "$OUT/src.png" "$OUT/src.b64"
SRC_B64="$(cat "$OUT/src.b64")"
[ "$(gen "$OUT/v_low.json" "\"prompt\":\"the same gradient, unchanged\",\"mode\":\"variation\",\"strength\":0.15,\"steps\":6,\"seed\":5,\"image\":\"$SRC_B64\"")" = 200 ] \
  && png_check "$OUT/v_low.json" && pass "variation strength 0.15 -> PNG" || fail "variation 0.15"
[ "$(gen "$OUT/v_high.json" "\"prompt\":\"the same gradient, unchanged\",\"mode\":\"variation\",\"strength\":0.9,\"steps\":6,\"seed\":5,\"image\":\"$SRC_B64\"")" = 200 ] \
  && png_check "$OUT/v_high.json" && pass "variation strength 0.9 -> PNG" || fail "variation 0.9"
[ "$(grep -c "(variation)" "$LOG")" -ge 2 ] && pass "both variation arms engaged ((variation) logged)" || fail "no variation engagement line"
read -r L R MAD_LOW <<<"$(python3 "$OUT/metrics.py" "$OUT/v_low.json" "$OUT/src.png")"
read -r _ _ MAD_HIGH <<<"$(python3 "$OUT/metrics.py" "$OUT/v_high.json" "$OUT/src.png")"
python3 -c "import sys; sys.exit(0 if float(sys.argv[1]) - float(sys.argv[2]) > 60 else 1)" "$R" "$L" \
  && pass "strength 0.15 kept the source's split (R $L -> $R)" || fail "strength 0.15 lost the source (R $L -> $R)"
python3 -c "import sys; lo, hi = float(sys.argv[1]), float(sys.argv[2]); sys.exit(0 if lo < 40 and hi > 2*lo else 1)" "$MAD_LOW" "$MAD_HIGH" \
  && pass "SDEdit gradient: 0.15 near-exact (mad $MAD_LOW), 0.9 reads fresh (mad $MAD_HIGH)" \
  || fail "no SDEdit gradient (mad 0.15=$MAD_LOW 0.9=$MAD_HIGH)"

# ── no edit training: mode:"edit" is refused by name, not a crash.
code="$(gen "$OUT/edit.json" "\"prompt\":\"make it night\",\"mode\":\"edit\",\"image\":\"$SRC_B64\"")"
[ "$code" = 400 ] && grep -q "instruction editing" "$OUT/edit.json" \
  && pass "mode:\"edit\" -> 400 by name" || fail "edit returned $code: $(head -c 200 "$OUT/edit.json")"

curl -sf "http://127.0.0.1:$PORT/health" >/dev/null && pass "server alive" || fail "server died"
grep -q "\[mlx\]" "$LOG" && fail "MLX error in the log"
curl -s "http://127.0.0.1:$PORT/v1/unload-model" -H 'Content-Type: application/json' -d "{\"model\":\"$ID\"}" >/dev/null

# ── a pack WITHOUT the VAE encoder declines variation BY NAME: a second, short-lived server on a copy that
# symlinks every file but a vae.safetensors rewritten to drop the encoder.* tensors.
if [ -f "$MODEL/vae.safetensors" ]; then
  NOENC="$OUT/noenc"
  mkdir -p "$NOENC"
  for f in "$MODEL"/*; do
    b="$(basename "$f")"
    [ "$b" = "vae.safetensors" ] && continue
    ln -s "$f" "$NOENC/$b"
  done
  python3 - "$MODEL/vae.safetensors" "$NOENC/vae.safetensors" <<'PY'
import json, struct, sys
buf = open(sys.argv[1], "rb").read()
n = struct.unpack("<Q", buf[:8])[0]
h = json.loads(buf[8:8+n]); data = buf[8+n:]
assert any(k.startswith("encoder.") for k in h), "source pack has no encoder to strip"
out, blobs, off = {}, [], 0
for k, t in h.items():
    if k == "__metadata__" or k.startswith("encoder."):
        continue
    lo, hi = t["data_offsets"]
    blobs.append(data[lo:hi]); t["data_offsets"] = [off, off + hi - lo]; off += hi - lo
    out[k] = t
if "__metadata__" in h: out["__metadata__"] = h["__metadata__"]
hdr = json.dumps(out).encode(); hdr += b" " * (-len(hdr) % 8)
open(sys.argv[2], "wb").write(struct.pack("<Q", len(hdr)) + hdr + b"".join(blobs))
PY
  PORT2=$((PORT + 1))
  LOG2="$OUT/noenc.log"
  "$BIN" --model "$NOENC" --serve --port "$PORT2" >"$LOG2" 2>&1 &
  SRV2=$!
  if srv_wait_health "http://127.0.0.1:$PORT2" 240 1 "$SRV2"; then
    code="$(curl -s -m 600 "http://127.0.0.1:$PORT2/v1/images/generations" -H 'Content-Type: application/json' \
      -d "{\"size\":\"256x256\",\"steps\":2,\"seed\":3,\"prompt\":\"x\",\"mode\":\"variation\",\"image\":\"$SRC_B64\"}" \
      -o "$OUT/noenc.json" -w '%{http_code}')"
    [ "$code" = 400 ] && grep -q "isn't available" "$OUT/noenc.json" \
      && pass "encoder-stripped pack declines variation by name" || fail "no-encoder variation returned $code"
  else
    fail "no-encoder server did not start"
  fi
  kill $SRV2 2>/dev/null
  SRV2=""
else
  echo "SKIP: pack has no vae.safetensors for the encoder-stripped arm"
fi

[ "$FAILS" = 0 ] && echo "ALL PASS" || { echo "$FAILS FAILED (log: $LOG)"; exit 1; }
