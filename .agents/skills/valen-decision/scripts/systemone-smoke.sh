#!/usr/bin/env bash
# Generate the deterministic Valen screenshot, or send it to a running server.
# Usage:
#   systemone-smoke.sh --image-only [output.png]
#   systemone-smoke.sh BASE_URL [output.png]
set -euo pipefail

usage() {
  echo "usage: $0 --image-only [output.png] | $0 BASE_URL [output.png]" >&2
  exit 2
}

mode=post
if [[ ${1:-} == "--image-only" ]]; then
  mode=image
  shift
  if (( $# > 1 )); then usage; fi
  base_url=""
  image=${1:-/tmp/valen-systemone.png}
else
  if (( $# < 1 || $# > 2 )); then usage; fi
  base_url=$1
  image=${2:-/tmp/valen-systemone.png}
fi

# Keep Pillow in an ephemeral uv environment; the POST uses only the stdlib.
uv run --with pillow python - "$mode" "$base_url" "$image" <<'PY'
import base64
import json
from pathlib import Path
import sys
import urllib.error
import urllib.request

from PIL import Image, ImageDraw, ImageFont

mode, base_url, image_name = sys.argv[1:]
width, height = 1280, 800
expected = (440, 320, 840, 480)  # x1, y1, x2, y2 in original-image pixels
image_path = Path(image_name)
image_path.parent.mkdir(parents=True, exist_ok=True)

image = Image.new("RGB", (width, height), "white")
draw = ImageDraw.Draw(image)
draw.text((40, 40), "Valen SystemOne smoke test", fill="black")
try:
    font = ImageFont.load_default(size=48)
except TypeError:  # Pillow before the sized default-font API
    font = ImageFont.load_default()
draw.rectangle(expected, fill=(35, 100, 220), outline=(10, 50, 130), width=3)
draw.text(((expected[0] + expected[2]) // 2, (expected[1] + expected[3]) // 2),
          "Submit", fill="white", font=font, anchor="mm")
image.save(image_path, format="PNG")
print(f"generated {image_path} ({width}x{height})")
print("expected pixel bbox:", expected)
if mode == "image":
    raise SystemExit(0)

data_url = "data:image/png;base64," + base64.b64encode(image_path.read_bytes()).decode("ascii")
payload = {
    "model": "valen",
    "state": "Inspect the screenshot and identify the blue Submit button.",
    "images": [{"url": data_url}],
    "questions": {
        "readable": {
            "type": "noul",
            "instructions": "The screenshot is readable and contains a blue Submit button.",
        },
        "action": {
            "type": "choice",
            "instructions": "Which action is visible?",
            "criteria": {
                "click": "A clickable button is visible",
                "none": "No clickable button is visible",
            },
        },
        "target": {
            "type": "bbox",
            "instructions": "The blue Submit button.",
            "image": 0,
        },
    },
    "temperature": 1.0,
}
url = base_url.rstrip("/") + "/v1/systemone"
request = urllib.request.Request(
    url,
    data=json.dumps(payload).encode("utf-8"),
    headers={"Content-Type": "application/json"},
    method="POST",
)
try:
    with urllib.request.urlopen(request, timeout=300) as response:
        result = json.load(response)
except urllib.error.HTTPError as exc:
    detail = exc.read().decode("utf-8", errors="replace")
    raise SystemExit(f"HTTP {exc.code} from {url}: {detail}")

answers = result.get("answers")
if not isinstance(answers, dict):
    raise SystemExit(f"response has no answers object: {result}")
missing = {"readable", "action", "target"} - set(answers)
if missing:
    raise SystemExit(f"missing answers {sorted(missing)}: {answers}")
print("answers:")
print(json.dumps(answers, indent=2, sort_keys=True))

bbox = answers["target"].get("bbox")
if not isinstance(bbox, list) or len(bbox) != 4:
    raise SystemExit(f"target answer has no four-element bbox: {answers['target']}")
predicted = [bbox[0] * width, bbox[1] * height, bbox[2] * width, bbox[3] * height]
print("predicted pixel bbox:", [round(value, 2) for value in predicted])
print("expected pixel bbox:", expected)
print("absolute pixel error:", [round(abs(a - b), 2) for a, b in zip(predicted, expected)])
PY
