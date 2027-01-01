#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["pillow>=10"]
# ///
"""Repeatable verification & golden benchmark harness for SkyCUA-27B (issue #205).

Exercises `skycua-serve`'s V1 HTTP wire API (`GET /readyz`, `POST /v1/cua/act`):
  1. 16x16 labeled Click Grid (1024x1024) in `skycua_fast` mode (16 cells including the
     6 canonical parity cells from vanch007/SkyCUA-27B-mlx-8bit).
  2. Synthetic UI grounding + `type` writer test (verifies `lm_head` + writer loop).
  3. Slow-path (`native_think`) + `skycua_dual` escalation + repeated fast/slow switching.
  4. Saves full JSON results and optionally compares pixel deltas against a baseline JSON.

Dependencies: stdlib + Pillow (`PIL`).
Usage:
  python3 tests/bench_skycua.py --endpoint http://127.0.0.1:18000 --out /tmp/skycua-nvfp4.json
  python3 tests/bench_skycua.py --endpoint http://127.0.0.1:18000 --compare /tmp/skycua-bf16.json
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import math
import statistics
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from uuid import uuid4

from PIL import Image, ImageDraw, ImageFont

GRID_SIZE = 1024
GRID_CELLS = 16
CELL_PX = GRID_SIZE // GRID_CELLS  # 64 px

# First 6 are the canonical parity cells; next 10 span corners, edges, and interior.
GRID_TARGETS: list[tuple[int, int]] = [
    (0, 3),
    (5, 10),
    (10, 1),
    (15, 8),
    (4, 15),
    (9, 6),
    (0, 0),
    (0, 15),
    (15, 0),
    (15, 15),
    (2, 7),
    (7, 2),
    (7, 13),
    (12, 4),
    (13, 12),
    (8, 8),
]


def _load_font(size: int):
    for candidate in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf",
    ):
        if Path(candidate).is_file():
            return ImageFont.truetype(candidate, size)
    return ImageFont.load_default()


def render_click_grid() -> bytes:
    """Render a crisp 1024x1024 16x16 labeled grid with coordinates '(row,col)'."""
    img = Image.new("RGB", (GRID_SIZE, GRID_SIZE), (245, 247, 250))
    draw = ImageDraw.Draw(img)
    font = _load_font(15)
    for r in range(GRID_CELLS):
        for c in range(GRID_CELLS):
            x0, y0 = c * CELL_PX, r * CELL_PX
            x1, y1 = x0 + CELL_PX, y0 + CELL_PX
            bg = (255, 255, 255) if (r + c) % 2 == 0 else (232, 238, 246)
            draw.rectangle([x0, y0, x1 - 1, y1 - 1], fill=bg, outline=(140, 155, 175), width=1)
            label = f"{r},{c}"
            bbox = draw.textbbox((0, 0), label, font=font)
            tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
            draw.text((x0 + (CELL_PX - tw) // 2, y0 + (CELL_PX - th) // 2), label, fill=(20, 28, 40), font=font)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def render_ui_mock() -> tuple[bytes, dict[str, tuple[int, int, int, int]]]:
    """Render a clean 1280x800 desktop app mockup with known element bounding boxes."""
    w, h = 1280, 800
    img = Image.new("RGB", (w, h), (244, 246, 249))
    draw = ImageDraw.Draw(img)
    f_title = _load_font(26)
    f_body = _load_font(20)

    # Top bar
    draw.rectangle([0, 0, w, 64], fill=(28, 37, 54))
    draw.text((28, 18), "SkyCUA Verification Console", fill=(255, 255, 255), font=f_title)

    boxes = {
        "search_input": (120, 140, 680, 196),
        "submit_button": (710, 140, 870, 196),
        "cancel_button": (890, 140, 1050, 196),
        "settings_tab": (120, 280, 320, 340),
        "delete_button": (960, 660, 1180, 724),
    }

    # Search input
    draw.rectangle(boxes["search_input"], fill=(255, 255, 255), outline=(120, 136, 160), width=2)
    draw.text((136, 156), "Search...", fill=(140, 150, 165), font=f_body)

    # Submit button (blue)
    draw.rectangle(boxes["submit_button"], fill=(37, 99, 235), outline=(29, 78, 216), width=2)
    draw.text((752, 156), "Submit", fill=(255, 255, 255), font=f_body)

    # Cancel button (gray)
    draw.rectangle(boxes["cancel_button"], fill=(226, 232, 240), outline=(148, 163, 184), width=2)
    draw.text((936, 156), "Cancel", fill=(30, 41, 59), font=f_body)

    # Settings tab
    draw.rectangle(boxes["settings_tab"], fill=(255, 255, 255), outline=(59, 130, 246), width=2)
    draw.text((170, 298), "Settings", fill=(30, 58, 138), font=f_body)

    # Delete button (red)
    draw.rectangle(boxes["delete_button"], fill=(220, 38, 38), outline=(185, 28, 28), width=2)
    draw.text((1008, 680), "Delete All", fill=(255, 255, 255), font=f_body)

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue(), boxes


def http_json(url: str, payload: dict | None = None, timeout: float = 180.0) -> tuple[int, dict, float]:
    t0 = time.perf_counter()
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data is not None else "GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))
            return resp.status, body, (time.perf_counter() - t0) * 1000.0
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        try:
            body = json.loads(raw)
        except Exception:
            body = {"raw": raw}
        return exc.code, body, (time.perf_counter() - t0) * 1000.0


def act(
    endpoint: str,
    png: bytes,
    width: int,
    height: int,
    task: str,
    *,
    domain: str = "grounding",
    mode: str = "skycua_fast",
    stall: bool = False,
    max_new_tokens: int = 256,
) -> tuple[int, dict, float]:
    payload = {
        "version": 1,
        "task": task,
        "domain": domain,
        "mode": mode,
        "episode_id": uuid4().hex,
        "request_id": uuid4().hex,
        "step": 0,
        "profile": "",
        "max_new_tokens": max_new_tokens,
        "observation": {
            "width": width,
            "height": height,
            "encoding": "png",
            "channels": 3,
            "dtype": "uint8",
            "data": base64.b64encode(png).decode("ascii"),
        },
        "history": [],
        "history_frames": [],
        "routing": {
            "stall_detected": stall,
            "verify_before_finish": False,
            "consecutive_fast_steps": 0,
            "slow_steps_in_ep": 0,
            "max_slow_steps_per_ep": 0,
        },
        "context": {},
    }
    return http_json(f"{endpoint.rstrip('/')}/v1/cua/act", payload)


def extract_point(resp: dict, width: int, height: int) -> tuple[str | None, float | None, float | None]:
    actions = (resp.get("plan") or {}).get("actions") or []
    if not actions:
        return None, None, None
    a = actions[0]
    pt = a.get("point")
    if pt and len(pt) == 2:
        return a.get("kind"), float(pt[0]) * width, float(pt[1]) * height
    return a.get("kind"), None, None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--endpoint", default="http://127.0.0.1:18000")
    ap.add_argument("--out", type=Path, help="Write full JSON benchmark report here")
    ap.add_argument("--compare", type=Path, help="Optional baseline JSON to compute pixel deltas against")
    ap.add_argument("--toggle-rounds", type=int, default=6, help="Number of fast/slow toggle pairs to stress-test")
    args = ap.parse_args()

    # 0. Readiness probe
    code, ready, ready_ms = http_json(f"{args.endpoint.rstrip('/')}/readyz")
    print(f"/readyz -> HTTP {code} ({ready_ms:.1f} ms): status={ready.get('status')} backend={ready.get('backend')}")
    if code != 200 or not ready.get("ready"):
        print(json.dumps(ready, indent=2), file=sys.stderr)
        return 1

    # 1. 16x16 Click Grid (skycua_fast)
    grid_png = render_click_grid()
    grid_results = []
    fast_wall_ms = []
    fast_server_ms = []
    print("\n=== 16x16 Click Grid (skycua_fast, grounding) ===")
    for r, c in GRID_TARGETS:
        x0, y0 = c * CELL_PX, r * CELL_PX
        x1, y1 = x0 + CELL_PX, y0 + CELL_PX
        cx, cy = x0 + CELL_PX / 2.0, y0 + CELL_PX / 2.0
        task = f"Click cell {r},{c}"
        code, resp, wall_ms = act(args.endpoint, grid_png, GRID_SIZE, GRID_SIZE, task, domain="grounding", mode="skycua_fast")
        kind, px, py = extract_point(resp, GRID_SIZE, GRID_SIZE)
        hit = bool(code == 200 and resp.get("status") == "ok" and kind == "click" and px is not None and x0 <= px <= x1 and y0 <= py <= y1)
        err = math.hypot(px - cx, py - cy) if px is not None and py is not None else None
        srv_ms = (resp.get("timing_ms") or {}).get("server_total")
        if code == 200 and resp.get("status") == "ok":
            fast_wall_ms.append(wall_ms)
            if srv_ms is not None:
                fast_server_ms.append(srv_ms)
        route = (resp.get("route") or {}).get("accepted")
        print(
            f"  ({r:2d},{c:2d}) center=({cx:5.1f},{cy:5.1f}) pred=({px if px is not None else -1:6.1f},{py if py is not None else -1:6.1f}) "
            f"kind={kind} route={route} hit={'PASS' if hit else 'FAIL'} err={err if err is not None else -1:5.1f}px "
            f"srv={srv_ms if srv_ms is not None else -1:6.1f}ms wall={wall_ms:6.1f}ms"
        )
        grid_results.append({
            "cell": [r, c],
            "bbox": [x0, y0, x1, y1],
            "center": [cx, cy],
            "http": code,
            "status": resp.get("status"),
            "route": route,
            "kind": kind,
            "pred_px": [round(px, 2), round(py, 2)] if px is not None and py is not None else None,
            "hit": hit,
            "center_err_px": round(err, 2) if err is not None else None,
            "server_ms": round(srv_ms, 2) if srv_ms is not None else None,
            "wall_ms": round(wall_ms, 2),
        })

    hits = sum(1 for x in grid_results if x["hit"])
    print(f"Click Grid Hit Rate: {hits}/{len(grid_results)} ({100.0 * hits / len(grid_results):.1f}%)")

    # 2. Synthetic Desktop UI (grounding + type writer)
    ui_png, boxes = render_ui_mock()
    ui_cases = [
        ("Submit button", "Click the blue Submit button", "submit_button", "grounding", "skycua_fast", "click"),
        ("Cancel button", "Click the Cancel button", "cancel_button", "grounding", "skycua_fast", "click"),
        ("Settings tab", "Click Settings", "settings_tab", "grounding", "skycua_fast", "click"),
        ("Delete All button", "Click the red Delete All button", "delete_button", "grounding", "skycua_fast", "click"),
        ("Type in Search", "Type 'hello skycua' into the Search box", "search_input", "desktop", "skycua_fast", "type"),
    ]
    ui_results = []
    print("\n=== Synthetic Desktop UI (fast grounding + writer) ===")
    for name, task, box_key, domain, mode, expected_kind in ui_cases:
        x0, y0, x1, y1 = boxes[box_key]
        code, resp, wall_ms = act(args.endpoint, ui_png, 1280, 800, task, domain=domain, mode=mode)
        kind, px, py = extract_point(resp, 1280, 800)
        actions = (resp.get("plan") or {}).get("actions") or []
        text_val = actions[0].get("text") if actions else None
        in_box = bool(px is not None and py is not None and x0 <= px <= x1 and y0 <= py <= y1)
        ok = bool(code == 200 and resp.get("status") == "ok" and kind == expected_kind and (in_box or expected_kind == "type"))
        print(
            f"  {name:18s} kind={kind} pred=({px if px is not None else -1:6.1f},{py if py is not None else -1:6.1f}) "
            f"in_box={in_box} text={text_val!r} ok={'PASS' if ok else 'FAIL'} wall={wall_ms:6.1f}ms"
        )
        ui_results.append({
            "name": name,
            "http": code,
            "status": resp.get("status"),
            "kind": kind,
            "pred_px": [round(px, 2), round(py, 2)] if px is not None and py is not None else None,
            "in_box": in_box,
            "text": text_val,
            "ok": ok,
            "wall_ms": round(wall_ms, 2),
        })

    # 3. Slow-path escalation (`native_think`) + `skycua_dual` stall escalation + fast/slow toggling
    print(f"\n=== Slow Path & Fast/Slow Toggling ({args.toggle_rounds} rounds) ===")
    slow_wall_ms = []
    toggle_ok = 0
    slow_sample = None
    for i in range(args.toggle_rounds):
        # Fast turn
        c_f, r_f, ms_f = act(
            args.endpoint, ui_png, 1280, 800, "Click the blue Submit button",
            domain="desktop", mode="skycua_fast",
        )
        # Slow turn (native_think via dual stall escalation on even rounds, direct native_think on odd)
        use_dual = (i % 2 == 0)
        c_s, r_s, ms_s = act(
            args.endpoint, ui_png, 1280, 800,
            "Carefully verify the screen and click the blue Submit button to submit the form.",
            domain="desktop",
            mode="skycua_dual" if use_dual else "native_think",
            stall=use_dual,
            max_new_tokens=512,
        )
        f_ok = c_f == 200 and r_f.get("status") == "ok" and (r_f.get("route") or {}).get("accepted") == "fast"
        s_ok = c_s == 200 and r_s.get("status") == "ok" and (r_s.get("route") or {}).get("accepted") == "native"
        if f_ok and s_ok:
            toggle_ok += 1
            slow_wall_ms.append(ms_s)
        if slow_sample is None:
            slow_sample = {
                "route": r_s.get("route"),
                "actions": (r_s.get("plan") or {}).get("actions"),
                "raw_text_preview": ((r_s.get("plan") or {}).get("raw_text") or "")[:300],
            }
        print(
            f"  round {i+1}: fast={'OK' if f_ok else 'FAIL'} ({ms_f:.0f}ms) | "
            f"slow({'dual+stall' if use_dual else 'native_think'})={'OK' if s_ok else 'FAIL'} "
            f"route={(r_s.get('route') or {}).get('accepted')}/{(r_s.get('route') or {}).get('reason')} ({ms_s:.0f}ms)"
        )

    # Summary
    def pct(vals: list[float], p: float) -> float | None:
        if not vals:
            return None
        s = sorted(vals)
        idx = min(len(s) - 1, max(0, int(math.ceil(p * len(s))) - 1))
        return round(s[idx], 1)

    summary = {
        "endpoint": args.endpoint,
        "ready": ready,
        "click_grid_hits": hits,
        "click_grid_total": len(grid_results),
        "fast_wall_p50_ms": round(statistics.median(fast_wall_ms), 1) if fast_wall_ms else None,
        "fast_wall_p95_ms": pct(fast_wall_ms, 0.95),
        "fast_server_p50_ms": round(statistics.median(fast_server_ms), 1) if fast_server_ms else None,
        "fast_server_p95_ms": pct(fast_server_ms, 0.95),
        "slow_wall_p50_ms": round(statistics.median(slow_wall_ms), 1) if slow_wall_ms else None,
        "toggle_rounds_passed": toggle_ok,
        "toggle_rounds_total": args.toggle_rounds,
        "ui_passed": sum(1 for u in ui_results if u["ok"]),
        "ui_total": len(ui_results),
        "grid_results": grid_results,
        "ui_results": ui_results,
        "slow_sample": slow_sample,
    }

    if args.compare and args.compare.is_file():
        base = json.loads(args.compare.read_text())
        deltas = []
        base_by_cell = {tuple(x["cell"]): x["pred_px"] for x in base.get("grid_results", [])}
        for item in grid_results:
            bpx = base_by_cell.get(tuple(item["cell"]))
            cpx = item["pred_px"]
            if bpx and cpx:
                deltas.append(math.hypot(cpx[0] - bpx[0], cpx[1] - bpx[1]))
        summary["compare_vs"] = str(args.compare)
        summary["max_px_delta"] = round(max(deltas), 2) if deltas else None
        summary["mean_px_delta"] = round(statistics.mean(deltas), 2) if deltas else None
        print(f"\nDelta vs {args.compare}: mean={summary['mean_px_delta']} px, max={summary['max_px_delta']} px")

    print("\n=== SUMMARY ===")
    print(json.dumps({k: v for k, v in summary.items() if k not in ("grid_results", "ui_results", "ready")}, indent=2))

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(summary, indent=2))
        print(f"Wrote report to {args.out}")

    return 0 if (hits == len(grid_results) and toggle_ok == args.toggle_rounds) else 2


if __name__ == "__main__":
    raise SystemExit(main())
