---
name: frigate
description: Operate the Frigate NVR (apps/frigate.yaml, two Tapo C200 cameras) - the UI-managed live config on the PVC, upgrading Frigate, Tapo two-way talk (phone mic to camera speaker) through go2rtc tapo:// and WebRTC on 10.0.0.203, and testing go2rtc sources without a restart. Use when upgrading Frigate, changing camera/go2rtc config, or debugging live view, audio or talk.
---

# Frigate

## Where things live
- `apps/frigate.yaml`: HelmRelease (blakeshome chart, image tag overridden to the latest stable Frigate). CPU only, no GPU.
- **Live config = `/config/active-config.yml` on the config PVC**, edited in the Frigate UI (or by script, below). The SOPS
  secret `frigate-config` is only a first-boot baseline; git drifts from live by design. Camera RTSP creds live in the live config.
- `apps/frigate-tapo.enc.yaml`: SOPS secret `frigate-tapo`, key `FRIGATE_TAPO_HASH` = uppercase SHA-256 of the Tapo APP
  (cloud account) password, loaded via `envFromSecrets`. Frigate substitutes `{FRIGATE_*}` env vars in go2rtc streams.
- `apps/frigate-webrtc.yaml`: LoadBalancer 10.0.0.203:8555 TCP+UDP (go2rtc WebRTC media), `allocateLoadBalancerNodePorts:
  false` (no NodePort; turning it off on an existing Service needs a delete + Flux recreate). Must be
  `externalTrafficPolicy: Cluster`: the pod runs on talos-210-73x, which has the control-plane label
  `node.kubernetes.io/exclude-from-external-load-balancers`, so with `Local` no MetalLB speaker announces the IP
  (ARP stays INCOMPLETE). The laptop node's speaker announces it and forwards to the pod.
- UI: `https://frigate.beluga-wyvern.ts.net` (HTTPS, tailnet; needed for the mic) or `http://frigate.hoam.lan`.

## Upgrading
1. Back up first (0.x upgrades migrate the DB, no downgrade without the old DB):
   in the pod, `python3 -c "import sqlite3;s=sqlite3.connect('/config/frigate.db');t=sqlite3.connect('/config/backup-pre-X/frigate.db');s.backup(t)"`
   plus a copy of `active-config.yml`; `kubectl cp` both off the node.
2. Bump `image.tag` AND the `seed-config` init image. Check the chart version is really in the Helm index
   (`curl -s https://blakeblackshear.github.io/blakeshome-charts/index.yaml`), not only in git: chart 7.9.0 was in git but
   not published on 2026-12-06 and the HelmChart failed with "no 'frigate' chart with version matching".
3. Verify: `curl 127.0.0.1:5000/api/version` and `/api/stats` camera_fps in the pod.

## Two-way talk (Tapo C200)
- Needs, in the Tapo app: **Me -> Tapo Lab -> Third-Party Compatibility ON**. Without it every tapo:// login is 401.
- Working source: `tapo://admin:{FRIGATE_TAPO_HASH}@<cam-ip>` (SHA-256 upper). Also works: the raw password URL-encoded
  with no username. Plain password with `admin:` and MD5 did NOT work. The camera account (RTSP user) never works for tapo://.
- Each main stream in go2rtc: `[rtsp://.../stream1, tapo://admin:{FRIGATE_TAPO_HASH}@ip, "ffmpeg:<cam>#audio=opus",
  "ffmpeg:<cam>#audio=aac"]`. The AAC copy is for the default MSE live view: phones (Safari) can't play the C200's PCMA,
  so without it the speaker button is silent and audio only appears once the mic button switches the view to WebRTC
  (which uses the opus copy). Both ffmpeg copies run only while someone watches. Plus
  `go2rtc.webrtc.candidates: [10.0.0.203:8555, stun:8555]`. The tapo producer connects lazily (only when talk starts).
- Phone: open the HTTPS tailnet URL, camera live view, pick the Main stream, tap the mic. Remote phones reach 10.0.0.203 via the
  tailnet subnet router. Camera internet can be firewalled after setup (local auth uses the cached password); allow NTP.

## Cameras are blocked from the internet (since 2026-12-06)
- EdgeRouter (10.0.0.1, not GitOps): DHCP reservations kids_room .142 / back_door .144; firewall `CAM_BLOCK` on `switch0 in`
  rejects everything from them that leaves 10.0.0.0/24; NAT rules 4010/4011 redirect their DNS (they hard-code 8.8.8.8/8.8.4.4)
  and NTP (time.windows.com, time.cloudflare.com) to the router, which answers both. RTSP, ONVIF, tapo:// talk and WebRTC are
  all LAN, so Frigate is unaffected. Seen before the block: one long-lived TLS link each to TP-Link cloud on AWS us-east-1.
- If a camera misbehaves or needs a firmware update or re-pairing in the Tapo app, it needs internet again: remove it from the
  `CAMERAS` firewall address-group temporarily. Watch for stream drops via Frigate `/api/stats` `ffmpeg_pid` changes (ping is
  useless: the C200 drops pings on Wi-Fi while streaming fine).
- New Tapo camera without the app/cloud: kennedn/tapo-onboarding `tapo_onboard.sh` against the camera's soft AP
  (needs a Wi-Fi capable machine; it sets your own local password, which then works for RTSP and tapo://).

## Test a go2rtc source without restarting (throwaway, gone on restart)
```sh
# in the frigate container; SRC is the URL-encoded source
curl -X PUT "http://127.0.0.1:1984/api/streams?name=tt&src=$SRC"
(timeout 7 curl -s -o /dev/null "http://127.0.0.1:1984/api/stream.mp4?src=tt" &); sleep 5
curl -s "http://127.0.0.1:1984/api/streams?src=tt"   # medias: 'audio, sendonly' = backchannel works; None + log 401 = auth
curl -X DELETE "http://127.0.0.1:1984/api/streams?src=tt"
```
Feed passwords via `kubectl exec -i ... < file` and `read`, never on the command line or in output.

## Editing the live config by script
The image has ruamel (keeps comments): load, change, dump `/config/active-config.yml` (copy it first), then
`curl -X POST 127.0.0.1:5000/api/restart` inside the pod. That restarts Frigate, not the pod.
