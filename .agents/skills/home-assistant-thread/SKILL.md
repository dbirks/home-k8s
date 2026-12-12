---
name: home-assistant-thread
description: Operate Home Assistant Container with matter.js server and our own OpenThread Border Router (OTBR) on the SONOFF Dongle Plus MG24 (apps/home-assistant, issue 185) - flashing the radio in-cluster, the Talos IPv6 sysctls, forming and checking the Thread network with ot-ctl, wiring the HA integrations, and the scheduling traps on the main node. Use when touching apps/home-assistant, reflashing the dongle, debugging Thread or Matter devices, or adding IKEA KAJPLATS bulbs and BILRESA remotes.
---
# Home Assistant + Matter + Thread (issue 185)

URL: https://home-assistant.beluga-wyvern.ts.net (tailscale operator Ingress). Everything runs hostNetwork on the
main node talos-210-73x: `home-assistant` (:8123), `matter-server` (matter.js, ws :5580), `otbr` (REST :8081 on
loopback only). The radio is exposed by infra/generic-device-plugin.yaml as `devic.es/thread-radio` (count 1, at
/dev/ttyUSB0 in the pod). Apple TV A2737 has no Thread radio, so OTBR is the only border router.

## Radio firmware
- Factory firmware is Zigbee EZSP (7.4.5.0). OTBR needs OpenThread RCP. Flashed 2026-12-12 to
  `sonoff_dongle-pmg24_openthread_rcp_2.7.2.0_GitHub-fb0446f53_460800_sw_flow.gbl` (Nerivec build in SONOFF's
  firmware repo): 460800 baud, NO host RTS/CTS (`uart-flow-control` must stay off, HA addons issue 4776).
- In-cluster flash, no unplugging: the Job is in git history (commit "thread-radio-flash2"); it uses
  universal-silabs-flasher 1.3.0 with `--bootloader-reset rts_dtr`, checks the GBL sha256, and probes before/after.
  Re-probe any time with the commented Job in apps/home-assistant/thread-radio-probe.yaml.
- Scale `otbr` to 0 first (the radio resource count is 1). Rollback to Zigbee = same Job with the zigbee_ncp GBL.
- Remove a one-shot Job from git once it succeeded: Flux re-creates it otherwise (and do not set a TTL for the
  same reason).

## Main-node scheduling trap
Pennyroyal holds a Guaranteed 76Gi request, so the node's memory REQUESTS sit at ~99.98% (about 20 MiB free) while
real free RAM is ~14 GiB. Give small pods tiny requests (16Mi) and a real limit; a 128Mi request stays Pending
with "Insufficient memory". Check with `kubectl describe node talos-210-73x | grep -A6 Allocated`.

## Host sysctls (Talos)
`talos/patches/thread-border-router-sysctls.yaml` (main node only, applied live with
`talosctl ... patch mc --patch @...`, no reboot, mirrored in talconfig.yaml): all.forwarding=1, ip_forward=1,
enp5s0 accept_ra=2 and accept_ra_rt_info_max_plen=64. The otbr init container only ASSERTS them.
Talos has no legacy ip6_tables; the image's ip6tables is the nf_tables backend and works. Keep OTBR_NFTABLES unset.

## Thread network
Formed 2026-12-12 with ot-ctl (dataset lives on the otbr-data PVC, never in git):
```bash
kubectl --context admin@home exec deploy/otbr -c otbr -- ot-ctl state            # leader
kubectl --context admin@home exec deploy/otbr -c otbr -- ot-ctl dataset active    # channel 25, name home-k8s (contains the network key: do not paste it anywhere)
```
The LAN had no IPv6; OTBR advertises its own ULA on-link prefix (fd01:.../64) on enp5s0, so no router change is
needed. Check: `talosctl ... get routes | grep -E 'wpan0|fd'`. The otbr image has no curl; test the REST API from
the HA pod with python (`urllib.request.urlopen('http://127.0.0.1:8081/node/state')`).

## HA side (UI)
Onboard (owner account) first. Then integrations: OpenThread Border Router `http://127.0.0.1:8081`, Thread ->
preferred network home-k8s, Matter `ws://localhost:5580/ws`. Phone: HA Companion app, send Thread credentials to the
phone, then Matter -> Add device. User-facing checklist: issue 191.

## IKEA devices (research 2026-12-12)
- KAJPLATS reset: mains off/on 6x quickly, ending on. BILRESA reset: hold the battery-compartment button ~10 s.
- Resetting removes the bulb-remote direct pairing (that is Zigbee Touchlink, not Matter). BILRESA has no Matter
  Binding cluster: in HA the remote is event entities only, so lights follow it only via HA automations.
- Scroll rotation arrives as multi_press_N after the wheel stops and HA drops N above 8 (core issue 159035).
- After border-router or topology changes, Thread nodes can stay unavailable until
  `kubectl rollout restart deploy/matter-server` (core issue 192808).
