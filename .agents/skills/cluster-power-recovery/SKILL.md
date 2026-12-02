---
name: cluster-power-recovery
description: Bring the home cluster back after a power failure, blip or hardware swap (all nodes rebooted, or only some). A checklist of the failure modes seen on 2026-12-01/02 - stale flannel on a node that did not reboot, GPU pods rejected or bound to the wrong scheduler, dave-droid's Talos API waiting on the control plane, crash-looping pods that need a nudge - with the exact commands. Use after any outage, reboot or RAM/GPU change.
---

# Recovering the cluster after a power event

Nodes (re-check IPs, DHCP): main `talos-210-73x` 10.0.0.194 (control plane, PRO 6000),
`dave-droid` 10.0.0.195 (GTX 1070), laptop `talos-8me-tcy` 10.0.0.103 (RTX 5090, often on battery so it
does NOT reboot), `bigly` 10.0.0.43 (2x R9700). Always `kubectl --context admin@home`.

## 0. Are the boxes on the network?

The Kubernetes API lives only on the main node: while it is down, `kubectl` fails with
`no route to host` and you can only probe from the LAN.

```bash
for ip in 10.0.0.194 10.0.0.195 10.0.0.103 10.0.0.43; do
  p=$(ping -c1 -W1 $ip >/dev/null && echo ping || echo NO-ping)
  a=$(timeout 1 bash -c "</dev/tcp/$ip/50000" 2>/dev/null && echo apid || echo no-apid)
  echo "$ip $p $a"; done
# moved IP? sweep the LAN for Talos API ports (no nmap on the workstation):
for i in $(seq 1 254); do (timeout 1 bash -c "</dev/tcp/10.0.0.$i/50000" 2>/dev/null && echo 10.0.0.$i) & done; wait
```

- **Main node not pinging** = still in POST/BIOS. After a RAM change the B550 board trains memory for
  several minutes (black screen); look at the DRAM debug LED. Its NIC MAC is `30:56:0f:25:2d:0b`
  (`ip neigh | grep -i 30:56:0f` after a ping sweep tells you if it got another IP).
- **Worker pings and its kubelet port 10250 is open but apid (50000) is refused**: normal while the
  control plane is down - worker apid needs a cert from trustd on the control plane. It opens on its
  own once the main node is back. Not a fault.
- dave-droid has no BMC; a hung boot needs a hand at the box.

## 1. Once the API answers

```bash
K="kubectl --context admin@home"
$K get nodes -o custom-columns=N:.metadata.name,R:'.status.conditions[?(@.type=="Ready")].status',MEM:.status.capacity.memory,NV:'.status.capacity.nvidia\.com/gpu',AMD:'.status.capacity.amd\.com/gpu'
$K get kustomizations -A; $K get helmreleases -A | grep -v True
$K get pods -A --no-headers | grep -Ev "Running|Completed"
```

Gotcha: right after a reboot a node can still show `Ready` from before. Check pod ages/restarts, or
`talosctl ... read /proc/uptime` for each node, before saying "nothing rebooted".

## 2. Cross-node pod networking (the one that bites silently)

Symptom: pods look Running and Ready, but the LLM Collective contributors (they run on the laptop)
log `disconnected; retrying ... lookup llm-collective... on 10.96.0.10:53: i/o timeout`, and backends on
other nodes show unhealthy. Cause: flannel on a node that did NOT reboot lost its API watch
(`Failed to watch ... https://127.0.0.1:7445/api/v1/nodes ... EOF` - KubePrism) while the control plane
was down, so it never learned the rebooted nodes' new VTEP MACs. Fix = delete that node's flannel pod.

```bash
# test from a given node (restricted PSA warning is harmless):
$K run nt-$RANDOM --rm -i --restart=Never --quiet --image=curlimages/curl:8.11.1 \
  --overrides='{"spec":{"nodeSelector":{"kubernetes.io/hostname":"talos-8me-tcy"}}}' --command -- sh -c \
  'sleep 2; for u in qwen3-asr-crisp:8080 phonon-tts:8880 pennyroyal-flashnext:8001 qwen38-27b-radiance:8000; do
     curl -s -m8 -o /dev/null -w "$u %{http_code}\n" http://$u.default.svc.cluster.local/health; done'
# all 000 => check flannel logs on that node, then:
$K -n kube-system logs <kube-flannel-pod-on-that-node> --since=60m | grep -i "failed to watch" | tail -3
$K -n kube-system delete pod <kube-flannel-pod-on-that-node>
```

Run the probe right after the control plane returns, and again ~30 min later: the first check
can pass and the watch can break afterwards.

## 3. GPU pods

- **`UnexpectedAdmissionError` / "Allocate failed due to no healthy devices"**: the kubelet started
  pods before the device plugin registered the GPU (NVIDIA via HAMi, AMD via amd-gpu-device-plugin).
  The ReplicaSet makes a replacement; delete the corpses:
  `$K get pods --no-headers | awk '$3=="UnexpectedAdmissionError"||$3=="Unknown"{print $1}' | xargs -r $K delete pod --force --grace-period=0`
- **Pending with `schedulerName: default-scheduler`** ("Insufficient nvidia.com/gpumem"): created
  while hami-scheduler was down, so the webhook did not rewrite it. Delete the pod; the new one gets
  `hami-scheduler`.
  `$K get pod -l app=<x> -o jsonpath='{range .items[*]}{.metadata.name} {.spec.schedulerName}{"\n"}{end}'`
- **Pending "node X has been locked within 5m0s"**: HAMi's per-node lock from a pod you just
  deleted. Wait 5 minutes; it schedules itself.
- `nvidia.com/gpu: 0` for a minute after boot is normal; it only means a wedge if it persists AND
  dmesg has `GPU_IN_FULLCHIP_RESET` (gpu-wedge-recovery skill). `XID 541` from `r8169` in dmesg is the
  NIC chip ID, not a GPU Xid.
- Pennyroyal cold-loads in ~8 min; startup-probe "connection refused" until then is expected.

## 4. Things that recover by themselves (give them a few minutes)

- `metallb-speaker` CrashLoopBackOff: it hit the API before it was up.
- `external-dns` CrashLoopBackOff: Pi-hole web API not up yet.
- Model download / prepull Jobs re-run their pods; harmless.
- Anything still crash-looping after the network is fixed (e.g. kiwix-mcp): delete the pod once.

## 5. Clean up and verify

```bash
$K delete pods -A --field-selector=status.phase=Failed
$K logs deploy/llm-collective-contributor --since=5m | grep -E "connected to gateway|backend health"
$K logs deploy/llm-collective-contributor-dev --since=5m | grep -E "connected to gateway|backend health"
systemctl --user list-timers gpu-wedge-watchdog.timer   # workstation-side watchdog
```

After a RAM or card change, update the hardware numbers in AGENTS.md and the affected skills
(memory requests on the main node are sized against its RAM; see pennyroyal-flashnext), and run
`gpu-wedge-watchdog.sh --learn` if a GPU moved.
