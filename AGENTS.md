# Home K8s Cluster

Single-node Talos Linux v1.13.6 cluster with an NVIDIA GPU.

> `AGENTS.md` and `CLAUDE.md` are the SAME file — `CLAUDE.md` is a symlink to `AGENTS.md`. Edit `AGENTS.md`; both toolchains read it.

## Skills: capture what you learn (a living how-to ledger)

**This repo keeps a growing, shared how-to ledger as Agent Skills in `.agents/skills/`.** We do a lot of oddball, hard-won things here. Whenever you (any agent) work out how to do something non-obvious — a multi-step process, a troubleshooting path, a fix you had to fight through, a handy script — **write it down as a skill so the next agent doesn't have to rediscover it.** Treat it as a living notebook: correct and improve existing skills in place as understanding grows, don't just pile on new ones.

Format (the open Agent Skills spec, https://agentskills.io/specification): one folder per skill at `.agents/skills/<name>/SKILL.md`, where `SKILL.md` is YAML frontmatter + a markdown body:

```
---
name: <lowercase-kebab; MUST match the folder name exactly; <= 64 chars>
description: <what it does AND when to use it; one or two sentences; <= 1024 chars>
---
<the how-to: steps, exact commands, gotchas, where things live, how to verify it worked>
```

Optional bundles: helper scripts under `scripts/`, longer docs under `references/`, templates under `assets/`. Keep the body skimmable and action-oriented. Avoid `<`/`>` in the frontmatter (they can be misread as instructions).

Both toolchains discover these: other agents read `.agents/skills/` directly; Claude Code finds them because `.claude/skills` is a symlink to `.agents/skills` (they also become `/`-invocable). That symlink and the `CLAUDE.md -> AGENTS.md` one are the whole reason to keep the canonical copies under `.agents/` and `AGENTS.md`.

**NEVER put anything sensitive in a skill.** No passwords, API keys, tokens, private keys, or secret values of any kind — this repo is PUBLIC on GitHub (see Secrets below), and skills are committed. Instead describe *how* to obtain or rotate a credential and *where* it lives ("read it from the SOPS secret", "mint a scoped API key in the dashboard"), never the value. The bar is the same as the rest of the repo: process, pointers, and troubleshooting — not secrets.

Rule of thumb for when to write one: if you'd have to re-derive it next time, it's a skill. If it's already captured by the code, git history, or a plain fact, it isn't.

## Repo structure

- `flux-system/` - Flux GitOps controllers and sync config
- `prereqs/` - Cluster prerequisites (tailscale-operator, etc.)
- `infra/` - Infrastructure (ingress-nginx, metallb, cert-manager, external-dns, local-path-provisioner, etc.)
- `apps/` - Application workloads (vllm, pihole, jellyfin, etc.)
- `talos/` - Talos machine config patches (not tracked by Flux, contains secrets)
- `_newconfig/` - Generated Talos configs (not tracked by Flux, contains secrets)

Flux reconciles in order: `prereqs` -> `infra` -> `apps`

## Secrets (SOPS + age)

**This repo is PUBLIC on GitHub. No unencrypted secrets ever go in git, period.** Plaintext machine configs that contain cluster CAs / tokens / encryption keys (`controlplane.yaml`, `worker.yaml`, `talosconfig`, etc.) are gitignored. Anything sensitive that does need to live in git must be SOPS-encrypted first.

Secrets are encrypted in-repo with SOPS + age. Flux decrypts automatically.

- Config: `.sops.yaml` in repo root
- Encrypted files use `.enc.yaml` suffix
- Flux decryption configured in `flux-system/apps.yaml` (decryption block referencing `sops-age` secret)
- Age private key: `~/.config/sops/age/keys.txt` (not in repo, must be backed up)

To create an encrypted secret:
```bash
kubectl create secret generic NAME --namespace=default \
  --from-literal=KEY=value \
  --dry-run=client -o yaml \
  | sops encrypt --input-type yaml --output-type yaml /dev/stdin \
  > apps/NAME.enc.yaml
```

After a cluster wipe, recreate the age key:
```bash
kubectl create secret generic sops-age --namespace=flux-system \
  --from-file=age.agekey=$HOME/.config/sops/age/keys.txt
```

## Key conventions

- **All changes must go through GitOps** — edit files in the repo, commit, and let Flux reconcile. Do not patch deployments directly with kubectl.
- Suspended apps are renamed to `.yaml.hold` so Flux ignores them
- Scaled-down deployments use `replicas: 0` in their yaml (e.g. `apps/vllm-tts.yaml`)
- Node IP is DHCP-assigned (currently **10.0.0.194**, verified via `kubectl get nodes -o wide` 2026-10-08 — it moves often, always re-check before using it). If it changes, update the kubeconfig cluster server and the talosctl endpoints. NOTE: `talos/talconfig.yaml` still carries the older `10.0.0.177` in `endpoint`/`ipAddress` (regenerate rather than hand-editing); every talosctl example in this file now uses `$NODE_IP`.
- `enableServiceLinks: false` is required on vLLM pods (K8s service named "vllm" conflicts with vLLM's VLLM_PORT env var)
- GPU workloads need `runtimeClassName: nvidia`
- Node needs label `feature.node.kubernetes.io/pci-10de.present=true` for nvidia-device-plugin DaemonSet
- GPU sidecar containers use `NVIDIA_VISIBLE_DEVICES=all` env var to share the GPU (only the main container holds the `nvidia.com/gpu` resource limit)

## vLLM

- Main deployment: `apps/vllm.yaml` — Qwen3.6-27B (coding), parked. (The Granite Speech STT sidecar and the standalone `granite-stt` were removed 2026-10-16; local ASR is deferred to woodduck, #155.)
- TTS: `apps/qwen3-tts.yaml` — Qwen3-TTS 1.7B Base + VoiceDesign on vLLM-Omni (#156); legacy `apps/vllm-tts.yaml.hold` parked
- CPU TTS: `apps/phonon-tts.yaml` — Gradium Phonon 31m-en (Apache-2.0) on dave-droid, Collective `phonon-31m`, Open WebUI's voice (#160; phonon-tts skill)
- Fabro (agent workflow server, #161): UNINSTALLED 2026-11-03 (`apps/fabro.yaml.hold` + `apps/fabro-secrets.enc.yaml.hold`; namespace and run-history PVC pruned). Was tailnet-only `fabro.beluga-wyvern.ts.net`, dev-token auth, Collective model, local executor only (fabro skill)
- Hermes Agent (#162): `apps/hermes-agent.yaml` on dave-droid, `hermes.beluga-wyvern.ts.net` with tsidp OIDC login, Collective model (hermes-agent skill)
- Kiwix offline library (#164): `apps/kiwix/` — kiwix-serve on the HDD PVC `kiwix-library` (talos-210-73x), tailnet-only `kiwix.beluga-wyvern.ts.net`; `kiwix-mcp` broker for Hermes (catalog search, approved ZIM downloads, full-text search) (kiwix-library skill)
- Youtarr (#166): `apps/youtarr.yaml` + `apps/youtarr-mcp/` — YouTube channel/playlist downloader into the Jellyfin media PVC `jellyfin-media-hdd` at `/media/youtarr` (talos-210-73x), MariaDB native sidecar, tailnet-only `youtarr.beluga-wyvern.ts.net`; `youtarr-mcp` adapter on dave-droid for Hermes (youtarr skill). Replaces the retired `youtube-media-capture` CronJob (`.yaml.hold`)
- MiniCPM-o 5.5 full-duplex audio + video + FC (#201/#203): **SGLang-Omni GPTQ live since 2026-12-30** (`apps/minicpm-o-sglang.yaml`, PR #7171, 4 concurrent sessions, 126K shared FP8 KV pool beside NemoChonk on RTX PRO 6000, `:8066` ModelBest-compatible bridge with additive per-session `voice`: `default`/`hayley`/`little-my-90s`/`hayley-long`). Collective `minicpm-o-5-5` (`concurrency: 4`) and UI (`minicpm-o.beluga-wyvern.ts.net`) cut over with zero client payload changes. `apps/minicpm-o.yaml` (llama.cpp-omni) parked at `replicas: 0` for rollback (`minicpm-o-models` PVC still mounted read-only for `/legacy-models/voices`). Skill: minicpm-o-duplex.
- LFM3-Omni-2B realtime voice (#167): `apps/lfm3-omni.yaml` — llama.cpp b12030 Vulkan on dave-droid's GTX 1070 beside qwen3-asr (~4.9 GiB of 8 GiB together), Collective `lfm3-omni-2b` on the `/v1/realtime` WebSocket door only (lfm3-omni skill)
- Valen-Decision-1.5-9B + AmphionLive-VoiceControl-9B (#196, for hello-computer) share the laptop RTX 5090: Valen online FP8 on vLLM
  0.33 + the official plugin (`apps/valen-decision.yaml`, Collective `valen-decision-1-5-9b`, `/v1/systemone`) and AmphionLive NF4 with
  a same-pod `/v1/realtime` adapter (`apps/amphionlive-voice-control.yaml`, Collective `amphionlive-voicecontrol-9b`). Muse Glimmer moved
  to bigly R9700 card 0 on Radiance (`apps/muse-glimmer-radiance.yaml`). Skills: valen-decision, amphionlive-voice.
  2026-12-26 (#197): AmphionLive PARKED; **Spero-1 TTS** fast BF16 took its slot beside Valen (`apps/spero-tts.yaml`, Collective
  `spero-1`, `/v1/audio/speech`, voices spero-f1/spero-m1, one synthesis at a time). Skill: spero-tts.
  2026-12-26 (#199): Spero PARKED; **Caesura 0.6B v1.3** took its slot (`apps/caesura-tts.yaml`, Collective `caesura-0-6b`,
  23 voices, emotion/level/seed controls, enforced 10 GiB HAMi slice). Skill: caesura-tts.
  2027-01-01 (#205): Valen + Caesura PARKED; **SkyCUA-27B NVFP4** took the full laptop RTX 5090 (`apps/skycua.yaml`,
  `svc/skycua:8000` SkyCUA V1 `/v1/cua/act`, `Inferact/Qwen3.8-27B-NVFP4` unsmoothed backbone + FP32 `Accio-Lab/SkyCUA-27B/policy/`,
  `ghcr.io/dbirks/skycua:cuda130-nvfp4-v1`). Skill: skycua.
- **Emergency direct doors** (engine without the Collective — LAN `http://10.0.0.204:8001/v1`, tailnet
  `https://pennyroyal.beluga-wyvern.ts.net/v1`, served model id `pennyroyal`, no auth):
  `apps/pennyroyal-emergency-access.yaml`; pi providers `home-lan` / `home-tailnet`. pennyroyal-flashnext skill.
- Endpoints: `vllm.hoam.lan` (LLM). `speech.hoam.lan` is gone with granite-stt. TTS: `qwen3-tts-base` / `qwen3-tts-voicedesign` ClusterIP Services (apps/qwen3-tts.yaml, #156).
- Qwen3.6-27B is a hybrid model (DeltaNet+Attention) — TurboQuant KV cache is NOT compatible, use fp8_e4m3
- NVFP4 quantization leverages Blackwell FP4 tensor cores for native 4-bit compute

## Serving stack (retired 2026-10-10)

The old KServe / Envoy / KEDA stack that served the public coworker endpoint `llm.birks.dev`
(six-model catalog, scale-to-zero, Cloudflare Tunnel, Entra-OIDC API-key portal) has been
**fully torn down** — the endpoint, portal, keys, gateway control planes, KEDA, and the Gateway
API CRDs are all gone. History: issues #95, #105, #135, #144 and git history.

What serves models today:

- **Current (2026-12-19):** RTX PRO 6000 = **NemoChonk Nano** on Basalt 0.9.0 (`apps/nemochonk-nano-basalt.yaml`, Collective
  `mistral-5-nano-95b-a7b`, 1M context, #194; DeepSeek V4.1 Flash `apps/deepseek41-1214-basalt.yaml` parked in the same swap).
  Laptop RTX 5090 = **Muse Glimmer 1.5** on Meta's muse-inference (`apps/muse-glimmer.yaml`, Collective `muse-glimmer-1-5-30b`, pooled with Justin's;
  Qwen4 vLLM parked there). Skills: nemochonk-nano-basalt, muse-glimmer. The list below is older history.
- **Pennyroyal (SGLang fork) serving Qwen3.8-Flash-Next NVFP4** (`apps/pennyroyal-flashnext.yaml`) is the primary
  engine again since 2026-11-05: Collective model `qwen3-8-flash-next` (prod 8 / dev 2 over SGLang's effective 4
  running = 24 mamba slots // 5), context 524,288, FP8 KV, ~1M-token pool, HiCache 10 GB host tier, vision.
  Whole card. Operate it via the pennyroyal-flashnext skill.
- **Ripple-65B Preview NVFP4 on stock SGLang 0.5.19** (`apps/ripple-65b-sglang.yaml`, #168) is PARKED at
  `replicas: 0` since 2026-11-05 (was primary 2026-11-04..11-05). Last config: fp8_e4m3 KV (756K full-attention
  tokens, passed the BF16 quality A/B incl. needles at 119K), context 131072, max-running-requests 12, Collective
  8 / 2 (blocks commented as PARKED). Weights on HDD `ripple-65b-models-hdd` (~12-14 min cold load) plus an NVMe
  copy `ripple-65b-models-ssd` (apps/ripple-65b-models-ssd.yaml) to switch the volume to. ripple-65b-sglang skill.
- **Qwen3.8-27B on stock vLLM** (`apps/qwen38-27b-vllm.yaml`, `nvidia/Qwen3.8-27B-NVFP4`, vLLM
  v0.32.0, no patches) is PARKED at `replicas: 0` since 2026-11-04 (was primary 2026-11-02..11-04): model
  `qwen3-8-27b`, context 262,144, MTP 3, NVFP4 KV (~2.97M-token pool), prefix caching, vision, reasoning
  default medium. It holds the WHOLE card (HAMi 97800 MiB), so CLEF and both Qwen3-TTS stay at 0.
  Collective prod concurrency 24 / dev 4 over vLLM max-num-seqs 32 (backend blocks commented as PARKED).
  Operate it via the qwen38-27b-vllm skill.
- **LLM Collective contributor** (`apps/llm-collective-contributor*.yaml`) is the consumer and it
  talks to engines DIRECTLY over the cluster Service (e.g.
  `http://qwen38-27b.default.svc.cluster.local:8000`). This direct pattern is the only
  wiring; there is no in-cluster gateway.
- **Parked engines** (qwen38-27b, flint = vLLM with our patches, ninfer = our fork, pennyroyal = whole-card
  Flash-Next) keep Deployment+Service manifests with revival notes in their headers (direct Service +
  Collective backend, or a tailscale Ingress). KEDA is gone, so a revived engine is always-on at
  `replicas: 1`.
- **Co-residence limit still applies**: the binding constraint is **host RAM (~94 GiB on talos-210-73x since the upgrade; no swap), NOT
  the 96GB VRAM**; scale one engine to 0 before rolling out another (see the ninfer-serving-memory
  and pennyroyal-flashnext skills).
- Do NOT reintroduce KEDA / Envoy Gateway / KServe LLMISVC assumptions into manifests or
  monitoring: those CRDs are removed and the KServe-engine/EPP/`envoy-gw` scrape jobs are deleted.


## Talos

- Schematic uses `nvidia-open-gpu-kernel-modules` + `nvidia-container-toolkit` (the open modules are required for Blackwell GPUs) — see `talos/talos-nvidia-schematic.yaml`
- Schematic ID: **read it from the live node, don't trust docs.** `kubectl get node -o jsonpath='{.metadata.annotations.extensions\.talos\.dev/schematic}'` (observed `40b13a8d4f3202c7d7c95f0cc0fa5cecea2d480ea9f1f1dd3122395cd68f6e9d`, 2026-10-10; the `extensions.talos.dev/*` node LABELS list the installed extension versions, which is how you confirm the driver is really in the image)
- Talos config (node IP is DHCP — always re-read it):
  `NODE_IP=$(kubectl get node -o jsonpath='{.items[0].status.addresses[?(@.type=="InternalIP")].address}'); talosctl --talosconfig _newconfig/talosconfig -e "$NODE_IP" -n "$NODE_IP" <cmd>`
- Kubeconfig context: `admin@home`
- No shell on the node: use the talos-hardware-inventory skill for PCI/DMI/module/disk questions (`talosctl list`/`read`/`mounts` do everything `lspci`/`lsblk`/`df` would)


## GPUs — one real slot, and what a second card would need

Hardware facts (measured 2026-10-10; re-verify with the talos-hardware-inventory skill):

- **Board: Gigabyte B550 EAGLE WIFI6** (AM4, BIOS F2). Expansion: **1× PCIEX16 wired to the CPU (PCIe 4.0 x16)** — the RTX PRO 6000 Blackwell WS lives there, negotiated `16.0 GT/s x16` — plus **4 full-length slots that run at PCIe 3.0 ×1 only**, and 2 M.2 (`M2A_CPU` Gen4 x4 = the boot NVMe; `M2B_SB` off the chipset).
- **Thunderbolt / USB4 eGPU: not possible on this box** — the board has no TB/USB4 controller (no `/sys/bus/thunderbolt`). Correction 2026-11-20: Talos itself is fine for TB eGPUs elsewhere — `pciehp` is built in (bool options never show in `modules.builtin`; `/sys/module/pciehp` exists on the node) and the `thunderbolt` driver ships as the official `siderolabs/thunderbolt` extension, not in the base image. A laptop + TB eGPU node is drafted in `talos/egpu-laptop-schematic.yaml` + `talos/patches/egpu-laptop-worker.yaml`. Plug eGPUs in cold (hot-plug is unreliable with the NVIDIA driver).
- A second in-board card must ride a **chipset ×1 Gen3 (~1 GB/s, shared with the NIC + SATA HDD via the DMI)** or an M.2→adapter (Gen3 x4 through the same DMI). Fine for VRAM-resident decode; bad for anything that streams (sleep/wake weight reload, KV migration, PLE/NVMe-style offload, big media uploads).
- **Driver is already fine for consumer Blackwell:** 580.167.08 (open) covers GB202 / GeForce RTX 5090 (`10de:2b85`) — r580 spans Maxwell→Blackwell and Blackwell *requires* the open driver, which this schematic already has. **No schematic rebuild needed.** The NFD label `feature.node.kubernetes.io/pci-10de.present=true` matches the HAMi plugin and the GPU DaemonSets, so a new card is adopted automatically on next boot.
- BIOS: enable **Above-4G Decoding + ReBAR** before adding a second large-BAR GPU.
- `NVreg_DynamicPowerManagement=0x00` (from `talos/patches/nvidia-module-options.yaml`) is a **global module option** — it covers every card, but verify per boot: `talosctl … read /proc/driver/nvidia/params | grep DynamicPowerManagement` → `0`.
- Power/thermals: the PRO 6000 is capped at 300 W (see below); a 575 W-class second card plus GB202 transient spikes means PSU/airflow/ slot-spacing must be checked physically — not observable from software.

Code prep that a second GPU depends on (all in repo, exercised by the skills' test scripts):
`gpu-power-limit` resolves limits **per GPU** (`GPU_POWER_MAP`) — a bare `nvidia-smi -pl` used to clamp *every* card to the PRO 6000's crash-mitigation value; the duplicate `nvidia-power-cap` DaemonSet is retired (`.yaml.hold`) because two writers of one register is a documented failure mode; the workstation wedge-watchdog detects a **per-UUID** disappearance (a `capacity==0`-only trigger stops working the moment a second card exists); HAMi defaults to `gpuSchedulerPolicy: binpack` with pod-level pinning via `nvidia.com/use-gputype` / `use-gpuuuid` (substring matching: `"RTX"` matches BOTH cards). Skills: **gpu-power-management**, **gpu-wedge-recovery**, **hami-gpu-accounting**, **talos-hardware-inventory**.

## GPU crash recovery (FULLCHIP_RESET wedge) — the one command to remember

The RTX PRO 6000 Blackwell GSP firmware periodically crashes (Xid 79/154, NVIDIA bug 6426268, issue #46). The bad outcome is a **FULLCHIP_RESET wedge**: the GPU falls off the bus, the node keeps its K8s API up but advertises `nvidia.com/gpu: 0`, `hami-device-plugin` goes RunContainerError, and every GPU pod (ninfer, qwen38, etc.) lands in `ContainerStatusUnknown`. dmesg is a wall of `NV_ERR_GPU_IN_FULLCHIP_RESET` assertions.

**A warm `talosctl reboot` does NOT clear this** (the card won't re-enumerate: `load nvidia failed: no such device`). The ONLY fix is a BMC/IPMI power-cycle:

```bash
# node IP is DHCP (no reservation yet) — discover it, then power-cycle:
NODE_IP=$(kubectl get node talos-210-73x -o jsonpath='{.status.addresses[?(@.type=="InternalIP")].address}')
talosctl --talosconfig _newconfig/talosconfig -e "$NODE_IP" -n "$NODE_IP" reboot --mode powercycle
```

The `--mode powercycle` is the key part: it escalates to the BMC to actually cut and restore power. The node comes back in ~2-3 min, the GPU re-enumerates (`nvidia.com/gpu: 10`), and ninfer/qwen38 pods recover on their own. Clean up any leftover dead pods with `kubectl delete pods --field-selector=status.phase=Failed -A`.

**Auto-recovery is installed** as a user systemd timer on David's workstation (NOT in-cluster): `~/.local/share/home-k8s-auto/gpu-wedge-watchdog.sh`, fired every 2 min by `gpu-wedge-watchdog.timer`. It power-cycles ONLY on a confirmed, persistent wedge — dmesg `GPU_IN_FULLCHIP_RESET` (mandatory) AND an unserviceable device (node advertises `nvidia.com/gpu: 0`, *or* `hami-device-plugin` unhealthy, *or* an expected **GPU UUID** has vanished from the bus — that third signal is what keeps recovery working once the node has more than one card), held ≥120s, with a 30-min cooldown. Logs: `~/.local/share/home-k8s-auto/gpu-wedge-watchdog.log`. Check it with `systemctl --user list-timers gpu-wedge-watchdog.timer`; `--status` / `--learn` / `--check` on the script itself. Canonical tracked copy + tests: the **gpu-wedge-recovery** skill. **After any intentional hardware change run `gpu-wedge-watchdog.sh --learn`** so the expected-UUID list matches reality.

**First, though, CHECK THE POWER CAP.** A recurring ~fixed-interval crash storm (every ~18 min) was caused by the `gpu-power-limit` DaemonSet re-asserting 600W and overriding the 400W `nvidia-power-cap`. It is now **300W** (`apps/gpu-power-limit.yaml` `TARGET_WATTS: "300"`): 400 → 350 (2026-10-17, four co-resident models) → 300 (2026-10-22, two resets ~4 h apart under vLLM Flint). Do NOT raise it; if resets continue at 300W, cut co-resident GPU processes next.

## Networking

- DNS: Pi-hole at 10.0.0.202 (MetalLB LoadBalancer)
- external-dns watches Ingresses and creates DNS records in Pi-hole (v6 API)
- Ingress classes: `private` (internal), `public` (external)
- Tailscale subnet router advertises 10.0.0.0/24 for remote access
- Domain: `*.hoam.lan`

## Pitfalls learned the hard way

- **Editing a Job's template freezes ALL of `apps`.** Job specs are immutable, so Flux's dry-run fails on the whole
  Kustomization ("spec.template: Invalid value ... field is immutable") and nothing else in `apps` reconciles. Push the
  change, wait until `gitrepository/flux-system` shows the new revision, THEN `kubectl delete job <name>` and annotate
  `kustomization/apps`. Deleting first lets Flux recreate the old template (seen 2026-12-23).
- **Changing anything under `prereqs/` can silently freeze the whole repo.** The HAMi chart requires one `hami-scheduler` pod per hostname and the Deployment uses the API-default RollingUpdate, so on this one-node cluster the surge pod can never be placed: the HelmRelease times out at 5 min, Flux rolls your change back, the `prereqs` Kustomization stays unhealthy, and `infra`/`apps` are blocked behind it via `dependsOn` — nothing reconciles. Live fix: `hami-scheduler` strategy is `Recreate` (out-of-band, because this cluster's `helmreleases` v2 CRD has no `spec.postRender`). Assert/diagnose with `.agents/skills/hami-gpu-accounting/scripts/hami-rollout-guard.sh --check|--enforce|--post|--unstick`.
- `talosctl upgrade` defaults to `--drain=true` and hangs forever if a pod is stuck Terminating; on the laptop node use
  `--drain=false --wait=false` (run in the background; the node pulls the installer image slowly).
- A bare `kubectl get node -o jsonpath='{.status...}'` returns **nothing**: it's a List. Use `{.items[0]...}` or name the node.

- NVFP4 on SM120 (Blackwell): dense models always work. MoE was broken but is now LARGELY FIXED (mid-2026) — **W4A4** NVFP4 MoE serves natively via FlashInfer b12x/CUTLASS on SM120 (vLLM PR #40082 merged 2026-05, flashinfer ≥0.6.13), needs a recent vLLM (~v0.24+) and may need `VLLM_USE_FLASHINFER_MOE_FP4` until auto-select (vLLM PR #47577) merges. Caveat: weight-only **W4A16**-NVFP4 MoE exports still fall back to Marlin (#47749) — export W4A4 for MoE. AutoRound can produce MoE-NVFP4 today.
- TurboQuant KV cache does NOT work with hybrid attention+Mamba/DeltaNet models (like Qwen3.6)
- FP8 e4m3 KV cache works; e5m2 does NOT (incompatible with compressed-tensors)
- `/var/mnt` is read-only on Talos — use `/var/lib/local-path-provisioner` for local storage
- HelmRepository and OCIRepository must use API v1 (not v1beta2) with Flux v2.8+
- Qwen3.6-27B (77.2% SWE-bench Verified) outperforms much larger models including Qwen3-Coder-Next 80B on coding benchmarks
