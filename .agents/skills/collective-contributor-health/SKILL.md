---
name: collective-contributor-health
description: Diagnose "model ... is not currently available" (HTTP 404) from the LLM Collective for our models while the engines are healthy - the half-open contributor tunnel, how to prove it from the gateway side, and the one-pod restart that fixes it. Use when pi workers, Open WebUI or Hermes suddenly lose david-birks models.
---

# LLM Collective: our models vanish while everything looks healthy

## Symptom
- Clients get `404 {"message":"model \"david-birks/qwen3-8-flash-next\" is not currently available"}`
  (pi-orch shows it in `~/.cache/pi-orch/<repo>/logs/<slug>.retries`, one try every 3 min, and the worker never starts).
- Yet the engine pod is Running/healthy, and `deploy/llm-collective-contributor` logs `connected to gateway ... models=N`
  with no errors after it.

## Prove it is the tunnel, not the engine
1. Gateway side: list models with the Collective key (env `LLMC_API_KEY`, never print it):
   `GET https://llm-collective.e-gineering.com/v1/models`. If no `david-birks/*` ids appear, the gateway has dropped us.
2. Contributor side: `kubectl --context admin@home -n default exec deploy/llm-collective-contributor -- wget -qO- 127.0.0.1:9091/metrics | grep tunnel`
   Seen 2026-12-05: `collective_contributor_tunnel_connected 1` and `reconnects_total 0` while the gateway listed none of our
   models for ~1 h+ = a half-open tunnel. The contributor's own health gauge does NOT catch it.

## Fix
Delete the contributor pod (the Deployment recreates it; no manifest change, engines untouched):
`kubectl --context admin@home -n default delete pod -l app.kubernetes.io/name=llm-collective-contributor` (or by pod name),
then re-list `/v1/models` and send a 5-token chat to `david-birks/<model>`. Do the same for `-dev` if the dev gateway is affected.

## Notes
- Both contributors had restarted together ~1.5 h before the outage was noticed; the drop happened later without any log line.
- If it recurs, a liveness probe that checks the gateway's model list (or an upstream contributor fix for tunnel
  keepalive) is the durable answer; for now it is a manual restart.

## Editing the contributor config: one bad backend takes the whole contributor down
The contributor validates its whole config at start and exits on the first error, and the Deployment rollout then
leaves NO healthy pod (seen 2026-12-26: both prod and dev down ~2 min). Rules it enforces:
- `alias` must be lowercase letters, digits and hyphens, 1-63 chars, no leading/trailing hyphen. **No dots**:
  `caesura-0.6b` is rejected, use `caesura-0-6b` (like `qwen3-asr-1-7b`). The backend `model:` field may keep the
  engine's own id with dots.
After pushing a contributor change, watch `kubectl get pods | grep collective-contrib` until both are `1/1 Running`,
and `kubectl logs <new pod>` shows the config error in one line if not.
