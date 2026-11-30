---
name: video-studio
description: Operate the Animation Studio app (apps/video-studio, private repo dbirks/video-studio) at video-studio.beluga-wyvern.ts.net. Use when deploying a new build, rotating its secrets or tsidp client, wiring real image/video endpoints, checking its pods, or backing it up.
---

# Animation Studio (video-studio)

- Manifests: `apps/video-studio/` — `video-studio` Deployment (containers `api` + `worker`, one data PVC,
  Recreate), `video-studio-postgres`, ConfigMap `video-studio-config`, SOPS secret `video-studio-secrets`,
  tailscale Ingress `video-studio-ts`. Pinned to `talos-210-73x` because the local-path PVCs live there.
- Image: `ghcr.io/dbirks/video-studio:main`, built by the app repo's `.github/workflows/image.yml` on every
  push to main. Flux image automation (`video-studio-image-automation.yaml`) bumps the digest within ~5 min.
  Force it: annotate `imagerepository/video-studio` in flux-system with `reconcile.fluxcd.io/requestedAt`.
- Login: tsidp client `video-studio` (ID in the ConfigMap, secret in the SOPS file), callback
  `/api/auth/callback`. The FIRST user to log in became owner (dbirks, 2026-11-30); others need an owner invite.
  Rotating the client: re-register via the tsidp-oidc-client skill, then re-encrypt the secret.
- Secret keys: `POSTGRES_PASSWORD`, `STUDIO_DATABASE_URL` (embeds the same password), `STUDIO_SESSION_SECRET`,
  `STUDIO_OIDC_CLIENT_SECRET`, `LLMC_API_KEY` (LLM Collective). Edit with `sops apps/video-studio/video-studio-secrets.enc.yaml`.
- Providers (text/vision/ASR/TTS on the Collective; image/video are labelled MOCKS) are stored in Postgres and
  edited in the app under Providers, not in manifests. To wire a real vLLM-Omni image/video server, give it a
  cluster Service and set that URL as the provider base_url in the app.

## Checks

```bash
kubectl get pods -l 'app in (video-studio,video-studio-postgres)'
kubectl logs deploy/video-studio -c migrate   # alembic upgrade on every start
kubectl logs deploy/video-studio -c worker --tail=50
curl -fsS https://video-studio.beluga-wyvern.ts.net/api/health
```

## Backup

The data PVC holds one bare Git repo (+ LFS media) per series: the creative source of truth. local-path is not
a backup. `studio backup` (in the image) writes a db dump + series tarball; see the app repo's docs/OPERATIONS.md.
