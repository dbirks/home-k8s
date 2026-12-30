# MiniCPM-o 5.5 React playground (#203): the official MiniCPM-o-Demo o5.5 app/ (React/Vite UI + the Python
# gallery/scene service that hosts FC scene presets and tool routes), served by the upstream `vite preview`
# server so its same-origin /v1/ + /e/ WebSocket proxy and app-side routes keep working. CPU only.
# Built by .github/workflows/build-minicpm-o-ui.yaml; deployed by apps/minicpm-o-ui.yaml.
FROM node:24-bookworm-slim
ARG DEMO_REV
ENV PLAYWRIGHT_SKIP_BROWSER_DOWNLOAD=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
RUN apt-get update && apt-get install -y --no-install-recommends git ca-certificates python3 tini \
 && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

RUN git clone -b o5.5 https://github.com/OpenBMB/MiniCPM-o-Demo.git /demo && cd /demo && git checkout "${DEMO_REV}" \
 && git rev-parse HEAD > /demo/DEMO_REV && rm -rf .git

WORKDIR /demo/app
# Gallery/scene service deps into the venv upstream's launcher expects (app/.venv).
RUN uv venv .venv --python /usr/bin/python3 && VIRTUAL_ENV=/demo/app/.venv uv pip install --no-cache -r gallery/requirements.txt \
 && .venv/bin/python -c "import fastapi, uvicorn, httpx, pydantic"

# UI: same-origin API ("/") and FC enabled, baked in at build time.
ENV VITE_PLAYGROUND_DEFAULT_API=/ VITE_PLAYGROUND_ALLOW_FC=1
# vite preview rejects unknown Host headers and (unlike the dev server) ignores __VITE_ADDITIONAL_SERVER_ALLOWED_HOSTS,
# so let the preview server read a comma-separated PLAYGROUND_ALLOWED_HOSTS at runtime.
RUN cd playground && grep -q "preview: { port: 5186, strictPort: true, https }," vite.config.ts \
 && sed -i "s|preview: { port: 5186, strictPort: true, https },|preview: { port: 5186, strictPort: true, https, allowedHosts: (env.PLAYGROUND_ALLOWED_HOSTS \|\| '').split(',').filter(Boolean) },|" vite.config.ts \
 && grep -q "PLAYGROUND_ALLOWED_HOSTS" vite.config.ts
RUN cd playground && npm ci --no-audit --no-fund && npx vite build && test -f dist/index.html

COPY entrypoint.sh /usr/local/bin/minicpm-o-ui
# Non-root; vite preview bundles vite.config.ts to a temp file next to it, so the app tree must be writable.
RUN chmod 0755 /usr/local/bin/minicpm-o-ui && chown -R node:node /demo
USER node
EXPOSE 9529
ENTRYPOINT ["/usr/bin/tini", "--", "/usr/local/bin/minicpm-o-ui"]
