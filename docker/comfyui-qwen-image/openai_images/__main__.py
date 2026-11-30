"""``python -m openai_images`` - start the aiohttp app on LISTEN_HOST:LISTEN_PORT."""

from __future__ import annotations

import logging

from .config import Config
from .server import run


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = Config.from_env()
    run(cfg)


if __name__ == "__main__":
    main()
