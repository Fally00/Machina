"""Entry point for the Machina web dashboard and JSON API.

Usage:
    python run.py            # http://127.0.0.1:5000
"""
from __future__ import annotations

import os

from backend.app import create_app

app = create_app()


def main() -> None:
    host = os.environ.get("MACHINA_HOST", "127.0.0.1")
    port = int(os.environ.get("MACHINA_PORT", "5000"))
    debug = os.environ.get("MACHINA_DEBUG", "").lower() in {"1", "true", "yes"}
    app.run(host=host, port=port, debug=debug)


if __name__ == "__main__":
    main()
