"""Module entrypoint for `python -m gguf_shield`."""
from __future__ import annotations

from gguf_shield.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
