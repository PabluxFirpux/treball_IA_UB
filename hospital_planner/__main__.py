"""Permite ejecutar el paquete con `python -m hospital_planner`."""

from __future__ import annotations

import sys

from hospital_planner.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
