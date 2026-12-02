#!/usr/bin/env python3
"""Run the PD build from the repository root or from anywhere."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pdmodel.run import main

if __name__ == "__main__":
    main()
