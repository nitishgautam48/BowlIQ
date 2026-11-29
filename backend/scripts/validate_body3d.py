"""3D body vs 2D on the side-on regression clips (see app/cli/validate_body3d.py)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.cli.validate_body3d import main

if __name__ == "__main__":
    raise SystemExit(main())
