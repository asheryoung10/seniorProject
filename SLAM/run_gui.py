"""Start the SLAMV3 app:  python3 run_gui.py [--recordings FOLDER]"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from slamv3.gui.app import main  # noqa: E402

if __name__ == '__main__':
    sys.exit(main())
