"""Start the SLAMV3 app:  python3 run_gui.py [--recordings FOLDER] [--calibrations FOLDER]"""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
VENV_PYTHON = HERE / '.venv' / 'bin' / 'python'
if VENV_PYTHON.is_file() and Path(sys.prefix).resolve() != (HERE / '.venv').resolve():
    os.execv(str(VENV_PYTHON), [str(VENV_PYTHON), str(Path(__file__).resolve()), *sys.argv[1:]])

sys.path.insert(0, str(HERE))

from slamv3.gui.app import main  # noqa: E402

if __name__ == '__main__':
    sys.exit(main())
