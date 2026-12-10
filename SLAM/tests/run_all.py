"""Run every test_* function in tests/test_*.py without extra packages:  python3 tests/run_all.py  (pytest also works)."""
import importlib.util, sys, traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
failed = passed = 0
for path in sorted(HERE.glob('test_*.py')):
    spec = importlib.util.spec_from_file_location(path.stem, path); module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    for name in sorted(n for n in dir(module) if n.startswith('test_')):
        try:
            getattr(module, name)(); passed += 1; print(f'ok    {path.stem}.{name}')
        except Exception:
            failed += 1; print(f'FAIL  {path.stem}.{name}'); traceback.print_exc()
print(f'{passed} passed, {failed} failed'); sys.exit(1 if failed else 0)
