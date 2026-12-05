"""Run the test_* functions of the given test files where pytest is not installed (the cluster image, the laptop):
a stub stands in for the few helpers of pytest that the tests use.

  python -W ignore tests/run_plain.py tests/test_family_kernel.py tests/test_family_one.py
"""
import importlib.util, os, sys, time, traceback, types
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (ROOT, os.path.join(ROOT, "experiments"), os.path.join(ROOT, "tests")):
    sys.path.insert(0, p)
try:
    import pytest  # noqa: F401
except ImportError:
    stub = types.ModuleType("pytest")
    class _Skip(Exception):
        pass
    def importorskip(name):
        try:
            return __import__(name)
        except ImportError:
            raise _Skip(name)
    class _Raises:
        def __init__(self, exc): self.exc = exc
        def __enter__(self): return self
        def __exit__(self, t, v, tb):
            if t is None: raise AssertionError(f"did not raise {self.exc}")
            return issubclass(t, self.exc)
    stub.importorskip, stub.raises, stub.skip = importorskip, (lambda exc, **k: _Raises(exc)), (lambda msg="": (_ for _ in ()).throw(_Skip(msg)))
    stub.approx = lambda x, rel=1e-6, abs=1e-12: x
    stub.mark = types.SimpleNamespace(parametrize=lambda *a, **k: (lambda f: f), slow=lambda f: f)
    stub._Skip = _Skip
    sys.modules["pytest"] = stub
bad = 0
for path in sys.argv[1:]:
    spec = importlib.util.spec_from_file_location(os.path.basename(path)[:-3], path)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    for name in [n for n in dir(mod) if n.startswith("test_")]:
        t0 = time.time()
        try:
            getattr(mod, name)(); print(f"ok    {os.path.basename(path)}::{name}  ({time.time() - t0:.1f}s)", flush=True)
        except Exception as exc:
            if type(exc).__name__ == "_Skip":
                print(f"skip  {name}: {exc}")
            else:
                bad += 1; print(f"FAIL  {os.path.basename(path)}::{name}"); traceback.print_exc()
print("failures:", bad); sys.exit(1 if bad else 0)
