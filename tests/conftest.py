import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))


# --- Skip (instead of fail) tests whose third-party dependencies are not installed ---
# e.g. a local machine without torch/transformers/peft: modules that cannot be imported are reported
# as skipped, and tests that import them lazily inside a function are skipped too.
# A missing module that belongs to this project (src/) is still a real failure.
import re
import pytest

_SRC = Path(__file__).parent.parent / "src"
_LOCAL = {p.stem for p in _SRC.iterdir()}


def _third_party(name: str | None) -> str | None:
    top = (name or "").split(".")[0]
    return top if top and top not in _LOCAL else None


@pytest.hookimpl(hookwrapper=True)
def pytest_make_collect_report(collector):
    outcome = yield
    rep = outcome.get_result()
    if rep.failed and isinstance(collector, pytest.Module):
        m = re.search(r"No module named '([^']+)'", str(rep.longrepr))
        dep = _third_party(m.group(1)) if m else None
        if dep:
            rep.outcome = "skipped"
            rep.longrepr = (str(collector.path), 0, f"Skipped: '{dep}' is not installed")


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    rep = outcome.get_result()
    if call.when == "call" and rep.failed and call.excinfo is not None:
        exc = call.excinfo.value
        dep = _third_party(exc.name) if isinstance(exc, ModuleNotFoundError) else None
        if dep:
            rep.outcome = "skipped"
            rep.longrepr = (str(item.path), 0, f"Skipped: '{dep}' is not installed")
