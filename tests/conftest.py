"""Make the script-style tests behave the same under pytest as on their own.

Most modules here were written to be run directly (`python tests/test_x.py`):
they record problems in a module-level `FAILURES` list, print them, and `main()`
exits non-zero if it is non-empty. pytest never calls `main()` -- it calls the
`test_*` functions itself -- so a failed check printed "FAIL ..." into the
captured output and the test still reported green. Eight of the fifteen modules
here are written that way, which made `pytest tests/` close to meaningless.

Wrapping the call phase (rather than asserting in a fixture teardown) means a
recorded failure is reported against the test that recorded it, as a failure
rather than as a teardown error.
"""

from __future__ import annotations

import pytest


@pytest.hookimpl(wrapper=True)
def pytest_runtest_call(item):
    failures = getattr(getattr(item, "module", None), "FAILURES", None)
    if failures is None:
        return (yield)
    failures.clear()
    result = yield
    if failures:
        raise AssertionError(
            f"{len(failures)} check(s) failed:\n  " + "\n  ".join(failures))
    return result
