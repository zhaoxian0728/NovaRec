"""Tests for not-yet-implemented days SKIP instead of fail (stubs raise NotImplementedError).
As you finish each day, its tests start running for real."""
import pytest


@pytest.hookimpl(tryfirst=True)
def pytest_pyfunc_call(pyfuncitem):
    args = {a: pyfuncitem.funcargs[a] for a in pyfuncitem._fixtureinfo.argnames}
    try:
        pyfuncitem.obj(**args)
    except NotImplementedError as e:
        pytest.skip(f"not implemented yet: {e}")
    return True
