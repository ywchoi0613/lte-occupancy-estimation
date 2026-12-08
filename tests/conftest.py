"""Test environment.

build_config() reads the condition from LTE_* environment variables, and several tests set
them. The fixture below restores the LTE_* variables after every test, so the result of a
test does not depend on the tests that ran before it.
"""
from __future__ import annotations

import os

import pytest


@pytest.fixture(autouse=True)
def _isolate_lte_env():
    saved = {k: v for k, v in os.environ.items() if k.startswith("LTE_")}
    try:
        yield
    finally:
        for key in [k for k in os.environ if k.startswith("LTE_")]:
            if key not in saved:
                del os.environ[key]
        os.environ.update(saved)
