"""Every module imports under the project's Python. Guards code paths no other
test reaches (e.g. the interactive init wizard once failed with a SyntaxError
on Python 3.11)."""
import importlib
import pkgutil

import pytest

import ai_novel

MODULES = sorted(m.name for m in pkgutil.walk_packages(ai_novel.__path__, prefix="ai_novel."))


@pytest.mark.parametrize("module", MODULES)
def test_module_imports(module):
    importlib.import_module(module)
