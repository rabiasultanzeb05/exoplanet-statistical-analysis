"""Headless smoke test: renders each page with Streamlit's AppTest and reports exceptions.

Usage:  python tests_harness.py [page_module ...]      (no arguments = all pages)
"""
import sys
import time
import warnings

warnings.filterwarnings("ignore")
from streamlit.testing.v1 import AppTest

ALL = ["overview", "data_quality", "descriptive_statistics", "inferential_statistics", "regression_models", "regression_diagnostics",
       "logistic_regression", "discovery_trends", "discovery_eras", "sensitivity_analysis", "conclusions"]

TEMPLATE = """
import sys, importlib
sys.path.insert(0, ".")
from utils.app_context import build_context, load_prepared
from utils.styling import inject_css
inject_css()
ctx = build_context(load_prepared())
importlib.import_module("views.{m}").render(ctx)
"""


def run(module, timeout=300, setup=None):
    at = AppTest.from_string(TEMPLATE.format(m=module), default_timeout=timeout)
    t = time.time()
    at.run()
    if setup:
        setup(at)
    bad = list(at.exception)
    print(f"{'OK ' if not bad else 'ERR'} {module:26s} {time.time() - t:5.1f}s  tabs={len(at.tabs)} tables={len(at.dataframe)} warnings={len(at.warning)}")
    for e in bad:
        print("    ", e.value[:700])
    return at


if __name__ == "__main__":
    for m in (sys.argv[1:] or ALL):
        run(m)
