"""Interaction sweep: every option of every radio / selectbox on every page, optionally under filters."""
import sys, warnings
warnings.filterwarnings("ignore")
from streamlit.testing.v1 import AppTest
from tests_harness import ALL, TEMPLATE

MAXOPT = 14


def sweep(module, filt=None):
    at = AppTest.from_string(TEMPLATE.format(m=module), default_timeout=300)
    if filt:
        for k, v in filt.items():
            at.session_state[k] = v
    at.run(); errs = [(m, "initial", e.value[:300]) for m in [module] for e in at.exception]
    n = 0
    for kind in ("radio", "selectbox"):
        for w in list(getattr(at, kind)):
            if w.key and w.key.startswith("f_"):
                continue
            for opt in range(min(len(w.options), MAXOPT)):
                try:
                    (w.set_value(w.options[opt]) if kind == 'radio' else w.select_index(opt))
                    at.run(); n += 1
                except Exception as ex:
                    errs.append((module, f"{w.key}={opt}", f"harness: {ex}")); continue
                for e in at.exception:
                    errs.append((module, f"{w.key}={opt}", e.value[:300]))
                if at.exception:
                    break
    return n, errs


if __name__ == "__main__":
    scenario = {"default": None,
                "filtered": {"f_apply": True, "f_years": (2014, 2020), "f_methods": ["Transit", "Radial Velocity"]},
                "tiny": {"f_apply": True, "f_years": (1992, 2005), "f_methods": ["Radial Velocity", "Imaging"], "f_locales": ["Ground"]}}
    only = sys.argv[1:] or list(scenario)
    bad = 0
    for sc in only:
        for m in ALL:
            n, errs = sweep(m, scenario[sc])
            print(f"{sc:9s} {m:26s} states={n:3d} errors={len(errs)}")
            for e in errs[:3]:
                print("     ", e); bad += 1
    print("TOTAL ERRORS", bad)
