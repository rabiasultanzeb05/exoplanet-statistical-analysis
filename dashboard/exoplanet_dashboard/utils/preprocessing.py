"""Global filters and the analysis context passed to every page."""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass
class Context:
    full: pd.DataFrame            # every record, never modified
    filtered: pd.DataFrame        # after sidebar filters (used by exploration / descriptive / trend pages)
    stat: pd.DataFrame            # dataset used by inferential, regression, logistic, era and sensitivity pages
    filters_active: bool
    stat_uses_filters: bool

    @property
    def n_full(self) -> int:
        return len(self.full)


def locale_or_missing(s: pd.Series) -> pd.Series:
    return s.fillna("Missing")


def apply_filters(d: pd.DataFrame, year_range: tuple[int, int], methods: list[str], locales: list[str]) -> pd.DataFrame:
    m = d["disc_year"].between(year_range[0], year_range[1]) & d["discoverymethod"].isin(methods) & locale_or_missing(d["disc_locale"]).isin(locales)
    return d[m]
