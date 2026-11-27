"""
fares.py - travel classes (Economy, Business, AC Sleeper, ...) for every mode.

The price in routes.csv (cost_pkr) is the lowest fare on that route. Each class
multiplies it (data/fare_classes.csv) and the result is rounded to PKR 50.

Classes are grouped into three TIERS so one choice in the search form works for
all three modes at once:

    tier       flight            train          bus
    1 economy  Economy           Economy        Standard
    2 premium  Premium Economy   AC Standard    Executive
    3 business Business          AC Business    Business

A class with tier 0 (AC Sleeper) is an extra option shown next to the fare,
not something you search by. min_duration_min hides a class on short trips
(no sleeper cabins on a 2 hour train).
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

from graph import VALID_MODES, Edge

TIERS: Dict[str, int] = {"economy": 1, "premium": 2, "business": 3}
TIER_LABELS: Dict[str, str] = {"economy": "Economy", "premium": "Premium", "business": "Business"}


@dataclass(frozen=True)
class FareClass:
    mode: str
    code: str
    name: str
    tier: int            # 1-3, or 0 for an extra class that is not a search tier
    multiplier: float
    min_duration: int    # minutes; the class only exists on longer legs
    perks: Tuple[str, ...]

    def price(self, base_cost: int) -> int:
        return round_fare(base_cost * self.multiplier)


def round_fare(amount: float) -> int:
    """Round to the nearest PKR 50 (fares are never shown as PKR 12,347)."""
    return int(round(amount / 50.0)) * 50


class FareTable:
    """All classes, indexed by mode."""

    def __init__(self, classes: List[FareClass]):
        self.by_mode: Dict[str, List[FareClass]] = {m: [] for m in VALID_MODES}
        for fc in classes:
            self.by_mode[fc.mode].append(fc)
        for mode, items in self.by_mode.items():
            items.sort(key=lambda c: c.multiplier)
            tiers = {c.tier for c in items}
            if not {1, 2, 3} <= tiers:
                raise ValueError(f"fare_classes.csv: mode '{mode}' needs a class for tiers 1, 2 and 3")

    def tier_class(self, mode: str, tier: str) -> FareClass:
        """The class used for a search tier (e.g. train + premium -> AC Standard)."""
        level = TIERS[tier]
        return next(c for c in self.by_mode[mode] if c.tier == level)

    def multiplier(self, mode: str, tier: str) -> float:
        return self.tier_class(mode, tier).multiplier

    def classes_for(self, edge: Edge) -> List[FareClass]:
        """Classes sold on one leg (longer legs can have a sleeper)."""
        return [c for c in self.by_mode[edge.mode] if edge.duration >= c.min_duration]

    def fares_for(self, edge: Edge, base_cost: int) -> List[dict]:
        return [{"code": c.code, "name": c.name, "tier": c.tier, "price": c.price(base_cost),
                 "perks": list(c.perks)} for c in self.classes_for(edge)]

    def overview(self) -> List[dict]:
        """For the 'Classes' section of the home page."""
        return [{"mode": m, "classes": [{"name": c.name, "multiplier": c.multiplier, "tier": c.tier,
                                         "perks": list(c.perks), "min_hours": c.min_duration // 60}
                                        for c in self.by_mode[m]]}
                for m in VALID_MODES]


def load_fares(path: Path) -> FareTable:
    classes = []
    with open(path, newline="", encoding="utf-8") as f:
        for line_no, row in enumerate(csv.DictReader(f), start=2):
            try:
                mode = row["mode"].strip().lower()
                if mode not in VALID_MODES:
                    raise ValueError(f"unknown mode '{mode}'")
                tier, mult = int(row["tier"]), float(row["multiplier"])
                if tier not in (0, 1, 2, 3) or mult <= 0:
                    raise ValueError("tier must be 0-3 and multiplier > 0")
                classes.append(FareClass(
                    mode=mode, code=row["code"].strip(), name=row["name"].strip(), tier=tier,
                    multiplier=mult, min_duration=int(row.get("min_duration_min") or 0),
                    perks=tuple(p.strip() for p in row.get("perks", "").split(";") if p.strip())))
            except (KeyError, ValueError) as exc:
                raise ValueError(f"{path.name} line {line_no}: {exc}") from exc
    return FareTable(classes)
