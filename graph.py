"""
graph.py - data model for the Flight & Train Route Finder.

Contains:
  * City / Edge / Route : small immutable data classes
  * Graph               : weighted multigraph stored as an adjacency list
                          (a dict: city name -> list of outgoing Edge objects)
  * load_graph()        : builds a Graph from data/cities.csv and data/routes.csv

Why an adjacency list (dict of lists)?
  The network is sparse (about 35 cities, 65 routes). An adjacency list uses
  O(V + E) memory and lets us list the neighbours of a city in O(degree).
  An adjacency matrix would need O(V^2) memory and could not store parallel
  edges (two different flights between the same two cities) without extra work.
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional, Tuple

# --------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------
VALID_MODES = ("flight", "train", "bus")

# Extra waiting/transfer time (minutes) when two consecutive legs use
# different modes (e.g. train -> flight, bus -> train). Adds time only.
TRANSFER_PENALTY_MIN = 90

# A "big city" for the nearest-big-city feature: at least this many people.
BIG_CITY_POPULATION = 500_000


# --------------------------------------------------------------------------
# Data classes
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class City:
    """A node of the graph."""
    name: str
    lat: float
    lng: float
    admin_name: str = ""
    airport_code: str = ""
    has_airport: bool = False
    has_train_station: bool = False
    in_network: bool = True      # False = city has no routes in the dataset
    population: int = 0


@dataclass(frozen=True)
class Edge:
    """
    One directed leg of travel (a single flight or train ride).

    A CSV row marked bidirectional produces TWO Edge objects that share the
    same route_id but have source/target swapped.
    """
    route_id: str
    source: str
    target: str
    mode: str            # "flight", "train" or "bus"
    carrier: str
    service: str
    cost: int            # PKR
    duration: int        # minutes
    distance: int        # km

    @property
    def key(self) -> Tuple[str, str]:
        """Unique id of a *directed* edge (used to ban edges in Yen's algorithm)."""
        return (self.route_id, self.source)

    def reversed(self) -> "Edge":
        return Edge(self.route_id, self.target, self.source, self.mode,
                    self.carrier, self.service, self.cost, self.duration,
                    self.distance)


@dataclass(frozen=True)
class Route:
    """
    A complete journey = an ordered tuple of legs (Edges).

    Totals are computed from the legs, so a Route can never be inconsistent.
    """
    legs: Tuple[Edge, ...]

    # ---- derived values -------------------------------------------------
    @property
    def cities(self) -> List[str]:
        """Cities visited in order, including source and destination."""
        if not self.legs:
            return []
        return [self.legs[0].source] + [leg.target for leg in self.legs]

    @property
    def num_legs(self) -> int:
        return len(self.legs)

    @property
    def transfers(self) -> int:
        """Number of intermediate stops where you change vehicle (= legs - 1)."""
        return max(self.num_legs - 1, 0)

    @property
    def mode_changes(self) -> int:
        """How many times consecutive legs use different modes."""
        return sum(1 for a, b in zip(self.legs, self.legs[1:]) if a.mode != b.mode)

    @property
    def layover_time(self) -> int:
        """Extra minutes caused by switching between train and flight."""
        return self.mode_changes * TRANSFER_PENALTY_MIN

    @property
    def total_cost(self) -> int:
        return sum(leg.cost for leg in self.legs)

    @property
    def total_distance(self) -> int:
        return sum(leg.distance for leg in self.legs)

    @property
    def travel_time(self) -> int:
        """Minutes spent actually travelling (no layover penalty)."""
        return sum(leg.duration for leg in self.legs)

    @property
    def total_time(self) -> int:
        """Travel time + transfer penalties."""
        return self.travel_time + self.layover_time

    @property
    def signature(self) -> Tuple[Tuple[str, str], ...]:
        """Hashable identity of the route (sequence of directed edge keys)."""
        return tuple(leg.key for leg in self.legs)

    def to_dict(self) -> dict:
        legs = []
        for i, leg in enumerate(self.legs):
            changed = i > 0 and self.legs[i - 1].mode != leg.mode
            legs.append({
                "route_id": leg.route_id, "from": leg.source, "to": leg.target,
                "mode": leg.mode, "carrier": leg.carrier, "service": leg.service,
                "cost": leg.cost, "duration": leg.duration, "distance": leg.distance,
                "layover_before": TRANSFER_PENALTY_MIN if changed else 0,
            })
        return {
            "cities": self.cities, "legs": legs,
            "total_cost": self.total_cost, "total_time": self.total_time,
            "travel_time": self.travel_time, "layover_time": self.layover_time,
            "total_distance": self.total_distance,
            "transfers": self.transfers, "mode_changes": self.mode_changes,
        }


# --------------------------------------------------------------------------
# Geometry
# --------------------------------------------------------------------------
def haversine_km(a: City, b: City) -> float:
    """Straight-line ("as the crow flies") distance between two cities. O(1)."""
    la1, lo1, la2, lo2 = map(math.radians, (a.lat, a.lng, b.lat, b.lng))
    h = math.sin((la2 - la1) / 2) ** 2 + math.cos(la1) * math.cos(la2) * math.sin((lo2 - lo1) / 2) ** 2
    return 2 * 6371 * math.asin(math.sqrt(h))


# --------------------------------------------------------------------------
# Graph
# --------------------------------------------------------------------------
class Graph:
    """Weighted multigraph. Nodes = city names, edges = flights/trains."""

    def __init__(self) -> None:
        self.cities: Dict[str, City] = {}
        # adjacency list: city name -> outgoing edges
        self._adj: Dict[str, List[Edge]] = {}
        # lower-case name -> canonical name (case-insensitive lookup)
        self._lookup: Dict[str, str] = {}
        self.route_count = 0

    # ---- building -------------------------------------------------------
    def add_city(self, city: City) -> None:
        self.cities[city.name] = city
        self._adj.setdefault(city.name, [])
        self._lookup[city.name.lower()] = city.name

    def add_route(self, edge: Edge, bidirectional: bool = True) -> None:
        """Add a route. Both cities must already exist. O(1)."""
        for name in (edge.source, edge.target):
            if name not in self.cities:
                raise ValueError(f"Unknown city '{name}' in route {edge.route_id}")
        self._adj[edge.source].append(edge)
        if bidirectional:
            self._adj[edge.target].append(edge.reversed())
        self.route_count += 1

    # ---- querying -------------------------------------------------------
    def resolve_city(self, name: str) -> Optional[str]:
        """Case-insensitive city lookup. Returns the canonical name or None."""
        return self._lookup.get((name or "").strip().lower())

    def has_city(self, name: str) -> bool:
        return name in self.cities

    def neighbors(self, city: str, modes: Optional[Iterable[str]] = None) -> Iterator[Edge]:
        """Outgoing edges of a city, optionally filtered by mode. O(degree)."""
        allowed = None if modes is None else set(modes)
        for edge in self._adj.get(city, []):
            if allowed is None or edge.mode in allowed:
                yield edge

    def has_routes(self, city: str) -> bool:
        """True if at least one flight, train or bus leaves this city. O(1)."""
        return bool(self._adj.get(city))

    def nearest_hub(self, city: str, min_population: int = BIG_CITY_POPULATION
                    ) -> Optional[Tuple[City, float]]:
        """
        Nearest "big city" that has routes, as (City, straight-line km).
        Used for places that have no routes of their own.
        Linear scan over all cities: O(V). Fine for a few hundred cities;
        with thousands you would use a k-d tree.
        """
        origin = self.cities[city]
        best: Optional[Tuple[City, float]] = None
        for other in self.cities.values():
            if other.name == city or other.population < min_population or not self.has_routes(other.name):
                continue
            km = haversine_km(origin, other)
            if best is None or km < best[1]:
                best = (other, km)
        return best

    def unique_routes(self) -> List[Edge]:
        """One Edge per CSV row (used to draw the network on a map)."""
        seen, out = set(), []
        for edges in self._adj.values():
            for e in edges:
                if e.route_id not in seen:
                    seen.add(e.route_id)
                    out.append(e)
        return sorted(out, key=lambda e: e.route_id)

    @property
    def city_count(self) -> int:
        return len(self.cities)

    def edge_by_key(self, key: Tuple[str, str]) -> Optional[Edge]:
        """Find a directed edge by (route_id, source). O(degree)."""
        for edge in self._adj.get(key[1], []):
            if edge.key == key:
                return edge
        return None

    def with_costs(self, cost_of) -> "Graph":
        """
        Copy of the graph where every edge's cost is cost_of(edge).
        Used for travel classes: a Business search runs the SAME algorithms on a
        graph whose fares are already multiplied, so nothing in algorithms.py changes.
        O(V + E).
        """
        g = Graph()
        g.cities, g._lookup, g.route_count = self.cities, self._lookup, self.route_count
        g._adj = {city: [replace(e, cost=int(cost_of(e))) for e in edges] for city, edges in self._adj.items()}
        return g


# --------------------------------------------------------------------------
# CSV loading
# --------------------------------------------------------------------------
def _to_bool(text: str) -> bool:
    return str(text).strip().lower() in ("true", "1", "yes")


def load_graph(cities_csv: Path, routes_csv: Path) -> Graph:
    """
    Build a Graph from the two CSV files (format documented in README.md).
    Raises ValueError with the CSV line number when a row is invalid.
    """
    graph = Graph()

    with open(cities_csv, newline="", encoding="utf-8") as f:
        for line_no, row in enumerate(csv.DictReader(f), start=2):
            try:
                graph.add_city(City(
                    name=row["city"].strip(),
                    lat=float(row["lat"]), lng=float(row["lng"]),
                    admin_name=row.get("admin_name", ""),
                    airport_code=row.get("airport_code", ""),
                    has_airport=_to_bool(row.get("has_airport", "false")),
                    has_train_station=_to_bool(row.get("has_train_station", "false")),
                    in_network=_to_bool(row.get("in_network", "true")),
                    population=int(float(row.get("population") or 0)),
                ))
            except (KeyError, ValueError) as exc:
                raise ValueError(f"{cities_csv.name} line {line_no}: {exc}") from exc

    with open(routes_csv, newline="", encoding="utf-8") as f:
        for line_no, row in enumerate(csv.DictReader(f), start=2):
            try:
                mode = row["mode"].strip().lower()
                if mode not in VALID_MODES:
                    raise ValueError(f"mode must be one of {VALID_MODES}, got '{mode}'")
                cost, duration = int(row["cost_pkr"]), int(row["duration_min"])
                if cost < 0 or duration <= 0:
                    raise ValueError("cost must be >= 0 and duration must be > 0")
                edge = Edge(
                    route_id=row["route_id"].strip(),
                    source=row["source"].strip(), target=row["destination"].strip(),
                    mode=mode, carrier=row.get("carrier", "").strip(),
                    service=row.get("service", "").strip(),
                    cost=cost, duration=duration,
                    distance=int(row.get("distance_km") or 0),
                )
                graph.add_route(edge, bidirectional=_to_bool(row.get("bidirectional", "true")))
            except (KeyError, ValueError) as exc:
                raise ValueError(f"{routes_csv.name} line {line_no}: {exc}") from exc

    return graph
