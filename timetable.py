"""
timetable.py - departure times, real itineraries and the "earliest arrival" search.

  * Timetable                 departures per directed edge, loaded from data/timetable.csv
  * schedule_route()          put clock times on a Route: catch the first departure of each
                              leg that leaves after you can make the connection
  * earliest_arrival()        time-dependent Dijkstra: the route that gets you there first
  * yen_k_timed()             top-K alternatives for earliest arrival (Yen's algorithm)

Time is measured in minutes from 00:00 on the travel date, so 1500 means 01:00
the next day. Weekday 0 is Monday.

Connection times (minimum time between arriving and the next departure):
    same mode    flight 60, train 30, bus 20 minutes
    mode change  TRANSFER_PENALTY_MIN (90), the same value the static search uses
At the start of the trip there is no buffer: "leave after 08:00" can catch a
08:00 departure.

Why Dijkstra still works with a timetable (the FIFO property): leaving a city
later can never make you arrive earlier, because you can always wait for the
same departure. So the earliest arrival at a state is the best label to expand,
exactly like the smallest distance in ordinary Dijkstra.
"""

from __future__ import annotations

import csv
import heapq
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, FrozenSet, Iterable, List, Optional, Set, Tuple

from graph import TRANSFER_PENALTY_MIN, Edge, Graph, Route

DAY = 24 * 60
DAY_NAMES = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")
MIN_CONNECTION = {"flight": 60, "train": 30, "bus": 20}
SEARCH_DAYS = 8          # look this many days ahead for a departure (covers weekly services)

Link = Tuple[str, str, str]   # (from city, to city, mode): parallel operators share a link


@dataclass(frozen=True)
class Departure:
    minute: int                  # 0-1439, local time
    days: FrozenSet[int]         # weekdays it runs (0 = Monday)
    number: str                  # flight / train number, may be empty

    @property
    def clock(self) -> str:
        return f"{self.minute // 60:02d}:{self.minute % 60:02d}"

    @property
    def daily(self) -> bool:
        return len(self.days) == 7

    @property
    def days_label(self) -> str:
        return "Daily" if self.daily else " ".join(DAY_NAMES[d] for d in sorted(self.days))


def connection_time(prev_mode: Optional[str], next_mode: str) -> int:
    if prev_mode is None:
        return 0
    if prev_mode != next_mode:
        return TRANSFER_PENALTY_MIN
    return MIN_CONNECTION[next_mode]


def parse_days(text: str) -> FrozenSet[int]:
    text = (text or "Daily").strip()
    if text.lower() == "daily":
        return frozenset(range(7))
    days = set()
    for part in text.replace(",", " ").split():
        name = part[:3].capitalize()
        if name not in DAY_NAMES:
            raise ValueError(f"unknown day '{part}'")
        days.add(DAY_NAMES.index(name))
    return frozenset(days)


class Timetable:
    """Departures for every directed edge, keyed by Edge.key = (route_id, from city)."""

    def __init__(self) -> None:
        self._deps: Dict[Tuple[str, str], List[Departure]] = {}

    def add(self, route_id: str, from_city: str, dep: Departure) -> None:
        self._deps.setdefault((route_id, from_city), []).append(dep)

    def finish(self) -> None:
        for deps in self._deps.values():
            deps.sort(key=lambda d: d.minute)

    def departures(self, edge: Edge) -> List[Departure]:
        return self._deps.get(edge.key, [])

    def departures_on(self, edge: Edge, weekday: int) -> List[Departure]:
        return [d for d in self.departures(edge) if weekday in d.days]

    @property
    def count(self) -> int:
        return sum(len(v) for v in self._deps.values())

    def next_departure(self, edge: Edge, t: float, weekday0: int) -> Optional[Tuple[int, Departure]]:
        """
        First departure of `edge` at or after time t. Returns (absolute minute, Departure).
        weekday0 is the weekday of day 0. O(SEARCH_DAYS * departures per edge).
        """
        deps = self._deps.get(edge.key)
        if not deps:
            return None
        day = int(t // DAY)
        for d in range(day, day + SEARCH_DAYS):
            weekday = (weekday0 + d) % 7
            for dep in deps:
                when = d * DAY + dep.minute
                if when >= t and weekday in dep.days:
                    return when, dep
        return None

    def check_covers(self, graph: Graph) -> None:
        """Every directed edge needs at least one departure (otherwise it is unusable)."""
        for edge in graph.unique_routes():
            for e in (edge, edge.reversed()):
                if graph.edge_by_key(e.key) and not self._deps.get(e.key):
                    raise ValueError(f"timetable.csv has no departures for {e.route_id} from {e.source}")


def load_timetable(path: Path, graph: Graph) -> Timetable:
    tt = Timetable()
    with open(path, newline="", encoding="utf-8") as f:
        for line_no, row in enumerate(csv.DictReader(f), start=2):
            try:
                rid, src = row["route_id"].strip(), row["from"].strip()
                if graph.edge_by_key((rid, src)) is None:
                    raise ValueError(f"no route {rid} departing from '{src}'")
                h, m = row["depart"].strip().split(":")
                minute = int(h) * 60 + int(m)
                if not 0 <= minute < DAY:
                    raise ValueError("depart must be between 00:00 and 23:59")
                tt.add(rid, src, Departure(minute, parse_days(row.get("days", "")),
                                           (row.get("number") or "").strip()))
            except (KeyError, ValueError) as exc:
                raise ValueError(f"{path.name} line {line_no}: {exc}") from exc
    tt.finish()
    tt.check_covers(graph)
    return tt


# --------------------------------------------------------------------------
# Itineraries: a Route with clock times
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class TimedLeg:
    edge: Edge
    depart: int          # absolute minutes from 00:00 on the travel date
    arrive: int
    number: str
    wait: int            # minutes waiting before this leg (0 for the first leg)
    connection: int      # minimum connection time that applied


@dataclass(frozen=True)
class Itinerary:
    legs: Tuple[TimedLeg, ...]
    ready: int           # when the passenger was ready to leave

    @property
    def depart(self) -> int:
        return self.legs[0].depart

    @property
    def arrive(self) -> int:
        return self.legs[-1].arrive

    @property
    def journey(self) -> int:
        """Door-to-door minutes from the first departure to the last arrival."""
        return self.arrive - self.depart

    @property
    def waiting(self) -> int:
        return sum(leg.wait for leg in self.legs)


def schedule_route(tt: Timetable, route: Route, ready: int, weekday0: int,
                   start_mode: Optional[str] = None) -> Optional[Itinerary]:
    """
    Greedy scheduling: take the first departure of every leg that leaves after the
    passenger can make the connection. Greedy is optimal here because of FIFO:
    catching an earlier vehicle never makes a later leg worse. O(legs * SEARCH_DAYS).
    """
    t, prev_mode, legs = ready, start_mode, []
    for edge in route.legs:
        buffer = connection_time(prev_mode, edge.mode)
        found = tt.next_departure(edge, t + buffer, weekday0)
        if found is None:
            return None
        when, dep = found
        legs.append(TimedLeg(edge, when, when + edge.duration, dep.number,
                             0 if not legs else when - t, buffer))
        t, prev_mode = when + edge.duration, edge.mode
    return Itinerary(tuple(legs), ready)


# --------------------------------------------------------------------------
# Earliest arrival: time-dependent Dijkstra
# --------------------------------------------------------------------------
def earliest_arrival(graph: Graph, tt: Timetable, source: str, target: str, ready: int,
                     weekday0: int, modes: Iterable[str],
                     banned_links: FrozenSet[Link] = frozenset(),
                     banned_nodes: FrozenSet[str] = frozenset(),
                     start_mode: Optional[str] = None) -> Optional[Route]:
    """
    Route that ARRIVES first when you can leave `source` at time `ready`.
    Ties on arrival time go to the cheaper route.

    Same structure as dijkstra() in algorithms.py, but the edge weight is not a
    constant: it is (wait for the next departure + ride time), which depends on
    the time you reach the city. State = (city, last_mode) because the minimum
    connection time depends on how you arrived.

    Time  : O((V + E) log V * D), D = departure-lookup cost (small constant here)
    Space : O(V + E)
    """
    modes = set(modes)
    start = (source, start_mode)
    best: Dict[tuple, Tuple[float, float]] = {start: (ready, 0)}
    parent: Dict[tuple, Tuple[tuple, Edge]] = {}
    heap = [((ready, 0), 0, start)]
    counter = 0

    while heap:
        label, _, state = heapq.heappop(heap)
        if label > best.get(state, (math.inf, math.inf)):
            continue
        city, last_mode = state
        if city == target:
            legs = []
            while state in parent:
                state, edge = parent[state]
                legs.append(edge)
            return Route(tuple(reversed(legs)))

        t, cost = label
        for edge in graph.neighbors(city, modes):
            if (edge.source, edge.target, edge.mode) in banned_links or edge.target in banned_nodes:
                continue
            found = tt.next_departure(edge, t + connection_time(last_mode, edge.mode), weekday0)
            if found is None:
                continue
            new_label = (found[0] + edge.duration, cost + edge.cost)
            new_state = (edge.target, edge.mode)
            if new_label < best.get(new_state, (math.inf, math.inf)):
                best[new_state] = new_label
                parent[new_state] = (state, edge)
                counter += 1
                heapq.heappush(heap, (new_label, counter, new_state))
    return None


def _links(route: Route) -> Tuple[Link, ...]:
    return tuple((e.source, e.target, e.mode) for e in route.legs)


def yen_k_timed(graph: Graph, tt: Timetable, source: str, target: str, k: int, ready: int,
                weekday0: int, modes: Iterable[str], first: Optional[Route] = None) -> List[Route]:
    """
    Yen's algorithm on top of earliest_arrival().

    Differences from yen_k_routes():
      * a spur search starts at the time the root ARRIVES at the spur city
        (found by scheduling the root), with the root's last mode;
      * routes are compared on links (from, to, mode) instead of single edges, so
        an alternative is a different way to travel, not the same trip with
        another bus company;
      * candidates are ranked by (arrival time, cost) of the scheduled route.
    """
    modes = tuple(modes)
    first = first or earliest_arrival(graph, tt, source, target, ready, weekday0, modes)
    if first is None:
        return []
    accepted, seen = [first], {_links(first)}
    candidates: List[Tuple[Tuple[int, int], int, Route]] = []
    counter = 0

    while len(accepted) < k:
        prev = accepted[-1]
        cities = prev.cities
        for i in range(prev.num_legs):
            root = Route(prev.legs[:i])
            root_links = _links(root)
            banned = frozenset(_links(r)[i] for r in accepted
                               if r.num_legs > i and _links(r)[:i] == root_links)
            if i:
                plan = schedule_route(tt, root, ready, weekday0)
                if plan is None:
                    continue
                spur_ready, start_mode = plan.arrive, root.legs[-1].mode
            else:
                spur_ready, start_mode = ready, None
            spur = earliest_arrival(graph, tt, cities[i], target, spur_ready, weekday0, modes,
                                    banned, frozenset(cities[:i]), start_mode)
            if spur is None:
                continue
            total = Route(root.legs + spur.legs)
            if _links(total) in seen:
                continue
            seen.add(_links(total))
            plan = schedule_route(tt, total, ready, weekday0)
            if plan is None:
                continue
            counter += 1
            heapq.heappush(candidates, ((plan.arrive, total.total_cost), counter, total))
        if not candidates:
            break
        accepted.append(heapq.heappop(candidates)[2])

    # Several routes often arrive at the same time (they share the last flight).
    # Lexicographic labels do not guarantee the cheapest of those comes first, so
    # sort the final list: earliest arrival, then lowest fare, then shortest journey.
    def key(route: Route):
        plan = schedule_route(tt, route, ready, weekday0)
        return (plan.arrive, route.total_cost, plan.journey)
    return sorted(accepted, key=key)
