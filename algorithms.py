"""
algorithms.py - route-finding algorithms, all implemented by hand
(no networkx, no external graph library).

  1. dijkstra()                 cheapest / fastest / balanced route (min-heap)
  2. bfs_fewest_transfers()     fewest legs (level-by-level BFS)
  3. yen_k_routes()             top-K alternative routes (Yen's algorithm)
  4. find_routes()              validate input, then run the searches
  5. search_routes()            find_routes() + "nearest big city" for places with no routes

Key idea - "state = (city, last_mode)":
  Changing mode (train <-> flight) costs a 90 minute penalty. Whether the
  penalty applies depends on HOW we arrived at a city, so the plain city is
  not enough to describe a search state. We therefore run the searches over
  states (city, mode_of_last_leg). With only 2 modes this multiplies the
  state count by a small constant, so complexities stay the same as normal.

Notation: V = cities, E = directed edges (each CSV row gives 2), M = number
of modes (2, a constant), K = number of routes requested.
"""

from __future__ import annotations

import heapq
import math
from typing import Dict, FrozenSet, Iterable, List, Optional, Sequence, Set, Tuple, Union

from dataclasses import dataclass, field

from graph import TRANSFER_PENALTY_MIN, VALID_MODES, Edge, Graph, Route
from timetable import Timetable, earliest_arrival, yen_k_timed

# --------------------------------------------------------------------------
# Options and errors
# --------------------------------------------------------------------------
CRITERIA = ("earliest", "cost", "time", "transfers", "balanced")
ALL_MODES = VALID_MODES                     # ("flight", "train", "bus")
PLURAL = {"flight": "flights", "train": "trains", "bus": "buses"}

# Weights for the optional "balanced" score:
#   score = alpha * PKR + beta * minutes + gamma * legs
# Defaults mean: 1 minute is worth 15 PKR and each extra leg is worth 400 PKR.
DEFAULT_WEIGHTS = (1.0, 15.0, 400.0)


class RouteFinderError(Exception):
    """Base class for all user-facing errors."""


class InvalidInputError(RouteFinderError):
    pass


class UnknownCityError(RouteFinderError):
    pass


class SameCityError(RouteFinderError):
    pass


class NoRouteError(RouteFinderError):
    pass


class NoConnectionsError(NoRouteError):
    """A city has no routes at all. Carries the nearest big city as a suggestion."""

    def __init__(self, message: str, city: str, hub: Optional[str], km: Optional[int]):
        super().__init__(message)
        self.city, self.hub, self.km = city, hub, km


@dataclass(frozen=True)
class Notice:
    """Tells the user that a city was replaced by its nearest big city."""
    city: str          # the city the user asked for (has no routes)
    hub: str           # the big city that was searched instead
    km: int            # straight-line distance between them
    role: str          # "origin" or "destination"

    def to_dict(self) -> dict:
        return {"city": self.city, "hub": self.hub, "km": self.km, "role": self.role}


@dataclass(frozen=True)
class When:
    """Departure context for the timetable search: ready time (minutes from 00:00) and weekday (0 = Monday)."""
    timetable: Timetable
    ready: int = 0
    weekday: int = 0


@dataclass
class SearchResult:
    routes: List[Route]
    notices: List[Notice] = field(default_factory=list)


def parse_modes(modes: Union[None, str, Sequence[str]]) -> Tuple[str, ...]:
    """
    Accept None / "all" / "train" / "flight,bus" / ["flight", "bus"] and return a
    validated tuple in canonical order. Raises InvalidInputError otherwise.
    """
    if modes is None or modes == "all":
        return ALL_MODES
    if isinstance(modes, str):
        modes = modes.split(",")
    chosen = []
    for m in modes:
        m = m.strip().lower()
        if not m:
            continue
        if m == "all":
            return ALL_MODES
        if m not in VALID_MODES:
            raise InvalidInputError(f"Unknown way to travel '{m}'. Use: {', '.join(VALID_MODES)}.")
        chosen.append(m)
    if not chosen:
        raise InvalidInputError("Choose at least one way to travel.")
    return tuple(m for m in VALID_MODES if m in chosen)


# A "weight" is a pair (primary, secondary). Pairs are added element by
# element and compared lexicographically, so the secondary value acts as a
# tie-breaker (e.g. cheapest route first, and among equally cheap ones the
# fastest). Dijkstra works with any additive weight that is never negative.
Weight = Tuple[float, float]


def _edge_weight(edge: Edge, penalty: int, criterion: str,
                 weights: Tuple[float, float, float]) -> Weight:
    """Weight of one leg. `penalty` = 90 if the mode changed before this leg."""
    time = edge.duration + penalty
    if criterion == "cost":
        return (edge.cost, time)
    if criterion == "time":
        return (time, edge.cost)
    if criterion == "transfers":          # every leg counts 1, then time
        return (1, time)
    if criterion == "balanced":
        alpha, beta, gamma = weights
        return (alpha * edge.cost + beta * time + gamma, time)
    raise InvalidInputError(f"Unknown criterion '{criterion}'")


def route_weight(route: Route, criterion: str,
                 weights: Tuple[float, float, float] = DEFAULT_WEIGHTS) -> Weight:
    """Weight of a whole route (used to rank Yen candidates)."""
    total_a = total_b = 0.0
    prev_mode = None
    for leg in route.legs:
        pen = TRANSFER_PENALTY_MIN if prev_mode and prev_mode != leg.mode else 0
        a, b = _edge_weight(leg, pen, criterion, weights)
        total_a += a
        total_b += b
        prev_mode = leg.mode
    return (total_a, total_b)


def _candidate_edges(graph: Graph, city: str, modes: Iterable[str], criterion: str,
                     weights: Tuple[float, float, float]) -> List[Edge]:
    """
    Outgoing edges of a city with PARALLEL EDGES COLLAPSED: for every
    (destination, mode) pair keep only the best edge for the current criterion.

    Example: Karachi -> Lahore has three bus operators. When optimising for
    cost only the cheapest one can ever be part of a best route, so the others
    are skipped. This is exact (an edge that is worse on the criterion but
    leads to the same (city, mode) state can never help) and it keeps
    alternative routes meaningful: they differ in cities or modes, not just in
    which bus brand was chosen.

    Time: O(degree).
    """
    best: Dict[Tuple[str, str], Tuple[Weight, Edge]] = {}
    for edge in graph.neighbors(city, modes):
        weight = _edge_weight(edge, 0, criterion, weights)
        key = (edge.target, edge.mode)
        if key not in best or weight < best[key][0]:
            best[key] = (weight, edge)
    return [edge for _, edge in best.values()]


# --------------------------------------------------------------------------
# 1. Dijkstra with a min-heap
# --------------------------------------------------------------------------
def dijkstra(graph: Graph, source: str, target: str,
             criterion: str = "time",
             modes: Iterable[str] = ALL_MODES,
             banned_edges: FrozenSet[Tuple[str, str]] = frozenset(),
             banned_nodes: FrozenSet[str] = frozenset(),
             start_mode: Optional[str] = None,
             weights: Tuple[float, float, float] = DEFAULT_WEIGHTS) -> Optional[Route]:
    """
    Cheapest / fastest / balanced route from source to target.
    Returns None if the target cannot be reached.

    banned_edges, banned_nodes and start_mode exist for Yen's algorithm:
    they let us "remove" parts of the graph without copying it, and
    start_mode lets a search that starts in the middle of a route know which
    mode the previous leg used (so the transfer penalty is still correct).

    Time  : O((V + E) log V)  - each state is finalised once, each edge is
            relaxed once per mode state, heap operations cost O(log V).
    Space : O(V + E)          - distance table, parent table and heap.
    """
    modes = tuple(modes)
    start = (source, start_mode)

    best: Dict[Tuple[str, Optional[str]], Weight] = {start: (0.0, 0.0)}
    parent: Dict[Tuple[str, Optional[str]], Tuple[tuple, Edge]] = {}
    counter = 0                                   # tie-breaker so heap never compares states
    heap = [((0.0, 0.0), counter, start)]

    while heap:
        weight, _, state = heapq.heappop(heap)
        if weight > best.get(state, (math.inf, math.inf)):
            continue                              # stale entry, a better one was already processed
        city, last_mode = state

        if city == target:                        # first time we pop the target = optimal
            legs: List[Edge] = []
            while state in parent:
                state, edge = parent[state]
                legs.append(edge)
            legs.reverse()
            return Route(tuple(legs))

        for edge in _candidate_edges(graph, city, modes, criterion, weights):
            if edge.key in banned_edges or edge.target in banned_nodes:
                continue
            penalty = TRANSFER_PENALTY_MIN if last_mode and last_mode != edge.mode else 0
            step = _edge_weight(edge, penalty, criterion, weights)
            new_weight = (weight[0] + step[0], weight[1] + step[1])
            new_state = (edge.target, edge.mode)
            if new_weight < best.get(new_state, (math.inf, math.inf)):
                best[new_state] = new_weight
                parent[new_state] = (state, edge)
                counter += 1
                heapq.heappush(heap, (new_weight, counter, new_state))
    return None


# --------------------------------------------------------------------------
# 2. BFS - fewest transfers
# --------------------------------------------------------------------------
def bfs_fewest_transfers(graph: Graph, source: str, target: str,
                         modes: Iterable[str] = ("flight", "train")) -> Optional[Route]:
    """
    Route with the FEWEST LEGS (= fewest transfers). If several routes have
    the same number of legs, the fastest one (then the cheapest) is returned.

    BFS explores the graph one "level" (number of legs) at a time, so the
    first level that contains the target is guaranteed to be the minimum.
    A city that was reached at an earlier level is never expanded again,
    because any path through it would need more legs.

    Inside a level we keep, per (city, mode) state, the best (time, cost)
    so the tie-break is exact.

    Time  : O(V + E)  - every city is expanded in exactly one level.
    Space : O(V + E)  - frontier + partial paths (paths are at most V legs).
    """
    modes = tuple(modes)
    # state -> ((time, cost), legs so far)
    frontier = {(source, None): ((0, 0), [])}
    visited: Set[str] = {source}

    while frontier:
        next_level: Dict[Tuple[str, str], Tuple[Tuple[int, int], List[Edge]]] = {}
        for (city, last_mode), ((time, cost), legs) in frontier.items():
            for edge in _candidate_edges(graph, city, modes, "time", DEFAULT_WEIGHTS):
                if edge.target in visited:        # reached in an earlier level
                    continue
                penalty = TRANSFER_PENALTY_MIN if last_mode and last_mode != edge.mode else 0
                cand = (time + edge.duration + penalty, cost + edge.cost)
                state = (edge.target, edge.mode)
                if state not in next_level or cand < next_level[state][0]:
                    next_level[state] = (cand, legs + [edge])

        hits = [v for (city, _), v in next_level.items() if city == target]
        if hits:
            return Route(tuple(min(hits, key=lambda v: v[0])[1]))

        visited.update(city for city, _ in next_level)
        frontier = next_level
    return None


# --------------------------------------------------------------------------
# 3. Yen's algorithm - top-K loopless alternative routes
# --------------------------------------------------------------------------
def yen_k_routes(graph: Graph, source: str, target: str, k: int,
                 criterion: str = "time",
                 modes: Iterable[str] = ALL_MODES,
                 weights: Tuple[float, float, float] = DEFAULT_WEIGHTS,
                 first_route: Optional[Route] = None) -> List[Route]:
    """
    Up to K best routes, in increasing order of the chosen criterion.

    Why Yen's algorithm (and not a DFS that lists every path)?
      A DFS has to enumerate ALL simple paths, which grows exponentially with
      the number of cities. Yen's algorithm only runs Dijkstra a few times
      per route, so it stays fast and returns routes already sorted.

    How it works:
      1. A[0] = best route (Dijkstra).
      2. To get the next route, take the last accepted route and, for every
         position i on it, create a "spur": keep the first i legs (the root),
         then ask Dijkstra for the best way to finish the journey from city i,
         while (a) forbidding the next leg of every accepted route that shares
         the same root (so we do not rediscover them) and (b) forbidding the
         root's cities (so the route never loops).
      3. All spurs go into a candidate min-heap B; the cheapest candidate
         becomes the next accepted route.

    Time  : O(K * V * (V + E) log V) - K rounds, up to V spur searches each.
    Space : O(K * V + E) for the accepted routes, candidates and heap.
    """
    modes = tuple(modes)
    first = first_route or dijkstra(graph, source, target, criterion, modes, weights=weights)
    if first is None:
        return []

    accepted: List[Route] = [first]
    candidates: List[Tuple[Weight, int, Route]] = []     # min-heap B
    seen: Set[tuple] = {first.signature}
    counter = 0

    while len(accepted) < k:
        previous = accepted[-1]
        cities = previous.cities

        for i in range(previous.num_legs):
            spur_city = cities[i]
            root = previous.legs[:i]
            root_sig = tuple(e.key for e in root)

            # (a) forbid the next leg of every accepted route with the same root
            banned_edges = frozenset(
                r.legs[i].key for r in accepted
                if r.num_legs > i and tuple(e.key for e in r.legs[:i]) == root_sig
            )
            # (b) forbid revisiting root cities (keeps routes loop-free)
            banned_nodes = frozenset(cities[:i])
            start_mode = root[-1].mode if root else None

            spur = dijkstra(graph, spur_city, target, criterion, modes,
                            banned_edges, banned_nodes, start_mode, weights)
            if spur is None:
                continue
            total = Route(tuple(root) + spur.legs)
            if total.signature in seen:
                continue
            seen.add(total.signature)
            counter += 1
            heapq.heappush(candidates, (route_weight(total, criterion, weights), counter, total))

        if not candidates:
            break                                        # no more alternatives exist
        accepted.append(heapq.heappop(candidates)[2])

    return accepted


# --------------------------------------------------------------------------
# 4. High-level entry points
# --------------------------------------------------------------------------
def _check_options(criterion: str, modes, k: int, weights) -> Tuple[str, ...]:
    """Validate everything except the city names. Returns the parsed modes."""
    if criterion not in CRITERIA:
        raise InvalidInputError(f"Criterion must be one of: {', '.join(CRITERIA)}.")
    if not isinstance(k, int) or not 1 <= k <= 10:
        raise InvalidInputError("Number of routes (k) must be between 1 and 10.")
    if any(w < 0 for w in weights):
        raise InvalidInputError("Balanced-score weights cannot be negative.")
    return parse_modes(modes)


def _resolve_cities(graph: Graph, source: str, destination: str) -> Tuple[str, str]:
    if not source or not destination:
        raise InvalidInputError("Please choose both a source and a destination city.")
    src, dst = graph.resolve_city(source), graph.resolve_city(destination)
    if src is None:
        raise UnknownCityError(f"Unknown source city: '{source}'.")
    if dst is None:
        raise UnknownCityError(f"Unknown destination city: '{destination}'.")
    return src, dst


def _no_connections(graph: Graph, city: str) -> NoConnectionsError:
    """Error for a city without any routes, with its nearest big city as a hint."""
    hub = graph.nearest_hub(city)
    message = f"{city} has no flights, trains or buses in this dataset."
    if hub is None:
        return NoConnectionsError(message, city, None, None)
    name, km = hub[0].name, round(hub[1])
    return NoConnectionsError(f"{message} Its nearest big city is {name}, about {km} km away.", city, name, km)


def find_routes(graph: Graph, source: str, destination: str,
                criterion: str = "time",
                modes: Union[None, str, Sequence[str]] = None,
                k: int = 3,
                weights: Tuple[float, float, float] = DEFAULT_WEIGHTS,
                when: Optional[When] = None) -> List[Route]:
    """
    Validate the request, then return up to K best routes (best first).
    Raises a RouteFinderError subclass with a friendly message on bad input.

      criterion "cost" / "time" / "balanced" -> Dijkstra (+ Yen for alternatives)
      criterion "transfers"                  -> BFS       (+ Yen for alternatives)
      criterion "earliest"                   -> time-dependent Dijkstra on the timetable
                                                (+ timed Yen); needs `when`
      modes: any of "flight", "train", "bus" (None = all three)
    """
    chosen = _check_options(criterion, modes, k, weights)
    src, dst = _resolve_cities(graph, source, destination)
    if src == dst:
        raise SameCityError("Source and destination are the same city; you are already there!")
    for place in (src, dst):
        if not graph.has_routes(place):
            raise _no_connections(graph, place)

    if criterion == "earliest":
        if when is None:
            raise InvalidInputError("Earliest arrival needs a timetable and a departure time.")
        first = earliest_arrival(graph, when.timetable, src, dst, when.ready, when.weekday, chosen)
    elif criterion == "transfers":
        first = bfs_fewest_transfers(graph, src, dst, chosen)
    else:
        first = dijkstra(graph, src, dst, criterion, chosen, weights=weights)

    if first is None:
        everything = set(chosen) == set(ALL_MODES)
        if everything:
            raise NoRouteError(f"No route found from {src} to {dst}.")
        # Which extra mode(s) would make a route possible?
        helpful = [PLURAL[m] for m in ALL_MODES if m not in chosen
                   and dijkstra(graph, src, dst, "time", tuple(chosen) + (m,)) is not None]
        hint = f" A route exists if you also allow {' or '.join(helpful)}." if helpful else ""
        allowed = " and ".join(PLURAL[m] for m in chosen)
        raise NoRouteError(f"No route found from {src} to {dst} using only {allowed}.{hint}")

    if criterion == "earliest":
        return yen_k_timed(graph, when.timetable, src, dst, k, when.ready, when.weekday, chosen, first)
    return yen_k_routes(graph, src, dst, k, criterion, chosen, weights, first_route=first)


def search_routes(graph: Graph, source: str, destination: str,
                  criterion: str = "time",
                  modes: Union[None, str, Sequence[str]] = None,
                  k: int = 3,
                  weights: Tuple[float, float, float] = DEFAULT_WEIGHTS,
                  use_nearest_hub: bool = False,
                  when: Optional[When] = None) -> SearchResult:
    """
    find_routes() plus the "nearest big city" option.

    If use_nearest_hub is True and the origin and/or destination has no routes
    (e.g. a small town), that place is replaced by the closest big city that
    does have routes, and a Notice explains the swap. The travel between the
    small town and its big city is NOT part of the route.
    """
    _check_options(criterion, modes, k, weights)
    src, dst = _resolve_cities(graph, source, destination)
    notices: List[Notice] = []

    if use_nearest_hub and src != dst:
        swapped = {}
        for role, place in (("origin", src), ("destination", dst)):
            if graph.has_routes(place):
                continue
            hub = graph.nearest_hub(place)
            if hub is None:
                raise _no_connections(graph, place)
            swapped[role] = hub[0].name
            notices.append(Notice(place, hub[0].name, round(hub[1]), role))
        new_src, new_dst = swapped.get("origin", src), swapped.get("destination", dst)

        if new_src == new_dst:
            first = notices[0]
            if len(notices) == 2:
                msg = (f"{src} and {dst} are both closest to {new_src} (about {notices[0].km} km and "
                       f"{notices[1].km} km away), so there is no route to search between them.")
            else:
                msg = (f"{first.city} has no routes of its own and its nearest big city, {first.hub}, "
                       f"is the other end of your trip (about {first.km} km away).")
            raise SameCityError(msg)
        src, dst = new_src, new_dst

    try:
        routes = find_routes(graph, src, dst, criterion, modes, k, weights, when)
    except NoRouteError as err:
        if notices:
            used = ", ".join(f"{n.city} was replaced by {n.hub}" for n in notices)
            raise NoRouteError(f"{err} ({used}.)") from err
        raise
    return SearchResult(routes, notices)
