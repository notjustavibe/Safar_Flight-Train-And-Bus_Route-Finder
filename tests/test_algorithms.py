"""
Tests for graph.py and algorithms.py.

Part 1  a tiny hand-made graph whose answers you can verify on paper
Part 2  the real dataset: reference answers (verified by hand from the CSV)
Part 3  an INDEPENDENT brute-force check (Bellman-Ford) over every city pair
Part 4  the "nearest big city" feature
Part 5  edge cases and general properties (sorted, loop-free, validation ...)

Run with:  pytest -v
"""
from pathlib import Path

import pytest

from algorithms import (InvalidInputError, NoConnectionsError, NoRouteError, SameCityError,
                        UnknownCityError, bfs_fewest_transfers, dijkstra, find_routes,
                        parse_modes, search_routes, yen_k_routes)
from graph import TRANSFER_PENALTY_MIN, City, Edge, Graph, load_graph

DATA = Path(__file__).resolve().parent.parent / "data"
FLIGHT_TRAIN = ("flight", "train")


# ==========================================================================
# Part 1 - toy graph (verify by hand)
#
#   A-B train 100 PKR / 60 min     B-D train 100 / 60     A-C flight 500 / 50
#   C-D flight 500 / 50            B-C flight 150 / 30
# ==========================================================================
def make_toy(extra=()):
    g = Graph()
    for name in "ABCD":
        g.add_city(City(name, 0, 0))

    def add(rid, a, b, mode, cost, dur):
        g.add_route(Edge(rid, a, b, mode, "X", "S", cost, dur, 1))

    add("1", "A", "B", "train", 100, 60)
    add("2", "B", "D", "train", 100, 60)
    add("3", "A", "C", "flight", 500, 50)
    add("4", "C", "D", "flight", 500, 50)
    add("5", "B", "C", "flight", 150, 30)
    for args in extra:
        add(*args)
    return g


@pytest.fixture()
def toy():
    return make_toy()


def test_toy_cheapest(toy):
    r = dijkstra(toy, "A", "D", "cost")
    assert r.cities == ["A", "B", "D"]
    assert (r.total_cost, r.total_time) == (200, 120)          # train, train: no penalty


def test_toy_fastest(toy):
    r = dijkstra(toy, "A", "D", "time")
    assert r.cities == ["A", "C", "D"]
    assert (r.total_cost, r.total_time) == (1000, 100)         # two flights


def test_toy_transfer_penalty(toy):
    """A->B (train) then B->C (flight): 60 + 30 + 90 penalty = 180 minutes."""
    r = dijkstra(toy, "A", "C", "cost")
    assert r.cities == ["A", "B", "C"]
    assert r.total_cost == 250
    assert r.mode_changes == 1
    assert r.total_time == 60 + 30 + TRANSFER_PENALTY_MIN


def test_toy_mode_filters(toy):
    assert dijkstra(toy, "A", "D", "time", ("train",)).cities == ["A", "B", "D"]
    assert dijkstra(toy, "A", "D", "time", ("flight",)).cities == ["A", "C", "D"]
    assert dijkstra(toy, "A", "B", "cost", ("flight",)).cities == ["A", "C", "B"]


def test_bus_to_train_also_pays_the_transfer_penalty():
    """X -train-> Y -bus-> Z: 30 + 90 (mode change) + 10 = 130 minutes, cost 70."""
    g = Graph()
    for name in "XYZ":
        g.add_city(City(name, 0, 0))
    g.add_route(Edge("1", "X", "Y", "train", "T", "S", 50, 30, 1))
    g.add_route(Edge("2", "Y", "Z", "bus", "B", "S", 20, 10, 1))
    r = dijkstra(g, "X", "Z", "time")
    assert (r.total_cost, r.total_time, r.mode_changes) == (70, 30 + TRANSFER_PENALTY_MIN + 10, 1)


def test_toy_bfs_fewest_legs_breaks_tie_by_time(toy):
    """A-B-D and A-C-D both have 2 legs; A-C-D is faster (100 vs 120)."""
    r = bfs_fewest_transfers(toy, "A", "D")
    assert r.num_legs == 2 and r.transfers == 1
    assert r.cities == ["A", "C", "D"]


def test_toy_top_k_by_cost(toy):
    """
    All 4 loop-free routes A->D, by cost:
      A-B-D 200 | A-B-C-D 750 | A-C-B-D 750 (tie) | A-C-D 1000
    """
    routes = yen_k_routes(toy, "A", "D", 4, "cost")
    assert [r.total_cost for r in routes] == [200, 750, 750, 1000]
    assert routes[0].cities == ["A", "B", "D"]
    assert {tuple(r.cities) for r in routes[1:3]} == {("A", "B", "C", "D"), ("A", "C", "B", "D")}
    assert routes[3].cities == ["A", "C", "D"]


def test_toy_top_k_asks_for_more_than_exist(toy):
    # Only 4 loop-free routes exist from A to D, so asking for 10 returns 4.
    routes = yen_k_routes(toy, "A", "D", 10, "cost")
    assert len(routes) == len({r.signature for r in routes}) == 4


def test_parallel_edges_pick_best_for_each_criterion():
    """Two buses A-B: cheap+slow and dear+fast. Each criterion must pick its own."""
    g = make_toy([("7", "A", "B", "bus", 40, 200), ("8", "A", "B", "bus", 400, 20)])
    cheap = dijkstra(g, "A", "B", "cost", ("bus",))
    fast = dijkstra(g, "A", "B", "time", ("bus",))
    assert (cheap.total_cost, cheap.total_time) == (40, 200)
    assert (fast.total_cost, fast.total_time) == (400, 20)


def test_alternatives_differ_in_cities_or_modes_not_just_brand():
    """3 bus brands on the same pair must not fill the top-K with look-alikes."""
    g = make_toy([("7", "A", "B", "bus", 90, 61), ("8", "A", "B", "bus", 95, 62), ("9", "A", "B", "bus", 99, 63)])
    routes = yen_k_routes(g, "A", "B", 5, "cost")
    shape = [tuple((l.source, l.target, l.mode) for l in r.legs) for r in routes]
    assert len(shape) == len(set(shape))


# ==========================================================================
# Part 2 - real dataset, reference answers
# ==========================================================================
@pytest.fixture(scope="module")
def pk():
    return load_graph(DATA / "cities.csv", DATA / "routes.csv")


def test_dataset_loads(pk):
    from collections import Counter
    assert pk.city_count == 35
    counts = Counter(e.mode for e in pk.unique_routes())
    assert counts == {"flight": 31, "train": 34, "bus": 98}
    assert pk.route_count == 163
    assert len({e.carrier for e in pk.unique_routes() if e.mode == "bus"}) == 6


@pytest.mark.parametrize("src, dst, criterion, modes, cost, time", [
    # flight + train only (the original dataset)
    ("Karachi", "Peshawar", "time", FLIGHT_TRAIN, 28100, 122),
    ("Karachi", "Peshawar", "cost", FLIGHT_TRAIN, 4900, 1516),
    ("Larkana", "Sialkot City", "time", FLIGHT_TRAIN, 42700, 397),
    ("Larkana", "Sialkot City", "cost", ("train",), 4250, 1279),
    ("Skardu", "Karachi", "time", FLIGHT_TRAIN, 45300, 202),
    ("Gwadar", "Lahore", "cost", FLIGHT_TRAIN, 19950, 1315),
    ("Quetta", "Chitral", "time", FLIGHT_TRAIN, 36100, 166),
    # with buses (verified by hand from routes.csv rows R071, R069, R131, R160, R074, R134, R010, R009)
    ("Karachi", "Lahore", "cost", None, 3750, 1571),                  # Road Master economy bus beats the train (3950)
    ("Karachi", "Lahore", "time", ("bus",), 5500, 1242),              # Faisal Movers executive coach
    ("Gwadar", "Lahore", "cost", None, 6500, 2683),                   # 2750 + 3750; bus to bus: no penalty
    ("Skardu", "Karachi", "cost", None, 5900, 2439),                  # 1800 + 4100
    ("Larkana", "Sialkot City", "time", None, 42800, 383),            # 103 + 90 (bus->flight) + 67 + 123
])
def test_reference_answers(pk, src, dst, criterion, modes, cost, time):
    best = find_routes(pk, src, dst, criterion, modes, k=1)[0]
    assert (best.total_cost, best.total_time) == (cost, time)


def test_bfs_and_dijkstra_agree_on_leg_count(pk):
    """Dijkstra with 'transfers' weights must find the same leg count as BFS."""
    cities = [c for c in pk.cities if pk.has_routes(c)]
    for s in cities[:10]:
        for t in cities[10:22]:
            for modes in (("flight", "train", "bus"), ("train",), ("bus", "flight")):
                a = bfs_fewest_transfers(pk, s, t, modes)
                b = dijkstra(pk, s, t, "transfers", modes)
                assert (a is None) == (b is None)
                if a:
                    assert a.num_legs == b.num_legs
                    assert a.total_time == b.total_time


# ==========================================================================
# Part 3 - independent brute force: Bellman-Ford over (city, last_mode) states
# It never collapses parallel edges and shares no code with dijkstra().
# ==========================================================================
def bellman_ford_all_targets(graph, source, criterion, modes):
    INF = float("inf")
    dist = {(source, None): 0}
    changed = True
    while changed:
        changed = False
        for (city, last), d in list(dist.items()):
            for e in graph.neighbors(city, modes):
                pen = TRANSFER_PENALTY_MIN if last and last != e.mode else 0
                w = e.cost if criterion == "cost" else e.duration + pen
                state = (e.target, e.mode)
                if d + w < dist.get(state, INF):
                    dist[state] = d + w
                    changed = True
    best = {}
    for (city, _), d in dist.items():
        best[city] = min(best.get(city, INF), d)
    return best


@pytest.mark.parametrize("modes", [("flight", "train", "bus"), ("flight", "train"), ("train", "bus")])
@pytest.mark.parametrize("criterion", ["cost", "time"])
def test_dijkstra_matches_bellman_ford_for_every_city_pair(pk, criterion, modes):
    cities = [c for c in pk.cities if pk.has_routes(c)]
    checked = 0
    for s in cities:
        reference = bellman_ford_all_targets(pk, s, criterion, modes)
        for t in cities:
            if s == t:
                continue
            route = dijkstra(pk, s, t, criterion, modes)
            if t not in reference:
                assert route is None
                continue
            got = route.total_cost if criterion == "cost" else route.total_time
            assert got == reference[t], f"{s} -> {t} ({criterion}, {modes})"
            checked += 1
    assert checked > 300


# ==========================================================================
# Part 4 - nearest big city
# ==========================================================================
@pytest.mark.parametrize("town, hub, km", [
    ("Charsadda", "Peshawar", 21), ("Shabqadar", "Peshawar", 22), ("Masho Khel", "Peshawar", 13),
    ("Eminabad", "Gujranwala", 15), ("Cantonment", "Lahore", 5), ("Kotla Qasim Khan", "Sialkot City", 60),
])
def test_nearest_hub(pk, town, hub, km):
    city, dist = pk.nearest_hub(town)
    assert city.name == hub and round(dist) == km


def test_hub_must_be_big_and_connected(pk):
    # Larkana (490,000) is just under the 500,000 limit, so it is never chosen as a hub.
    hubs = {pk.nearest_hub(c)[0].name for c in pk.cities if not pk.has_routes(c)}
    assert all(pk.cities[h].population >= 500_000 and pk.has_routes(h) for h in hubs)


def test_town_without_routes_is_rejected_with_a_suggestion(pk):
    with pytest.raises(NoConnectionsError) as info:
        find_routes(pk, "Charsadda", "Karachi")
    assert info.value.hub == "Peshawar" and info.value.km == 21
    assert "nearest big city is Peshawar" in str(info.value)
    with pytest.raises(NoRouteError):                    # it is also a NoRouteError
        find_routes(pk, "Karachi", "Eminabad")


def test_search_with_nearest_hub_for_origin(pk):
    result = search_routes(pk, "Charsadda", "Karachi", "cost", None, 2, use_nearest_hub=True)
    assert [(n.city, n.hub, n.km, n.role) for n in result.notices] == [("Charsadda", "Peshawar", 21, "origin")]
    assert all(r.cities[0] == "Peshawar" and r.cities[-1] == "Karachi" for r in result.routes)


def test_search_with_nearest_hub_for_destination_and_both(pk):
    r = search_routes(pk, "Karachi", "Cantonment", use_nearest_hub=True)
    assert r.notices[0].role == "destination" and r.routes[0].cities[-1] == "Lahore"
    both = search_routes(pk, "Charsadda", "Eminabad", use_nearest_hub=True)
    assert [n.role for n in both.notices] == ["origin", "destination"]
    assert both.routes[0].cities[0] == "Peshawar" and both.routes[0].cities[-1] == "Gujranwala"


def test_nearest_hub_same_city_cases(pk):
    with pytest.raises(SameCityError) as info:
        search_routes(pk, "Charsadda", "Shabqadar", use_nearest_hub=True)   # both closest to Peshawar
    assert "both closest to Peshawar" in str(info.value)
    with pytest.raises(SameCityError):
        search_routes(pk, "Charsadda", "Peshawar", use_nearest_hub=True)    # destination IS the hub
    with pytest.raises(SameCityError):
        search_routes(pk, "Lahore", "Cantonment", use_nearest_hub=True)     # origin IS the hub


def test_flag_does_nothing_for_connected_cities(pk):
    a = search_routes(pk, "Karachi", "Lahore", "cost", None, 3, use_nearest_hub=True)
    b = find_routes(pk, "Karachi", "Lahore", "cost", None, 3)
    assert a.notices == [] and [r.signature for r in a.routes] == [r.signature for r in b]


def test_no_route_after_swap_mentions_the_swap(pk):
    with pytest.raises(NoRouteError) as info:
        search_routes(pk, "Charsadda", "Gwadar", "cost", ("train",), 1, use_nearest_hub=True)
    assert "Charsadda was replaced by Peshawar" in str(info.value)


# ==========================================================================
# Part 5 - edge cases and properties
# ==========================================================================
def test_same_city(pk):
    with pytest.raises(SameCityError):
        find_routes(pk, "Peshawar", "Peshawar")


def test_unknown_city(pk):
    with pytest.raises(UnknownCityError):
        find_routes(pk, "Atlantis", "Lahore")
    with pytest.raises(UnknownCityError):
        search_routes(pk, "Lahore", "Atlantis", use_nearest_hub=True)


def test_city_lookup_is_case_insensitive(pk):
    assert find_routes(pk, "  lAhOrE ", "KARACHI", k=1)[0].cities[0] == "Lahore"


def test_mode_filter_disconnects_graph(pk):
    with pytest.raises(NoRouteError) as info:
        find_routes(pk, "Gwadar", "Lahore", "cost", "train")
    assert "also allow flights or buses" in str(info.value)       # friendly hint
    with pytest.raises(NoRouteError):
        find_routes(pk, "Larkana", "Lahore", "time", "flight")


def test_parse_modes():
    assert parse_modes(None) == parse_modes("all") == ("flight", "train", "bus")
    assert parse_modes("bus,flight") == ("flight", "bus")           # canonical order
    assert parse_modes(["train", "train"]) == ("train",)
    for bad in ("teleport", [], "", ["flight", "boat"]):
        with pytest.raises(InvalidInputError):
            parse_modes(bad)


@pytest.mark.parametrize("kwargs", [
    {"criterion": "cheapest"}, {"modes": "hovercraft"}, {"modes": []}, {"k": 0}, {"k": 11}, {"weights": (-1, 1, 1)},
])
def test_invalid_options(pk, kwargs):
    with pytest.raises(InvalidInputError):
        find_routes(pk, "Lahore", "Karachi", **kwargs)


@pytest.mark.parametrize("criterion", ["cost", "time", "transfers", "balanced"])
def test_top_k_properties(pk, criterion):
    routes = find_routes(pk, "Karachi", "Islamabad", criterion, None, k=5)
    assert 1 <= len(routes) <= 5
    # unique, loop-free, start/end correct
    assert len({r.signature for r in routes}) == len(routes)
    for r in routes:
        assert len(set(r.cities)) == len(r.cities)
        assert r.cities[0] == "Karachi" and r.cities[-1] == "Islamabad"
    # alternatives differ in cities or modes, not only in the operator
    shapes = [tuple((l.source, l.target, l.mode) for l in r.legs) for r in routes]
    assert len(set(shapes)) == len(shapes)
    # sorted by the chosen criterion
    key = {"cost": lambda r: r.total_cost, "time": lambda r: r.total_time,
           "transfers": lambda r: r.num_legs,
           "balanced": lambda r: r.total_cost + 15 * r.total_time + 400 * r.num_legs}[criterion]
    keys = [key(r) for r in routes]
    assert keys == sorted(keys)


def test_best_route_is_never_beaten_by_alternatives(pk):
    best, *others = find_routes(pk, "Quetta", "Sialkot City", "cost", None, k=4)
    assert all(best.total_cost <= o.total_cost for o in others)
