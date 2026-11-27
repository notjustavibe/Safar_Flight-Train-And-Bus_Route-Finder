"""
Tests for timetables, travel classes and the Flask pages.

Part 1  fare classes (multipliers, rounding, sleeper rule, class graphs)
Part 2  timetable loading and itinerary scheduling (connection times, next day, weekly flights)
Part 3  earliest arrival checked against an INDEPENDENT brute force on every city pair
Part 4  the web pages and JSON API (with a fixed clock)
"""
from datetime import datetime
from pathlib import Path

import pytest

from algorithms import When, find_routes
from app import PKT, create_app
from fares import TIERS, load_fares, round_fare
from graph import TRANSFER_PENALTY_MIN, City, Edge, Graph, Route, load_graph
from timetable import (DAY, MIN_CONNECTION, Departure, Timetable, earliest_arrival, load_timetable,
                       parse_days, schedule_route, yen_k_timed)

DATA = Path(__file__).resolve().parent.parent / "data"
ALL = ("flight", "train", "bus")


@pytest.fixture(scope="module")
def pk():
    return load_graph(DATA / "cities.csv", DATA / "routes.csv")


@pytest.fixture(scope="module")
def tt(pk):
    return load_timetable(DATA / "timetable.csv", pk)


@pytest.fixture(scope="module")
def fares():
    return load_fares(DATA / "fare_classes.csv")


# ==========================================================================
# Part 1 - fare classes
# ==========================================================================
def test_every_mode_has_three_search_classes(fares):
    for mode in ALL:
        names = [fares.tier_class(mode, t).name for t in TIERS]
        assert len(set(names)) == 3
    assert fares.tier_class("train", "premium").name == "AC Standard"
    assert fares.tier_class("bus", "business").name == "Business"


def test_fares_rise_with_class_and_round_to_50(fares, pk):
    for edge in pk.unique_routes():
        prices = [fares.tier_class(edge.mode, t).price(edge.cost) for t in ("economy", "premium", "business")]
        assert prices == sorted(prices) and prices[0] < prices[2]
        assert all(p % 50 == 0 for p in prices)
    assert round_fare(1024) == 1000 and round_fare(1026) == 1050


def test_sleeper_only_on_long_train_legs(fares, pk):
    long_leg = next(e for e in pk.unique_routes() if e.mode == "train" and e.duration >= 480)
    short_leg = next(e for e in pk.unique_routes() if e.mode == "train" and e.duration < 480)
    assert "AC Sleeper" in [c.name for c in fares.classes_for(long_leg)]
    assert "AC Sleeper" not in [c.name for c in fares.classes_for(short_leg)]


def test_class_graph_scales_costs_without_touching_the_original(pk, fares):
    biz = pk.with_costs(lambda e: fares.tier_class(e.mode, "business").price(e.cost))
    a = find_routes(pk, "Karachi", "Lahore", "cost", None, 1)[0]
    b = find_routes(biz, "Karachi", "Lahore", "cost", None, 1)[0]
    assert b.total_cost > a.total_cost
    assert pk.edge_by_key(a.legs[0].key).cost == a.legs[0].cost     # original unchanged


# ==========================================================================
# Part 2 - timetable and scheduling
# ==========================================================================
def test_every_directed_edge_has_departures(pk, tt):
    for edge in pk.unique_routes():
        assert tt.departures(edge) and tt.departures(edge.reversed())
    assert tt.count > 1000


def test_parse_days():
    assert parse_days("Daily") == frozenset(range(7))
    assert parse_days("Mon Wed Fri") == frozenset({0, 2, 4})
    with pytest.raises(ValueError):
        parse_days("Funday")


def make_line():
    """A --train 60--> B --flight 60--> C, with hand-made departures."""
    g = Graph()
    for n in "ABC":
        g.add_city(City(n, 0, 0))
    ab = Edge("1", "A", "B", "train", "X", "S", 100, 60, 1)
    bc = Edge("2", "B", "C", "flight", "X", "S", 500, 60, 1)
    g.add_route(ab, bidirectional=False)
    g.add_route(bc, bidirectional=False)
    tt = Timetable()
    every = frozenset(range(7))
    for m in (8 * 60, 12 * 60):
        tt.add("1", "A", Departure(m, every, "T"))
    tt.add("2", "B", Departure(10 * 60, every, "F1"))
    tt.add("2", "B", Departure(10 * 60 + 29, every, "F2"))
    tt.add("2", "B", Departure(10 * 60 + 31, every, "F3"))
    tt.finish()
    return g, tt, ab, bc


def test_schedule_respects_mode_change_connection_time():
    g, tt, ab, bc = make_line()
    plan = schedule_route(tt, Route((ab, bc)), ready=7 * 60, weekday0=0)
    # train 08:00-09:00, then 90 min to change mode: first flight at or after 10:30 is 10:31
    assert plan.legs[0].depart == 8 * 60
    assert plan.legs[1].depart == 10 * 60 + 31
    assert plan.legs[1].wait == 91 and plan.legs[1].connection == TRANSFER_PENALTY_MIN
    assert plan.journey == plan.arrive - 8 * 60


def test_schedule_rolls_over_to_the_next_day():
    g, tt, ab, bc = make_line()
    plan = schedule_route(tt, Route((ab,)), ready=13 * 60, weekday0=0)
    assert plan.depart == DAY + 8 * 60          # tomorrow's 08:00


def test_weekly_service_waits_for_its_day():
    g = Graph()
    g.add_city(City("A", 0, 0)); g.add_city(City("B", 0, 0))
    e = Edge("1", "A", "B", "flight", "X", "S", 1, 60, 1)
    g.add_route(e, bidirectional=False)
    tt = Timetable()
    tt.add("1", "A", Departure(9 * 60, frozenset({2}), "W"))   # Wednesdays only
    tt.finish()
    plan = schedule_route(tt, Route((e,)), ready=0, weekday0=0)  # day 0 is a Monday
    assert plan.depart == 2 * DAY + 9 * 60


def test_same_mode_connection_time():
    g = Graph()
    for n in "ABC":
        g.add_city(City(n, 0, 0))
    e1 = Edge("1", "A", "B", "bus", "X", "S", 1, 60, 1)
    e2 = Edge("2", "B", "C", "bus", "X", "S", 1, 60, 1)
    g.add_route(e1, False); g.add_route(e2, False)
    tt = Timetable()
    tt.add("1", "A", Departure(0, frozenset(range(7)), ""))
    tt.add("2", "B", Departure(60 + MIN_CONNECTION["bus"] - 1, frozenset(range(7)), "too early"))
    tt.add("2", "B", Departure(60 + MIN_CONNECTION["bus"], frozenset(range(7)), "ok"))
    tt.finish()
    plan = schedule_route(tt, Route((e1, e2)), 0, 0)
    assert plan.legs[1].number == "ok"


# ==========================================================================
# Part 3 - earliest arrival vs an independent brute force
# ==========================================================================
def brute_force_earliest(g, tt, src, dst, ready, weekday, modes):
    """
    Label-correcting search (Bellman-Ford style): keep relaxing every state until
    nothing improves. No heap, no ordering assumptions, so it does not rely on the
    FIFO argument that justifies Dijkstra.
    """
    from timetable import connection_time
    best = {(src, None): ready}
    changed = True
    while changed:
        changed = False
        for (city, last), t in list(best.items()):
            for e in g.neighbors(city, modes):
                nxt = tt.next_departure(e, t + connection_time(last, e.mode), weekday)
                if nxt is None:
                    continue
                arr = nxt[0] + e.duration
                if arr < best.get((e.target, e.mode), float("inf")):
                    best[(e.target, e.mode)] = arr
                    changed = True
    arrivals = [t for (c, _), t in best.items() if c == dst]
    return min(arrivals) if arrivals else None


@pytest.mark.parametrize("ready,weekday,modes", [(6 * 60, 0, ALL), (21 * 60, 4, ALL), (9 * 60, 6, ("train", "bus"))])
def test_earliest_arrival_matches_brute_force_for_every_pair(pk, tt, ready, weekday, modes):
    cities = [c for c in pk.cities if pk.has_routes(c)]
    for src in cities:
        for dst in cities:
            if src == dst:
                continue
            route = earliest_arrival(pk, tt, src, dst, ready, weekday, modes)
            expected = brute_force_earliest(pk, tt, src, dst, ready, weekday, modes)
            if expected is None:
                assert route is None
                continue
            plan = schedule_route(tt, route, ready, weekday)
            assert plan.arrive == expected, (src, dst)


def test_timed_alternatives_are_sorted_distinct_and_loop_free(pk, tt):
    routes = yen_k_timed(pk, tt, "Karachi", "Peshawar", 5, 8 * 60, 4, ALL)
    assert len(routes) == 5
    arrivals = [schedule_route(tt, r, 8 * 60, 4).arrive for r in routes]
    assert arrivals == sorted(arrivals)
    links = {tuple((e.source, e.target, e.mode) for e in r.legs) for r in routes}
    assert len(links) == 5
    for r in routes:
        assert len(set(r.cities)) == len(r.cities)


def test_find_routes_earliest_needs_a_timetable(pk):
    from algorithms import InvalidInputError
    with pytest.raises(InvalidInputError):
        find_routes(pk, "Karachi", "Lahore", "earliest")


def test_leaving_later_never_arrives_earlier(pk, tt):
    """FIFO property on the real data."""
    prev = 0
    for hour in range(0, 24, 2):
        r = earliest_arrival(pk, tt, "Quetta", "Islamabad", hour * 60, 2, ALL)
        arr = schedule_route(tt, r, hour * 60, 2).arrive
        assert arr >= prev
        prev = arr


# ==========================================================================
# Part 4 - web pages and API
# ==========================================================================
@pytest.fixture(scope="module")
def client():
    fixed = datetime(2026, 12, 2, 10, 7, tzinfo=PKT)       # a Wednesday morning
    return create_app(DATA, clock=lambda: fixed).test_client()


@pytest.mark.parametrize("url", [
    "/", "/timetable", "/timetable?city=Skardu&mode=flight", "/timetable?city=Charsadda",
    "/search?source=Karachi&destination=Peshawar",
    "/search?source=Lahore&destination=Karachi&modes=train&fare_class=business",
    "/search?source=Karachi&destination=Lahore&criterion=balanced&date=2026-12-24&time=22:00",
    "/search?source=Charsadda&destination=Lahore&nearby=1",
])
def test_pages_render(client, url):
    assert client.get(url).status_code == 200


@pytest.mark.parametrize("url,status", [
    ("/search?source=Karachi&destination=Lahore&date=24-12-2026", 400),
    ("/search?source=Karachi&destination=Lahore&time=25:00", 400),
    ("/search?source=Karachi&destination=Lahore&fare_class=first", 400),
    ("/search?source=Gwadar&destination=Lahore&modes=train", 404),
    ("/timetable?city=Atlantis", 400),
])
def test_bad_input_is_explained(client, url, status):
    assert client.get(url).status_code == status


def test_api_route_has_itinerary_and_class_fares(client):
    data = client.get("/api/route?source=Karachi&destination=Lahore&time=07:00&fare_class=premium").get_json()
    assert data["ok"] and data["time"] == "07:00" and data["date"] == "2026-12-02"
    for route in data["routes"]:
        it = route["itinerary"]
        assert it["depart"] >= 7 * 60 and it["arrive"] > it["depart"]
        for leg in route["legs"]:
            assert leg["class_name"] in [f["name"] for f in leg["fares"]]
            assert len(leg["fares"]) >= 3


def test_default_time_is_now_rounded_up(client):
    data = client.get("/api/route?source=Karachi&destination=Lahore").get_json()
    assert data["time"] == "10:15"


def test_api_timetable_is_sorted_and_respects_days(client):
    data = client.get("/api/timetable?city=Peshawar&mode=flight&to=Chitral&date=2026-12-02").get_json()
    days = {r["days"] for r in data["rows"]}
    assert all(d == "Daily" or "Wed" in d for d in days)   # 2 Dec 2026 is a Wednesday
    board = client.get("/api/timetable?city=Lahore").get_json()
    minutes = [r["minute"] for r in board["rows"]]
    assert minutes == sorted(minutes) and len(minutes) > 50
