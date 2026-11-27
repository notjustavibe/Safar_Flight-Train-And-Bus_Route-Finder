"""
app.py - Flask frontend for the Flight, Train & Bus Route Finder.

Pages
  GET /             search form, travel classes, example searches
  GET /search       results: ranked routes with a timed itinerary for each
  GET /timetable    departures board for one city on one date

JSON
  GET /api/route      same query parameters as /search
  GET /api/timetable  same query parameters as /timetable
  GET /api/cities

Query parameters (/search and /api/route)
  source, destination   city names
  modes                 flight / train / bus (repeat or comma-separate; default all)
  criterion             earliest | time | cost | transfers | balanced
  k                     number of routes (1-10)
  date                  YYYY-MM-DD travel date (default: today in Pakistan)
  time                  HH:MM, ready to leave from (default: now if today, else 06:00)
  fare_class            economy | premium | business (default economy)
  nearby                1 = use the nearest big city for a place that has no routes
  alpha, beta, gamma    weights for criterion=balanced

Run:  python app.py      then open http://127.0.0.1:5000
Deploy on Vercel: see the README (app.py exposes `app`; static files are in public/static).
"""

from datetime import date, datetime, timedelta, timezone
from pathlib import Path

from flask import Flask, jsonify, render_template, request, url_for

from algorithms import (ALL_MODES, DEFAULT_WEIGHTS, InvalidInputError, NoConnectionsError,
                        NoRouteError, RouteFinderError, When, parse_modes, search_routes)
from fares import TIER_LABELS, TIERS, load_fares
from graph import TRANSFER_PENALTY_MIN, Graph, Route, load_graph
from timetable import DAY, DAY_NAMES, MIN_CONNECTION, load_timetable, schedule_route

BASE_DIR = Path(__file__).resolve().parent
PKT = timezone(timedelta(hours=5))          # Pakistan Standard Time, no daylight saving

CRITERIA_LABELS = {
    "earliest": "Earliest arrival",
    "time": "Shortest travel time",
    "cost": "Lowest fare",
    "transfers": "Fewest changes",
    "balanced": "Balanced",
}
CRITERIA_HELP = [
    ("Earliest arrival", "Uses the timetable. Finds the trip that gets you there first if you leave at the "
                         "time you choose, waiting times included."),
    ("Shortest travel time", "Least time on board plus the transfer allowance, whatever the time of day."),
    ("Lowest fare", "Lowest total fare in the class you pick. Ties go to the faster route."),
    ("Fewest changes", "Fewest separate vehicles. Ties go to the faster route."),
    ("Balanced", "One score from fare, time and number of legs. You can set how much each counts."),
]
EXAMPLES = [
    {"params": {"source": "Karachi", "destination": "Islamabad", "criterion": "earliest"},
     "title": "Karachi to Islamabad", "note": "Earliest arrival, all modes"},
    {"params": {"source": "Lahore", "destination": "Karachi", "modes": "train", "criterion": "earliest",
                "fare_class": "business"},
     "title": "Lahore to Karachi by train", "note": "AC Business, overnight"},
    {"params": {"source": "Peshawar", "destination": "Multan", "modes": "bus", "criterion": "cost"},
     "title": "Peshawar to Multan by coach", "note": "Lowest fare"},
    {"params": {"source": "Skardu", "destination": "Karachi", "criterion": "earliest"},
     "title": "Skardu to Karachi", "note": "Mountain flight, then onward"},
    {"params": {"source": "Charsadda", "destination": "Lahore", "nearby": "1"},
     "title": "Charsadda to Lahore", "note": "Starts from the nearest big city"},
]
ALGORITHM_NOTE = {
    "earliest": "Time-dependent Dijkstra on the timetable, alternatives by Yen's algorithm",
    "time": "Dijkstra with a min-heap, alternatives by Yen's algorithm",
    "cost": "Dijkstra with a min-heap, alternatives by Yen's algorithm",
    "balanced": "Dijkstra on a weighted score, alternatives by Yen's algorithm",
    "transfers": "Breadth-first search, alternatives by Yen's algorithm",
}
MODE_LABELS = {"flight": "Flight", "train": "Train", "bus": "Coach"}


def now_pkt() -> datetime:
    return datetime.now(PKT)


def create_app(data_dir: Path = BASE_DIR / "data", clock=now_pkt) -> Flask:
    """`clock` returns the current time in Pakistan; tests pass a fixed one."""
    # Static files live in public/static: Vercel serves public/** from its CDN at the same
    # /static/... URLs, and Flask serves the same folder when you run the app locally.
    app = Flask(__name__, static_folder=str(BASE_DIR / "public" / "static"), static_url_path="/static")
    data_dir = Path(data_dir)
    graph: Graph = load_graph(data_dir / "cities.csv", data_dir / "routes.csv")
    fares = load_fares(data_dir / "fare_classes.csv")
    timetable = load_timetable(data_dir / "timetable.csv", graph)
    # One graph per class: same structure, fares already multiplied. O(E) each, built once.
    graphs = {tier: graph.with_costs(lambda e, t=tier: fares.tier_class(e.mode, t).price(e.cost))
              for tier in TIERS}
    app.config.update(GRAPH=graph, FARES=fares, TIMETABLE=timetable)

    # ---------------- template filters ----------------
    @app.template_filter("hm")
    def minutes_to_hm(minutes) -> str:
        """135 -> '2h 15m'"""
        h, m = divmod(int(minutes), 60)
        return f"{h}h {m:02d}m" if h else f"{m}m"

    @app.template_filter("pkr")
    def pkr(amount) -> str:
        return f"Rs {int(amount):,}"

    @app.template_filter("clock")
    def clock_filter(minute) -> str:
        m = int(minute) % DAY
        return f"{m // 60:02d}:{m % 60:02d}"

    @app.template_filter("dayplus")
    def dayplus(minute) -> int:
        return int(minute) // DAY

    # ---------------- helpers ----------------
    def today() -> date:
        return clock().date()

    def nice_date(d: date) -> str:
        return f"{DAY_NAMES[d.weekday()]} {d.day} {d.strftime('%b')}"

    def default_time(d: date) -> str:
        if d != today():
            return "06:00"
        now = clock()
        m = ((now.hour * 60 + now.minute + 14) // 15) * 15
        return "23:45" if m >= DAY else f"{m // 60:02d}:{m % 60:02d}"

    def parse_when(args) -> dict:
        raw_date = (args.get("date") or "").strip()
        try:
            d = date.fromisoformat(raw_date) if raw_date else today()
        except ValueError:
            raise InvalidInputError("Travel date must look like 2026-12-01.")
        raw_time = (args.get("time") or "").strip() or default_time(d)
        try:
            h, m = (int(x) for x in raw_time.split(":"))
            if not (0 <= h < 24 and 0 <= m < 60):
                raise ValueError
        except ValueError:
            raise InvalidInputError("Departure time must look like 08:30.")
        return {"date": d, "time": f"{h:02d}:{m:02d}", "ready": h * 60 + m}

    def city_options():
        options = []
        for c in sorted(graph.cities.values(), key=lambda c: c.name):
            label = c.name
            if not graph.has_routes(c.name):
                hub = graph.nearest_hub(c.name)
                label += f" (via {hub[0].name})" if hub else " (no routes)"
            options.append({"name": c.name, "label": label, "has_routes": graph.has_routes(c.name),
                            "code": c.airport_code})
        return options

    def read_modes(args):
        raw = [part for value in args.getlist("modes") for part in value.split(",") if part.strip()]
        return parse_modes(raw or None)

    def parse_args(args) -> dict:
        try:
            k = int(args.get("k", 3))
            weights = (float(args.get("alpha", DEFAULT_WEIGHTS[0])),
                       float(args.get("beta", DEFAULT_WEIGHTS[1])),
                       float(args.get("gamma", DEFAULT_WEIGHTS[2])))
        except ValueError:
            raise InvalidInputError("Number of routes and score weights must be numbers.")
        fare_class = args.get("fare_class", "economy")
        if fare_class not in TIERS:
            raise InvalidInputError(f"Class must be one of: {', '.join(TIERS)}.")
        nearby = (args.getlist("nearby") or ["0"])[-1] in ("1", "true", "on")
        return {"source": args.get("source", "").strip(), "destination": args.get("destination", "").strip(),
                "modes": read_modes(args), "criterion": args.get("criterion", "earliest"),
                "k": k, "weights": weights, "nearby": nearby, "fare_class": fare_class,
                **parse_when(args)}

    def run_search(params):
        when = When(timetable, params["ready"], params["date"].weekday())
        return search_routes(graphs[params["fare_class"]], params["source"], params["destination"],
                             params["criterion"], params["modes"], params["k"], params["weights"],
                             params["nearby"], when)

    def route_payload(route: Route, params: dict) -> dict:
        """Route + timed itinerary + every class fare for each leg."""
        data = route.to_dict()
        start = params["date"]
        weekday = start.weekday()
        plan = schedule_route(timetable, route, params["ready"], weekday)
        tier = params["fare_class"]
        for i, leg in enumerate(data["legs"]):
            edge = route.legs[i]
            base = graph.edge_by_key(edge.key)
            a, b = graph.cities[leg["from"]], graph.cities[leg["to"]]
            leg["from_pos"], leg["to_pos"] = [a.lat, a.lng], [b.lat, b.lng]
            leg["mode_label"] = MODE_LABELS[leg["mode"]]
            leg["class_name"] = fares.tier_class(edge.mode, tier).name
            leg["fares"] = fares.fares_for(base, base.cost)
            leg["from_code"], leg["to_code"] = a.airport_code, b.airport_code
            if plan:
                t = plan.legs[i]
                day = t.depart // DAY
                leg.update(depart=t.depart, arrive=t.arrive, number=t.number, wait=t.wait,
                           connection=t.connection,
                           depart_date=nice_date(start + timedelta(days=day)),
                           arrive_date=nice_date(start + timedelta(days=t.arrive // DAY)),
                           others=[{"clock": d.clock, "number": d.number, "chosen": d.number == t.number
                                    and d.minute == t.depart % DAY}
                                   for d in timetable.departures_on(base, (weekday + day) % 7)])
        if plan:
            data["itinerary"] = {"depart": plan.depart, "arrive": plan.arrive, "journey": plan.journey,
                                 "waiting": plan.waiting,
                                 "depart_date": nice_date(start + timedelta(days=plan.depart // DAY)),
                                 "arrive_date": nice_date(start + timedelta(days=plan.arrive // DAY)),
                                 "arrive_day": plan.arrive // DAY - plan.depart // DAY,
                                 "starts_later": plan.depart // DAY}
        data["modes"] = sorted({leg["mode"] for leg in data["legs"]}, key=ALL_MODES.index)
        return data

    def notice_payload(notice) -> dict:
        data = notice.to_dict()
        data["city_pos"] = [graph.cities[notice.city].lat, graph.cities[notice.city].lng]
        data["hub_pos"] = [graph.cities[notice.hub].lat, graph.cities[notice.hub].lng]
        return data

    def page_context(**extra) -> dict:
        t = today()
        defaults = {"source": "", "destination": "", "modes": list(ALL_MODES), "criterion": "earliest",
                    "k": 3, "nearby": True, "alpha": DEFAULT_WEIGHTS[0], "beta": DEFAULT_WEIGHTS[1],
                    "gamma": DEFAULT_WEIGHTS[2], "fare_class": "economy", "date": t.isoformat(),
                    "time": default_time(t)}
        form = {**defaults, **extra.pop("form", {})}
        return {"cities": city_options(), "form": form, "criteria": CRITERIA_LABELS,
                "tiers": TIER_LABELS, "today": t.isoformat(),
                "max_date": (t + timedelta(days=180)).isoformat(),
                "stats": {"cities": graph.city_count, "routes": graph.route_count,
                          "departures": timetable.count},
                "penalty": TRANSFER_PENALTY_MIN, "min_connection": MIN_CONNECTION,
                "examples": EXAMPLES, "criteria_help": CRITERIA_HELP, "all_modes": ALL_MODES,
                "mode_labels": MODE_LABELS, "fare_overview": fares.overview(),
                "tier_names": {m: {tier: fares.tier_class(m, tier).name for tier in TIERS} for m in ALL_MODES},
                "active": extra.pop("active", "plan"), **extra}

    def status_for(err: RouteFinderError) -> int:
        return 404 if isinstance(err, NoRouteError) else 400

    def retry_with_nearest(err: NoConnectionsError):
        if not err.hub:
            return None
        query = request.args.to_dict(flat=False)
        query["nearby"] = ["1"]
        return url_for("search", **{k: v if len(v) > 1 else v[0] for k, v in query.items()})

    def form_values(params: dict) -> dict:
        a, b, g = params["weights"]
        return {**params, "alpha": a, "beta": b, "gamma": g, "date": params["date"].isoformat()}

    # ---------------- departures board ----------------
    def board(args) -> dict:
        city = graph.resolve_city(args.get("city", "") or "Karachi")
        if city is None:
            raise InvalidInputError(f"Unknown city: '{args.get('city')}'.")
        when = parse_when({"date": args.get("date", ""), "time": args.get("time") or "00:00"})
        mode = args.get("mode", "all")
        if mode != "all" and mode not in ALL_MODES:
            raise InvalidInputError("Mode must be all, flight, train or bus.")
        to = graph.resolve_city(args.get("to", "")) if args.get("to") else None
        weekday = when["date"].weekday()
        rows = []
        for edge in graph.neighbors(city, None if mode == "all" else (mode,)):
            if to and edge.target != to:
                continue
            for dep in timetable.departures_on(edge, weekday):
                rows.append({"minute": dep.minute, "clock": dep.clock, "number": dep.number,
                             "to": edge.target, "mode": edge.mode, "mode_label": MODE_LABELS[edge.mode],
                             "carrier": edge.carrier, "service": edge.service, "duration": edge.duration,
                             "arrive": dep.minute + edge.duration, "days": dep.days_label,
                             "fares": [{"name": c.name, "price": c.price(edge.cost)}
                                       for c in fares.classes_for(edge)]})
        rows.sort(key=lambda r: (r["minute"], r["to"]))
        is_today = when["date"] == today()
        now_min = clock().hour * 60 + clock().minute if is_today else -1
        has_routes = graph.has_routes(city)
        destinations = sorted({e.target for e in graph.neighbors(city)})
        return {"city": city, "date": when["date"], "date_label": nice_date(when["date"]), "mode": mode,
                "to": to or "", "rows": rows, "now": now_min, "is_today": is_today,
                "has_routes": has_routes, "destinations": destinations,
                "hub": None if has_routes else graph.nearest_hub(city)}

    # ---------------- pages ----------------
    @app.route("/")
    def index():
        data = board({"city": "Karachi"})
        upcoming = [r for r in data["rows"] if r["minute"] >= data["now"]][:6]
        soon = {"city": data["city"], "rows": upcoming, "tomorrow": (today() + timedelta(days=1)).isoformat()}
        return render_template("index.html", **page_context(soon=soon))

    @app.route("/search")
    def search():
        form = {}
        try:
            params = parse_args(request.args)
            form = form_values(params)
            result = run_search(params)
        except RouteFinderError as err:
            kept = form or {
                "source": request.args.get("source", ""), "destination": request.args.get("destination", ""),
                "criterion": request.args.get("criterion", "earliest"),
                "nearby": (request.args.getlist("nearby") or ["0"])[-1] in ("1", "true", "on"),
                "modes": [m for m in request.args.getlist("modes") if m in ALL_MODES] or list(ALL_MODES)}
            retry = retry_with_nearest(err) if isinstance(err, NoConnectionsError) else None
            html = render_template("results.html", **page_context(
                form=kept, error=str(err), retry_url=retry,
                retry_hub=err.hub if isinstance(err, NoConnectionsError) else None))
            return html, status_for(err)

        routes = result.routes
        form["source"] = graph.resolve_city(params["source"])
        form["destination"] = graph.resolve_city(params["destination"])
        payload = [route_payload(r, params) for r in routes]
        notices = [notice_payload(n) for n in result.notices]
        cheapest = min(p["total_cost"] for p in payload)
        fastest = min(p.get("itinerary", {}).get("journey", p["total_time"]) for p in payload)
        return render_template(
            "results.html",
            **page_context(form=form, routes=payload, notices=notices,
                           start=routes[0].cities[0], end=routes[0].cities[-1],
                           algorithm=ALGORITHM_NOTE[params["criterion"]],
                           criterion_label=CRITERIA_LABELS[params["criterion"]],
                           class_label=TIER_LABELS[params["fare_class"]],
                           date_label=nice_date(params["date"]), cheapest=cheapest, fastest=fastest))

    @app.route("/timetable")
    def timetable_page():
        try:
            data = board(request.args)
        except RouteFinderError as err:
            return render_template("timetable.html", **page_context(active="timetable", error=str(err),
                                                                   board=None)), 400
        return render_template("timetable.html", **page_context(active="timetable", board=data))

    # ---------------- JSON API ----------------
    @app.route("/api/route")
    def api_route():
        try:
            params = parse_args(request.args)
            result = run_search(params)
        except RouteFinderError as err:
            body = {"ok": False, "error": str(err)}
            if isinstance(err, NoConnectionsError) and err.hub:
                body["suggestion"] = {"city": err.city, "nearest_big_city": err.hub, "km": err.km}
            return jsonify(body), status_for(err)
        return jsonify(ok=True, criterion=params["criterion"], modes=list(params["modes"]),
                       fare_class=params["fare_class"], date=params["date"].isoformat(), time=params["time"],
                       algorithm=ALGORITHM_NOTE[params["criterion"]],
                       notices=[n.to_dict() for n in result.notices],
                       routes=[route_payload(r, params) for r in result.routes])

    @app.route("/api/timetable")
    def api_timetable():
        try:
            data = board(request.args)
        except RouteFinderError as err:
            return jsonify(ok=False, error=str(err)), 400
        data["date"] = data["date"].isoformat()
        data["hub"] = None if data["hub"] is None else data["hub"][0].name
        return jsonify(ok=True, **data)

    @app.route("/api/cities")
    def api_cities():
        return jsonify([{"name": c.name, "lat": c.lat, "lng": c.lng, "airport_code": c.airport_code,
                         "has_routes": graph.has_routes(c.name)}
                        for c in sorted(graph.cities.values(), key=lambda c: c.name)])

    return app


# Module-level app: Vercel (and gunicorn, e.g. `gunicorn app:app`) look for a Flask instance named `app`.
app = create_app()

if __name__ == "__main__":
    app.run(debug=True)
