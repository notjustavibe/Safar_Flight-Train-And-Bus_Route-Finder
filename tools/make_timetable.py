"""
make_timetable.py - generate data/timetable.csv from data/routes.csv.

    python tools/make_timetable.py

The output is deterministic (same input -> same file), so you can regenerate it
after adding routes. You can also edit timetable.csv by hand; the app only reads
the CSV and never runs this script.

Output columns (one row per scheduled departure):
    route_id   route from routes.csv
    from       city the vehicle departs from (gives the direction)
    depart     HH:MM, local time
    days       Daily, or day names separated by spaces (Mon Wed Fri)
    number     flight / train number shown to passengers (empty for buses)

The times are ILLUSTRATIVE: plausible patterns (morning and evening peaks,
overnight trains and coaches on long trips, fewer flights to mountain airports),
not real schedules.
"""

import csv
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HUBS = {"Karachi", "Lahore", "Islamabad"}
MOUNTAIN = {"Skardu", "Gilgit", "Chitral"}
QUIET_AIRPORTS = {"Chitral", "Turbat", "Gwadar"}
AIRLINE_CODE = {"PIA": "PK", "AirBlue": "PA", "Serene Air": "ER", "AirSial": "PF"}
PREMIUM_BUS = {"Daewoo Express", "Faisal Movers", "Skyways", "Road Master"}
DAY_SETS = ["Mon Wed Fri Sun", "Tue Thu Sat", "Mon Tue Thu Sat", "Wed Fri Sun"]


def hhmm(minutes: int) -> str:
    minutes %= 1440
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


def spread(rng, count, start, end, min_gap, step):
    """`count` times between start and end (minutes), at least min_gap apart, rounded to `step`."""
    if count <= 0:
        return []
    span = (end - start) / count
    out = []
    for i in range(count):
        lo = start + i * span
        t = lo + rng.uniform(0.1, 0.8) * span
        t = int(round(t / step) * step)
        if out and t - out[-1] < min_gap:
            t = out[-1] + min_gap
        out.append(t)
    return [t for t in out if t < 24 * 60 + start]  # keep within one service day


def flight_times(rng, src, dst, carrier):
    if src in MOUNTAIN or dst in MOUNTAIN:
        # weather-dependent: morning departures only
        times = spread(rng, 1 if "Chitral" in (src, dst) else 2, 7 * 60, 11 * 60 + 30, 120, 5)
        days = rng.choice(DAY_SETS) if "Chitral" in (src, dst) else "Daily"
        return times, days
    both_hubs = src in HUBS and dst in HUBS
    one_hub = src in HUBS or dst in HUBS
    count = (4 if carrier == "PIA" else 3) if both_hubs else 2 if one_hub else 1
    days = "Daily"
    if src in QUIET_AIRPORTS or dst in QUIET_AIRPORTS:
        count = 1
        days = rng.choice(DAY_SETS)
    return spread(rng, count, 6 * 60, 22 * 60, 150, 5), days


def train_times(rng, service, duration):
    if service == "Intercity Express":
        if duration > 600:      # long-distance: one morning and one evening departure
            return [int(round(rng.uniform(6 * 60, 9 * 60 + 30) / 5) * 5),
                    int(round(rng.uniform(16 * 60, 22 * 60 + 30) / 5) * 5)]
        return spread(rng, 3, 5 * 60 + 30, 21 * 60, 180, 5)
    count = 4 if duration < 120 else 3 if duration < 240 else 2
    return spread(rng, count, 5 * 60 + 30, 20 * 60 + 30, 120, 5)


def bus_times(rng, carrier, duration):
    premium = carrier in PREMIUM_BUS
    if duration <= 360:
        count = rng.choice([6, 7, 8]) if premium else rng.choice([3, 4, 5])
        return spread(rng, count, 5 * 60, 23 * 60, 90, 15)
    # long-distance coach: morning, afternoon and night
    slots = [(7 * 60, 10 * 60), (14 * 60, 17 * 60), (20 * 60, 23 * 60 + 30)]
    if not premium:
        slots = [slots[0], slots[2]]
    return [int(round(rng.uniform(a, b) / 15) * 15) for a, b in slots]


def build_rows(routes_csv: Path, cities_csv: Path):
    lat = {}
    with open(cities_csv, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            lat[row["city"]] = float(row["lat"])

    rows = []
    with open(routes_csv, newline="", encoding="utf-8") as f:
        for index, r in enumerate(csv.DictReader(f)):
            directions = [(r["source"], r["destination"])]
            if r["bidirectional"].strip().lower() in ("true", "1", "yes"):
                directions.append((r["destination"], r["source"]))
            for d, (src, dst) in enumerate(directions):
                rng = random.Random(f"{r['route_id']}|{src}")
                mode, carrier, duration = r["mode"], r["carrier"], int(r["duration_min"])
                days = "Daily"
                if mode == "flight":
                    times, days = flight_times(rng, src, dst, carrier)
                elif mode == "train":
                    times = train_times(rng, r["service"], duration)
                else:
                    times = bus_times(rng, carrier, duration)
                times = sorted(set(t % 1440 for t in times))
                for n, t in enumerate(times):
                    if mode == "flight":
                        # odd numbers one way, even numbers back, like real flight numbering
                        number = f"{AIRLINE_CODE.get(carrier, 'XX')}-{300 + index * 8 + n * 2 + d}"
                    elif mode == "train":
                        up = lat[dst] > lat[src]            # northbound trains are "UP"
                        base = 2 * (index - 30) + n * 100 + 1
                        number = f"{base if up else base + 1}{'UP' if up else 'DN'}"
                    else:
                        number = ""
                    rows.append({"route_id": r["route_id"], "from": src, "depart": hhmm(t),
                                 "days": days, "number": number})
    return rows


def main(out: Path = ROOT / "data" / "timetable.csv") -> None:
    rows = build_rows(ROOT / "data" / "routes.csv", ROOT / "data" / "cities.csv")
    with open(out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["route_id", "from", "depart", "days", "number"], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} departures to {out}", file=sys.stderr)


if __name__ == "__main__":
    main()
