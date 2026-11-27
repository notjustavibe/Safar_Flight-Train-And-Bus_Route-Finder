# Safar: Viva Notes

## Why these data structures and algorithms

| Choice | Why |
|---|---|
| Adjacency list (dict of lists) | Sparse graph: O(V+E) memory, O(degree) neighbour listing. A matrix wastes O(V^2) and cannot hold parallel edges. |
| Min-heap (`heapq`) in Dijkstra | Always gives the unfinished state with the smallest distance in O(log n). |
| Tuple weights `(primary, secondary)` | Adds element-wise and compares lexicographically: a built-in tie-breaker (cheapest, then fastest). |
| BFS for fewest transfers | Every leg counts 1, so a plain BFS is optimal and simpler/faster than Dijkstra. |
| Yen's algorithm for top-K | Reuses Dijkstra; DFS would enumerate every simple path (exponential). |
| `(city, last_mode)` states | Makes the mode-change penalty correct without changing the algorithms. |

## Complexity (V cities, E directed edges, K routes; M = 2 modes is a constant)

| Algorithm | Time | Space |
|---|---|---|
| Dijkstra | O((V + E) log V) | O(V + E) |
| Time-dependent Dijkstra | O((V + E) log V · D), D = departures per edge | O(V + E) |
| Schedule a route | O(legs · D) | O(legs) |
| BFS | O(V + E) | O(V + E) |
| Yen's top-K | O(K * V * (V + E) log V) | O(K * V + E) |
| Graph loading | O(V + E) | O(V + E) |

## 13 likely examiner questions

1. **Why Dijkstra and not BFS for cheapest/fastest?** BFS only minimises the number of edges.
   Edges here have different positive weights, so we need Dijkstra.
2. **Why doesn't Dijkstra work with negative weights?** It finalises a node when popped, assuming
   no later path can be shorter. A negative edge could break that. Our costs/times are never negative
   (validated when loading the CSV).
3. **How does the transfer penalty work?** If the previous leg's mode differs from the next leg's
   mode we add 90 minutes. Because that depends on the arrival mode, the state is `(city, last_mode)`.
4. **Why is BFS correct for fewest transfers?** It explores level by level; the first level containing
   the target has the minimum number of legs. A city reached earlier is never expanded again.
5. **How does Yen's algorithm avoid duplicates and loops?** It bans the next edge of every accepted
   route sharing the same root, bans the root's cities, and keeps a `seen` set of route signatures.
6. **Why a min-heap and what is "lazy deletion"?** `heapq` cannot lower a key, so we push a new entry
   and skip stale ones when popped (`if weight > best[state]: continue`).
7. **What happens when no route exists?** Dijkstra/BFS return `None`, `find_routes` raises `NoRouteError`
   and the UI shows a friendly message (with a hint naming the extra mode(s) that would make a route possible).
8. **How do timetables change Dijkstra?** The weight of an edge depends on the time you reach
   its start (you wait for the next departure). Dijkstra stays correct because of the FIFO property:
   arriving at a city earlier can never make you leave it later. `tests/test_timetable.py` checks this
   against a label-correcting brute force for every city pair at three different times.

9. **How did adding buses change the algorithms?** Almost nothing: `bus` is one more value of `mode`,
   and the search state `(city, last_mode)` already handles any number of modes. That is the benefit of
   keeping mode as data instead of hard-coding "train/flight" logic.
10. **Why collapse parallel edges?** With three bus operators per pair, Yen's algorithm would fill the
    top-K with the same route under different brand names. Keeping only the best edge per
    (destination, mode) is safe because the next state is identical, so a worse edge can never lead to a
    better route.
11. **How does "nearest big city" work and what does it cost?** One pass over all cities computing the
    haversine distance, O(V). For millions of places you would use a k-d tree (O(log V) per query).
    The straight-line distance is an approximation of road distance, and the trip itself is not priced.

12. **How do travel classes affect the search?** Each class is a different cost function. We build
    one graph copy per class (`Graph.with_costs`, O(E)), so the algorithms do not change at all.
13. **Why is greedy scheduling of a fixed route optimal?** Taking the first catchable departure on
    every leg can only make you arrive earlier at the next city, and by FIFO that never hurts later legs.

## How the tests give confidence

`tests/test_algorithms.py` checks Dijkstra against an **independent Bellman-Ford** implementation for
every city pair (cost and time, three mode sets), plus hand-verified reference answers from the CSV.
`tests/test_timetable.py` checks earliest arrival against an independent brute force for every city
pair, hand-made schedules (mode-change buffer, next-day rollover, weekly flights), class fares, and
every page and API endpoint with a fixed clock.

## Data honesty note

Routes, timetables, flight and train numbers, prices, durations and carriers are **illustrative sample data** generated from real city
coordinates with simple distance formulas. They are not real timetables or fares.
