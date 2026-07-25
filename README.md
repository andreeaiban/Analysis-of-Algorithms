# Analysis of Algorithms (CSCI 323)

Four assignments empirically benchmarking classic algorithms — search, sort, string matching, and graph traversal/shortest-path — by actually implementing and timing each one in Python, rather than just working through the theoretical complexity on paper.

---

## Assignment 1 — Search algorithms

Implements and times five search techniques head-to-head: **linear search**, **binary search**, **interpolation search**, **jump search**, and Python's native search as a baseline.

**Method:** for array sizes from 1,000 to 10,000 elements, runs 100 trials per size — generating a random sorted array, picking a random existing element as the search key, and timing each algorithm's search for it.

<p align="center">
  <img src="AssignmentOne/Screen Shot 2022-01-06 at 12.34.56 AM.png" width="600" alt="Bar chart: run time of search algorithms by array size">
</p>

The actual chart makes the complexity difference obvious: **linear search** (orange) dominates every bar, climbing from ~4.3ms at 1,000 elements to ~30.7ms at 10,000 — visibly linear growth. **Binary search** and **interpolation search** (green/pink) are essentially flat at the bottom of the chart across all ten sizes, staying under ~1ms even at 10,000 elements — O(log n) in practice, not just in theory. **Jump search** (purple) sits in between, as expected for its O(√n) profile. Python's native search (blue) grows too, but noisily — it spikes to ~11.3ms at 6,000 elements before dropping back down at 7,000–8,000, a reminder that real timing runs include measurement noise on top of the underlying trend.

**Output:** a pandas DataFrame of timings plus this bar graph.

---

## Assignment 2 — Sorting algorithms

Implements and benchmarks a full sweep of sorting algorithms: native Python sort, bubble, selection, insertion, cocktail (bidirectional bubble), shell, merge, quick, heap, counting, bucket, and radix sort.

**Method:** random integer arrays (values 0–100) at sizes 100, 200, and 300 elements, 5 trials per size, timed with `time.time()`. Every sort's output is run through a **correctness-verification function** before its timing is recorded — so a fast-but-wrong implementation wouldn't just silently skew the results.

**Output:** the code generates a DataFrame of average execution time per algorithm and a comparative bar graph, but the rendered graph image itself wasn't committed to this repo — only the script and its logic are here.

---

## Assignment 3 — String search / pattern matching

Implements five string-matching algorithms: Python's native `str.find()`, **brute-force** sliding-window comparison, **Knuth-Morris-Pratt** (using a precomputed longest-prefix-suffix table to skip redundant comparisons), **Rabin-Karp** (rolling-hash-based matching), and **Boyer-Moore** (bad-character-heuristic skipping).

**Method:** text sizes of 100, 200, 300, and 400 characters, with the search pattern length fixed at 10% of the text length, 5 trials per configuration.

<p align="center">
  <img src="assignmentThree/String_search_graph_bar.png" width="500" alt="Bar chart: run time of string search algorithms by text size">
</p>

Genuinely interesting result in the actual data: **KMP** (green) comes out as the *slowest* of the five algorithms at every single text size tested, despite being the most sophisticated approach. This isn't a fluke — it's a real, explainable outcome: on inputs this small (100–400 characters), the fixed overhead of building the failure/LPS table outweighs the comparisons KMP saves by not backtracking. KMP's real advantage only shows up at much larger input sizes than this assignment tests, and this chart honestly captures that rather than a result that flatters the "smarter" algorithm. Python's native `str.find()` (blue) is unsurprisingly the fastest by a wide margin, since it's implemented in C. Worth noting as a small authenticity detail: the chart's title ("Run time of search algorithms") and one legend entry (`native_sort`) are visibly reused verbatim from the Assignment 1/2 plotting code rather than updated for this assignment's actual content.

**Output:** a timing DataFrame plus this bar graph and a separate line graph (not committed to the repo) trending runtime by text size.

---

## Assignment 4 — Graph algorithms

The most involved of the four: seven graph algorithms implemented against real weighted-graph input files.

- **DFS** (recursive, from vertex 0) and **BFS** (queue-based level order) traversal
- **Prim's** and **Kruskal's** minimum spanning tree algorithms
- **Dijkstra's** single-source shortest path
- **Floyd-Warshall** all-pairs shortest path, plus a **predecessor-tracking variant** for full path reconstruction, not just distances

**Input:** graphs are read from `graph*.txt` files as adjacency matrices (rows/columns = vertices, entries = edge weights, `0` = no edge).

**Output:** a full `graph*_report.txt` per input — the original matrix, graph statistics (vertex/edge count, symmetry), DFS/BFS traversal orderings, MST edge lists from both algorithms, full distance matrices, and per-algorithm runtimes in milliseconds. This assignment doesn't produce a chart — its output is the text reports themselves.

**Real result** (from `graph_report.txt`, a 9-vertex/14-edge graph):

```
Dfs Traversal: [0, 1, 2, 3, 4, 5, 6, 7, 8]      Runtime: 0.4129 ms
Bfs Traversal: [0, 1, 7, 2, 6, 8, 3, 5, 4]      Runtime: 0.0260 ms

Prims MST:   [(0,1),(0,7),(7,6),(6,5),(5,2),(2,8),(2,3),(3,4)]   Runtime: 0.0629 ms
Kruskal MST: [(6,7),(2,8),(5,6),(0,1),(2,5),(2,3),(0,7),(3,4)]   Runtime: 0.0823 ms

Dijkstras SSSP (predecessor matrix)   Runtime: 0.7391 ms
Floyds APSP (predecessor matrix)      Runtime: 0.3490 ms
Floyds dist (actual distance matrix)  Runtime: 0.3300 ms
```

BFS ran ~16x faster than DFS on this graph (0.026ms vs. 0.41ms). Prim's and Kruskal's arrived at the **identical 8-edge MST**, just building it via a different edge order — a real cross-check that both implementations are correct, not just fast. Dijkstra's and Floyd-Warshall's predecessor matrices (used for path reconstruction) came out byte-for-byte identical to each other, a second independent correctness check. And Floyd-Warshall's all-pairs computation actually beat Dijkstra's single-source approach outright (0.349ms vs. 0.739ms) — on a graph this small, O(V³) Floyd-Warshall can genuinely outperform running Dijkstra from every vertex individually. The separate distance matrix (`Floyds dist`) shows real shortest-path values ranging from 0 up to 22 between vertex pairs.

---

## What this repo demonstrates

- Turning Big-O theory into actual measured evidence — every algorithm here is empirically timed, not just analyzed on paper
- Breadth across four major algorithm categories: searching, sorting, string matching, and graph algorithms
- Correctness verification built into the benchmarking process itself (Assignment 2), not just raw speed measurement
- Reading real results honestly, including a counterintuitive one (KMP losing to brute-force at small input sizes) instead of only reporting the results that match theoretical expectations
- Practical relevance beyond the classroom: understanding algorithmic complexity is directly useful for spotting algorithmic-complexity (worst-case-triggered) denial-of-service risks and for reasoning about cost parameters in things like password-hashing schemes
