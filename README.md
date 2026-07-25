# Analysis of Algorithms 


Four assignments empirically benchmarking classic algorithms — search, sort, string matching, and graph traversal/shortest-path — by actually implementing and timing each one in Python, rather than just working through the theoretical complexity on paper.

---

## Assignment 1 — Search algorithms

Implements and times five search techniques head-to-head: **linear search**, **binary search**, **interpolation search**, **jump search**, and Python's native search as a baseline.

**Method:** for array sizes from 1,000 to 10,000 elements, runs 100 trials per size — generating a random sorted array, picking a random existing element as the search key, and timing each algorithm's search for it.

**Real results** (from `AssignmentOne_Output.txt`): linear search scales linearly as expected (0.0025s → 0.030s from 1,000 to 10,000 elements), while binary and interpolation search stay under 0.001s almost regardless of size — a direct, measured demonstration of O(n) vs. O(log n) in practice, not just the formula.

**Output:** a pandas DataFrame of timings plus a bar graph (`search_graph.png`) visualizing runtime by algorithm and array size.

---

## Assignment 2 — Sorting algorithms

Implements and benchmarks a full sweep of sorting algorithms: native Python sort, bubble, selection, insertion, cocktail (bidirectional bubble), shell, merge, quick, heap, counting, bucket, and radix sort.

**Method:** random integer arrays (values 0–100) at sizes 100, 200, and 300 elements, 5 trials per size, timed with `time.time()`. Every sort's output is run through a **correctness-verification function** before its timing is recorded — so a fast-but-wrong implementation wouldn't just silently skew the results.

**Output:** a DataFrame of average execution time per algorithm per size, plus a comparative bar graph.

---

## Assignment 3 — String search / pattern matching

Implements five string-matching algorithms: Python's native `str.find()`, **brute-force** sliding-window comparison, **Knuth-Morris-Pratt** (using a precomputed longest-prefix-suffix table to skip redundant comparisons), **Rabin-Karp** (rolling-hash-based matching), and **Boyer-Moore** (bad-character-heuristic skipping).

**Method:** text sizes of 100, 200, 300, and 400 characters, with the search pattern length fixed at 10% of the text length, 5 trials per configuration.

**Output:** a timing DataFrame plus two visualizations — a bar graph and a line graph — comparing how each algorithm's runtime trends as text size grows.

---

## Assignment 4 — Graph algorithms

The most involved of the four: seven graph algorithms implemented against real weighted-graph input files.

- **DFS** (recursive, from vertex 0) and **BFS** (queue-based level order) traversal
- **Prim's** and **Kruskal's** minimum spanning tree algorithms
- **Dijkstra's** single-source shortest path
- **Floyd-Warshall** all-pairs shortest path, plus a **predecessor-tracking variant** for full path reconstruction, not just distances

**Input:** graphs are read from `graph*.txt` files as adjacency matrices (rows/columns = vertices, entries = edge weights, `0` = no edge).

**Output:** a full `graph*_report.txt` per input — the original matrix, graph statistics (vertex/edge count, symmetry), DFS/BFS traversal orderings, MST edge lists from both algorithms, full distance matrices, and per-algorithm runtimes in milliseconds.

**Real result** (from `graph_report.txt`, a 9-vertex/14-edge graph): BFS ran ~16x faster than DFS on this graph (0.026ms vs. 0.41ms); Prim's and Kruskal's found the identical 8-edge MST via different paths; and Floyd-Warshall's all-pairs computation actually beat Dijkstra's single-source approach outright (0.349ms vs. 0.739ms) — a genuine, correctly-reasoned-about result, since on a small enough graph, Floyd-Warshall's O(V³) can outperform running Dijkstra from every vertex.

---

## What this repo demonstrates

- Turning Big-O theory into actual measured evidence — every algorithm here is empirically timed, not just analyzed on paper
- Breadth across four major algorithm categories: searching, sorting, string matching, and graph algorithms
- Correctness verification built into the benchmarking process itself (Assignment 2), not just raw speed measurement
- Real interpretation of results, including a correct explanation for a genuinely counterintuitive outcome (Floyd-Warshall outperforming Dijkstra on a small graph)
- Practical relevance beyond the classroom: understanding algorithmic complexity is directly useful for spotting algorithmic-complexity (worst-case-triggered) denial-of-service risks and for reasoning about cost parameters in things like password-hashing schemes
