"""A toy HNSW index in plain Python: approximate nearest-neighbour search over vectors.

The problem: dense search compares the query with EVERY document vector (exact, "brute force").
That is fine for 5,183 documents and far too slow for millions. HNSW (Malkov and Yashunin, 2018,
"Efficient and robust approximate nearest neighbor search using Hierarchical Navigable Small
World graphs") finds the nearest vectors by walking a graph instead, looking at a tiny fraction
of the data. It can miss a true neighbour, so it is "approximate"; recall measures how often.

The idea in four pieces:

  graph       Every vector is a node. Each node is linked to a few nearby nodes. To search, start
              somewhere, repeatedly move to whichever linked node is closer to the query, and stop
              when no neighbour is closer. (Like asking friends "who is closest to X?" and following
              the best answer.)

  layers      One graph is slow to cross when far from the target (many small steps). So there are
              several graphs stacked like a map: the top layer holds few nodes with long-range
              links (zoomed out), each lower layer holds more nodes, and layer 0 holds ALL of
              them (zoomed in). Search starts at the top, moves greedily, drops down a layer,
              and repeats. Each node's top layer is picked at random: layer l or higher with
              chance 1/M^l, so each layer has about M times fewer nodes than the one below.

  ef          Greedy walking can get stuck in a spot that is not the best. At layer 0 the search
              keeps a list of the ef best nodes found so far and keeps exploring from them. Bigger
              ef = looks at more nodes = higher recall, slower. This is the speed/accuracy knob.

  neighbour   When linking a new node, do not simply take its M closest nodes: they may all sit in
  choice      one clump on the same side. The "heuristic" keeps a candidate only if it is closer to
              the new node than to every neighbour already chosen, which spreads the links in
              different directions and keeps the graph navigable across gaps.

Settings:
  m                 links per node on layers above 0 (layer 0 allows 2*m). More = better recall, more memory.
  ef_construction   ef used while inserting. More = better graph, slower build.
  metric            "cosine" (vectors must have length 1; distance = 1 - dot product, the same as
                    dense search here) or "l2" (squared Euclidean distance).
  seed              the random layer choice is seeded, so the same data always builds the same graph.

This version is for understanding and for testing the ideas; it is slow on purpose (Python loops).
The C++ version comes later and is compared against this one and against exact search.

search() returns (row number, distance) pairs, nearest first; equal distances are listed by row
number. Because the search is approximate, vectors at exactly the same distance as the k-th result
may or may not be among the results.
"""
import heapq
import math
import random

import numpy as np

METRICS = ("cosine", "l2")
NORM_TOLERANCE = 1e-3
DEFAULT_EF_SEARCH = 64


def _check_count(name, value, minimum):
    if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
        raise ValueError(f"{name} must be a whole number of at least {minimum}, got {value!r}")


class HNSWIndex:
    def __init__(self, m=16, ef_construction=200, metric="cosine", seed=0):
        _check_count("m", m, 2)
        _check_count("ef_construction", ef_construction, m)
        if metric not in METRICS:
            raise ValueError(f"metric must be one of {METRICS}, got {metric!r}")
        self.m = m
        self.m0 = 2 * m  # layer 0 may hold twice as many links as the layers above
        self.ef_construction = ef_construction
        self.metric = metric
        self.level_multiplier = 1.0 / math.log(m)
        self._rng = random.Random(seed)
        self.dim = None
        self.vectors = []   # vectors[i] is a float32 array
        self.levels = []    # levels[i] is the top layer of node i
        self.links = []     # links[i][layer] is the list of nodes that node i points to on that layer
        self.entry = None   # where every search starts: a node on the top layer
        self.max_level = -1
        self.distance_count = 0  # how many distances were computed so far (to compare with brute force)

    @classmethod
    def build(cls, matrix, **settings):
        """Build an index from a 2-D array, one vector per row. Row numbers become the node ids."""
        matrix = np.asarray(matrix)
        if matrix.ndim != 2:
            raise ValueError("matrix must be 2-dimensional (one vector per row)")
        index = cls(**settings)
        for row in matrix:
            index.add(row)
        return index

    def __len__(self):
        return len(self.vectors)

    # ---- distances ---------------------------------------------------------------------------

    def _distance(self, a, b):
        """Distance between two vectors (arrays)."""
        self.distance_count += 1
        if self.metric == "cosine":
            return 1.0 - float(np.dot(a, b))
        difference = a - b
        return float(np.dot(difference, difference))

    def _distance_between(self, i, j):
        return self._distance(self.vectors[i], self.vectors[j])

    # ---- input checks ------------------------------------------------------------------------

    def _checked_vector(self, vector):
        vector = np.asarray(vector, dtype=np.float32)
        if vector.ndim != 1 or vector.size == 0:
            raise ValueError("a vector must be a non-empty 1-dimensional array")
        if not np.all(np.isfinite(vector)):
            raise ValueError("a vector must not contain NaN or infinity")
        if self.dim is not None and vector.size != self.dim:
            raise ValueError(f"expected a vector of {self.dim} numbers, got {vector.size}")
        if self.metric == "cosine" and abs(float(np.linalg.norm(vector)) - 1.0) > NORM_TOLERANCE:
            raise ValueError("with the cosine metric every vector must have length 1")
        return vector

    # ---- the graph search used by both insert and query --------------------------------------

    def _search_layer(self, query, entry_ids, ef, layer):
        """Best-first search inside one layer. Returns up to ef (distance, node) pairs, nearest first.

        candidates: nodes still to explore, nearest first (a min-heap).
        found:      the best ef nodes seen so far; its top is the WORST of them (a max-heap,
                    stored negated). A node is only worth exploring while it could still beat that worst one.
        """
        visited = set(entry_ids)
        candidates = []
        found = []
        for node in entry_ids:
            d = self._distance(query, self.vectors[node])
            heapq.heappush(candidates, (d, node))
            heapq.heappush(found, (-d, -node))
        while candidates:
            d, node = heapq.heappop(candidates)
            if d > -found[0][0]:
                break  # the nearest unexplored node is worse than all ef we hold: nothing left to gain
            for neighbour in self.links[node][layer]:
                if neighbour in visited:
                    continue
                visited.add(neighbour)
                nd = self._distance(query, self.vectors[neighbour])
                if len(found) < ef or nd < -found[0][0]:
                    heapq.heappush(candidates, (nd, neighbour))
                    heapq.heappush(found, (-nd, -neighbour))
                    if len(found) > ef:
                        heapq.heappop(found)
        return sorted((-nd, -neg_node) for nd, neg_node in found)

    def _select_neighbours(self, candidates, limit):
        """Choose up to `limit` links from (distance to the base node, node) candidates: the heuristic.

        Go through candidates nearest first and keep one only if it is closer to the base node than
        to every neighbour kept so far. Candidates that fail are held back, and if fewer than
        `limit` were kept they fill the remaining places (nearest first), so a node is never left
        with fewer links than it could have.
        """
        kept = []
        held_back = []
        for d, node in sorted(candidates):
            if len(kept) >= limit:
                break
            if all(d < self._distance_between(node, other) for _, other in kept):
                kept.append((d, node))
            else:
                held_back.append((d, node))
        for item in held_back:
            if len(kept) >= limit:
                break
            kept.append(item)
        return kept

    def _random_level(self):
        # 1 - random() lies in (0, 1], so the log is finite and the level is 0 or more.
        return int(-math.log(1.0 - self._rng.random()) * self.level_multiplier)

    # ---- insert ------------------------------------------------------------------------------

    def add(self, vector):
        """Insert one vector. Returns its node id (0 for the first, then 1, 2, ...)."""
        vector = self._checked_vector(vector)
        node = len(self.vectors)
        level = self._random_level()
        self.dim = vector.size
        self.vectors.append(vector)
        self.levels.append(level)
        self.links.append([[] for _ in range(level + 1)])
        if self.entry is None:
            self.entry, self.max_level = node, level
            return node

        # 1. Zoomed out: above the new node's top layer just walk greedily toward it (ef = 1).
        entry_points = [self.entry]
        for layer in range(self.max_level, level, -1):
            nearest = self._search_layer(vector, entry_points, 1, layer)
            entry_points = [nearest[0][1]]

        # 2. From the new node's top layer down to 0: find nearby nodes and link to the best ones.
        for layer in range(min(level, self.max_level), -1, -1):
            found = self._search_layer(vector, entry_points, self.ef_construction, layer)
            chosen = self._select_neighbours(found, self.m)
            self.links[node][layer] = [other for _, other in chosen]
            limit = self.m0 if layer == 0 else self.m
            for _, other in chosen:
                back_links = self.links[other][layer]
                back_links.append(node)
                if len(back_links) > limit:  # too many links now: keep the best `limit` using the same rule
                    options = [(self._distance_between(other, x), x) for x in back_links]
                    self.links[other][layer] = [x for _, x in self._select_neighbours(options, limit)]
            entry_points = [other for _, other in found]

        # 3. A node on a new top layer becomes the entry point for all future searches.
        if level > self.max_level:
            self.entry, self.max_level = node, level
        return node

    # ---- query -------------------------------------------------------------------------------

    def search(self, query, k=10, ef=DEFAULT_EF_SEARCH):
        """The k nearest nodes to the query: a list of (node id, distance), nearest first.

        ef is how many candidates layer 0 keeps while searching (never less than k). Bigger = slower
        and more accurate. An empty index returns [].
        """
        _check_count("k", k, 1)
        _check_count("ef", ef, 1)
        query = self._checked_vector(query)
        if self.entry is None:
            return []
        entry_points = [self.entry]
        for layer in range(self.max_level, 0, -1):
            nearest = self._search_layer(query, entry_points, 1, layer)
            entry_points = [nearest[0][1]]
        found = self._search_layer(query, entry_points, max(ef, k), 0)
        return [(node, d) for d, node in found[:k]]

    # ---- inspection (for tests and for learning) ---------------------------------------------

    def layer_sizes(self):
        """How many nodes live on each layer, from layer 0 up: layer 0 always holds every node."""
        return [sum(1 for level in self.levels if level >= layer) for layer in range(self.max_level + 1)]

    def check_invariants(self):
        """Raise ValueError if the graph breaks one of its own rules."""
        count = len(self.vectors)
        if count == 0:
            if self.entry is not None:
                raise ValueError("an empty index must have no entry point")
            return
        if self.levels[self.entry] != self.max_level or max(self.levels) != self.max_level:
            raise ValueError("the entry point must be on the top layer")
        for node in range(count):
            if len(self.links[node]) != self.levels[node] + 1:
                raise ValueError(f"node {node} has the wrong number of layers")
            for layer, neighbours in enumerate(self.links[node]):
                limit = self.m0 if layer == 0 else self.m
                if len(neighbours) > limit:
                    raise ValueError(f"node {node} has {len(neighbours)} links on layer {layer} (limit {limit})")
                if len(set(neighbours)) != len(neighbours):
                    raise ValueError(f"node {node} links to the same node twice on layer {layer}")
                for other in neighbours:
                    if other == node:
                        raise ValueError(f"node {node} links to itself")
                    if not 0 <= other < count or self.levels[other] < layer:
                        raise ValueError(f"node {node} links to node {other}, which is not on layer {layer}")