import unittest

import numpy as np

from paper_search.hnsw_toy import HNSWIndex


def unit_vectors(count, dim, seed):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(count, dim)).astype(np.float32)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def exact_nearest(data, query, k, metric="cosine"):
    """Exact answer by brute force: row numbers of the k nearest, ties by row number."""
    if metric == "cosine":
        distances = 1.0 - data @ query
    else:
        distances = ((data - query) ** 2).sum(axis=1)
    order = sorted(range(len(data)), key=lambda i: (float(distances[i]), i))
    return order[:k]


def mean_recall(index, data, queries, k, ef):
    total = 0.0
    for query in queries:
        found = {node for node, _ in index.search(query, k, ef)}
        total += len(found & set(exact_nearest(data, query, k))) / k
    return total / len(queries)


class SettingsTests(unittest.TestCase):
    def test_bad_settings_are_rejected(self):
        for kwargs in ({"m": 1}, {"m": 2.5}, {"m": True}, {"m": 8, "ef_construction": 4},
                       {"metric": "dot"}, {"ef_construction": 0}):
            with self.assertRaises(ValueError, msg=kwargs):
                HNSWIndex(**kwargs)

    def test_bad_vectors_are_rejected(self):
        index = HNSWIndex(m=4, ef_construction=8)
        index.add(unit_vectors(1, 3, 0)[0])
        for bad in ([0.6, 0.8], [[1, 0, 0]], [], [np.nan, 0, 0], [np.inf, 0, 0], [2, 0, 0]):
            with self.assertRaises(ValueError, msg=bad):
                index.add(bad)
            with self.assertRaises(ValueError, msg=bad):
                index.search(bad, 1)
        self.assertEqual(len(index), 1)  # nothing bad was added

    def test_bad_k_and_ef_are_rejected(self):
        index = HNSWIndex.build(unit_vectors(5, 3, 0), m=4, ef_construction=8)
        q = unit_vectors(1, 3, 1)[0]
        for k in (0, -1, 1.5, "3", True):
            with self.assertRaises(ValueError, msg=k):
                index.search(q, k)
        with self.assertRaises(ValueError):
            index.search(q, 1, ef=0)

    def test_build_needs_a_2d_array(self):
        with self.assertRaises(ValueError):
            HNSWIndex.build(np.zeros(5))


class TinyIndexTests(unittest.TestCase):
    def test_empty_index_finds_nothing(self):
        self.assertEqual(HNSWIndex().search([1.0, 0.0], 3), [])

    def test_ids_are_row_numbers(self):
        index = HNSWIndex(m=4, ef_construction=8)
        ids = [index.add(v) for v in unit_vectors(4, 3, 0)]
        self.assertEqual(ids, [0, 1, 2, 3])

    def test_single_vector(self):
        data = unit_vectors(1, 3, 0)
        index = HNSWIndex.build(data, m=4, ef_construction=8)
        [(node, distance)] = index.search(data[0], 5)
        self.assertEqual(node, 0)
        self.assertAlmostEqual(distance, 0.0, places=5)

    def test_asking_for_more_than_exists_returns_everything_sorted(self):
        data = unit_vectors(6, 4, 3)
        index = HNSWIndex.build(data, m=8, ef_construction=16)
        found = index.search(data[2], 100)
        self.assertEqual(len(found), 6)
        self.assertEqual([d for _, d in found], sorted(d for _, d in found))
        self.assertEqual(found[0][0], 2)

    def test_small_index_is_exactly_right(self):
        # 8 nodes and m = 8: every node can link to every other, so the walk sees everything
        data = unit_vectors(8, 5, 4)
        index = HNSWIndex.build(data, m=8, ef_construction=16, seed=2)
        for query in unit_vectors(10, 5, 5):
            self.assertEqual([n for n, _ in index.search(query, 4)], exact_nearest(data, query, 4))

    def test_reported_distances_are_correct(self):
        data = unit_vectors(30, 6, 6)
        index = HNSWIndex.build(data, m=8, ef_construction=40)
        query = unit_vectors(1, 6, 7)[0]
        for node, distance in index.search(query, 5, ef=100):
            self.assertAlmostEqual(distance, 1.0 - float(data[node] @ query), places=5)

    def test_a_stored_vector_finds_itself_first(self):
        data = unit_vectors(200, 8, 8)
        index = HNSWIndex.build(data, m=8, ef_construction=50)
        for row in (0, 57, 199):
            self.assertEqual(index.search(data[row], 1, ef=50)[0][0], row)

    def test_duplicate_vectors_do_not_break_anything_and_ties_go_by_row(self):
        v = unit_vectors(1, 4, 9)[0]
        others = unit_vectors(6, 4, 10)
        data = np.vstack([v, others, v, v])
        index = HNSWIndex.build(data, m=4, ef_construction=16)
        index.check_invariants()
        found = index.search(v, 3, ef=50)
        self.assertEqual([n for n, _ in found], [0, 7, 8])


class MetricTests(unittest.TestCase):
    def test_l2_metric_uses_squared_euclidean_distance(self):
        data = np.array([[0, 0], [3, 4], [1, 1], [10, 10]], dtype=np.float32)
        index = HNSWIndex.build(data, m=4, ef_construction=8, metric="l2")
        found = index.search([0.5, 0.5], 4, ef=20)
        self.assertEqual([n for n, _ in found], exact_nearest(data, np.array([0.5, 0.5], dtype=np.float32), 4, "l2"))
        self.assertAlmostEqual(found[0][1], 0.5, places=5)  # squared distance to (0,0) or (1,1)

    def test_l2_accepts_vectors_of_any_length(self):
        HNSWIndex(metric="l2").add([5.0, 5.0])
        with self.assertRaises(ValueError):
            HNSWIndex(metric="cosine").add([5.0, 5.0])


class GraphStructureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):  # built once: none of these tests changes the index
        cls.data = unit_vectors(1500, 12, 11)
        cls.index = HNSWIndex.build(cls.data, m=4, ef_construction=40, seed=3)

    def test_invariants_hold_after_building(self):
        self.index.check_invariants()

    def test_layer_zero_holds_everyone_and_layers_shrink(self):
        sizes = self.index.layer_sizes()
        self.assertEqual(sizes[0], 1500)
        self.assertEqual(sizes, sorted(sizes, reverse=True))
        self.assertGreater(len(sizes), 2)

    def test_about_one_in_m_nodes_reaches_the_next_layer(self):
        # chance of layer >= 1 is 1/m = 0.25 for m = 4
        share = self.index.layer_sizes()[1] / 1500
        self.assertTrue(0.20 < share < 0.30, share)

    def test_degree_limits_are_used_and_respected(self):
        layer0 = [len(links[0]) for links in self.index.links]
        self.assertLessEqual(max(layer0), 8)
        self.assertGreater(max(layer0), 4)  # layer 0 really does allow more than m links
        upper = [len(l) for links in self.index.links for l in links[1:]]
        self.assertLessEqual(max(upper), 4)

    def test_layer_zero_is_connected(self):
        seen = {self.index.entry}
        stack = [self.index.entry]
        while stack:
            for other in self.index.links[stack.pop()][0]:
                if other not in seen:
                    seen.add(other)
                    stack.append(other)
        self.assertEqual(len(seen), 1500)

    def test_same_seed_builds_the_same_graph_other_seed_differs(self):
        again = HNSWIndex.build(self.data, m=4, ef_construction=40, seed=3)
        other = HNSWIndex.build(self.data, m=4, ef_construction=40, seed=4)
        self.assertEqual(self.index.links, again.links)
        self.assertEqual(self.index.levels, again.levels)
        self.assertNotEqual(self.index.levels, other.levels)

    def test_check_invariants_catches_broken_graphs(self):
        for damage in (
            lambda ix: ix.links[0][0].append(0),                       # link to itself
            lambda ix: ix.links[0][0].extend([ix.links[0][0][0]]),      # duplicate link
            lambda ix: ix.links[0][0].extend(range(1, 40)),            # too many links
            lambda ix: ix.links[0][0].append(99999),                   # link to nothing
            lambda ix: setattr(ix, "max_level", ix.max_level + 1),     # wrong top layer
        ):
            broken = HNSWIndex.build(self.data[:200], m=4, ef_construction=20, seed=3)
            damage(broken)
            with self.assertRaises(ValueError):
                broken.check_invariants()


class SearchQualityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):  # built once: searching does not change the index
        cls.data = unit_vectors(2000, 16, 12)
        cls.index = HNSWIndex.build(cls.data, m=8, ef_construction=60, seed=1)
        cls.queries = unit_vectors(40, 16, 13)

    def test_recall_is_high_with_a_reasonable_ef(self):
        self.assertGreater(mean_recall(self.index, self.data, self.queries, 10, ef=50), 0.95)

    def test_larger_ef_never_hurts_and_helps(self):
        low = mean_recall(self.index, self.data, self.queries, 10, ef=10)
        high = mean_recall(self.index, self.data, self.queries, 10, ef=100)
        self.assertGreater(high, low)
        self.assertGreater(low, 0.5)

    def test_huge_ef_is_exact(self):
        self.assertEqual(mean_recall(self.index, self.data, self.queries, 10, ef=2000), 1.0)

    def test_search_looks_at_far_fewer_vectors_than_brute_force(self):
        self.index.distance_count = 0
        self.index.search(self.queries[0], 10, ef=30)
        self.assertLess(self.index.distance_count, 2000 / 3)

    def test_ef_below_k_is_raised_to_k(self):
        self.assertEqual(len(self.index.search(self.queries[0], 10, ef=1)), 10)

    def test_search_is_repeatable(self):
        self.assertEqual(self.index.search(self.queries[0], 10), self.index.search(self.queries[0], 10))


class NeighbourChoiceTests(unittest.TestCase):
    """The heuristic: keep a candidate only if it is closer to the base than to every kept neighbour."""

    def setUp(self):
        # base node at the origin (not stored); A and B lie close together on the right, C lies up
        self.index = HNSWIndex(m=4, ef_construction=8, metric="l2")
        for point in ([1.0, 0.0], [1.1, 0.05], [0.0, 1.2]):
            self.index.add(point)
        # distance from the base (the origin) to each point: its squared length
        self.candidates = [(float(np.dot(self.index.vectors[i], self.index.vectors[i])), i) for i in range(3)]

    def test_a_clumped_candidate_is_skipped_for_one_in_another_direction(self):
        chosen = self.index._select_neighbours(self.candidates, 2)
        self.assertEqual(sorted(node for _, node in chosen), [0, 2])  # A and C, not A and B

    def test_skipped_candidates_fill_spare_places(self):
        chosen = self.index._select_neighbours(self.candidates, 3)
        self.assertEqual([node for _, node in chosen], [0, 2, 1])  # kept A, C first; B fills the last place

    def test_never_more_than_the_limit(self):
        self.assertEqual(len(self.index._select_neighbours(self.candidates, 1)), 1)

    def test_empty_candidates(self):
        self.assertEqual(self.index._select_neighbours([], 4), [])


class WalkTests(unittest.TestCase):
    """Watch how the layers are used: these pin down the algorithm, not just the final recall."""

    def spy_on_layers(self, index):
        calls = []
        real = index._search_layer

        def spy(query, entry_ids, ef, layer):
            result = real(query, entry_ids, ef, layer)
            calls.append({"layer": layer, "ef": ef, "entry": list(entry_ids), "result": result})
            return result

        index._search_layer = spy
        return calls

    def make_index(self):
        return HNSWIndex.build(unit_vectors(600, 8, 20), m=4, ef_construction=30, seed=5)

    def test_query_walks_down_one_layer_at_a_time(self):
        index = self.make_index()
        self.assertGreaterEqual(index.max_level, 2)
        calls = self.spy_on_layers(index)
        index.search(unit_vectors(1, 8, 21)[0], 10, ef=40)
        top = index.max_level
        self.assertEqual([c["layer"] for c in calls], list(range(top, -1, -1)))
        self.assertEqual([c["ef"] for c in calls], [1] * top + [40])
        self.assertEqual(calls[0]["entry"], [index.entry])
        for before, after in zip(calls, calls[1:]):
            self.assertEqual(after["entry"], [before["result"][0][1]])  # continue from the nearest node found

    def test_layer_zero_search_keeps_at_least_k(self):
        index = self.make_index()
        calls = self.spy_on_layers(index)
        index.search(unit_vectors(1, 8, 21)[0], 25, ef=5)
        self.assertEqual(calls[-1]["ef"], 25)

    def test_insert_walks_down_then_links_on_every_layer_it_reaches(self):
        index = self.make_index()
        index._random_level = lambda: 1
        calls = self.spy_on_layers(index)
        index.add(unit_vectors(1, 8, 22)[0])
        top = index.max_level
        self.assertEqual([c["layer"] for c in calls], list(range(top, -1, -1)))
        # above the new node's top layer: greedy (ef = 1); from its top layer down: ef_construction
        self.assertEqual([c["ef"] for c in calls], [1] * (top - 1) + [30, 30])
        # the whole result of one layer is the set of entry points of the next
        self.assertEqual(calls[-1]["entry"], [node for _, node in calls[-2]["result"]])
        self.assertGreater(len(calls[-1]["entry"]), 1)
        self.assertEqual(len(index.links[600]), 2)
        self.assertTrue(index.links[600][0] and index.links[600][1])

    def test_entry_point_changes_only_for_a_strictly_higher_layer(self):
        index = self.make_index()
        old_entry, top = index.entry, index.max_level
        index._random_level = lambda: top
        index.add(unit_vectors(1, 8, 23)[0])
        self.assertEqual((index.entry, index.max_level), (old_entry, top))
        index._random_level = lambda: top + 1
        new_node = index.add(unit_vectors(1, 8, 24)[0])
        self.assertEqual((index.entry, index.max_level), (new_node, top + 1))
        index.check_invariants()
        self.assertEqual(len(index.links[new_node]), top + 2)

    def test_new_node_links_use_the_heuristic_not_just_the_nearest(self):
        index = HNSWIndex(m=2, ef_construction=8, metric="l2")
        index._random_level = lambda: 0  # keep everything on layer 0
        for point in ([1.0, 0.0], [1.1, 0.05], [0.0, 1.2]):  # A and B clumped on the right, C above
            index.add(point)
        new_node = index.add([0.0, 0.0])
        self.assertEqual(sorted(index.links[new_node][0]), [0, 2])  # A and C; plain nearest would be A and B

    def test_the_search_stops_when_the_best_unexplored_node_is_worse_than_all_it_holds(self):
        # A hand-built chain on one layer, positions on a line. Entry E at 10 links to A (5), B (4), C (3).
        # Only A links to Z, which sits at the query (0). With ef = 2 the search ends holding C and B;
        # A is worse than both and gets dropped before being explored, so Z is never reached.
        # (Without that stop rule the search would walk on through A and find Z.)
        index = HNSWIndex(m=4, ef_construction=8, metric="l2")
        index.dim = 1
        positions = [10.0, 5.0, 4.0, 3.0, 0.0]  # nodes E=0, A=1, B=2, C=3, Z=4
        index.vectors = [np.array([x], dtype=np.float32) for x in positions]
        index.levels = [0] * 5
        index.links = [[[1, 2, 3]], [[0, 4]], [[0]], [[0]], [[1]]]
        index.entry, index.max_level = 0, 0
        found = index.search([0.0], 2, ef=2)
        self.assertEqual([node for node, _ in found], [3, 2])
        self.assertEqual(index.distance_count, 4)  # E, A, B, C measured; Z never


if __name__ == "__main__":
    unittest.main()