// HNSW (Hierarchical Navigable Small World) index in C++: approximate nearest-neighbour search.
//
// This is the C++ twin of paper_search/hnsw_toy.py and follows it line by line, including the
// order in which ties are broken, so the two can be compared on the same data (Step 20). Read the
// docstring at the top of hnsw_toy.py for the idea (graph, layers, ef, neighbour choice).
//
// What differs from the toy, and why:
//   * vectors live in one flat array and a search remembers which nodes it has seen with a numbered
//     stamp instead of building a set, because that is far faster than a hash set;
//   * the dimension is fixed when the index is created;
//   * every problem with an argument throws std::invalid_argument BEFORE anything is changed. The
//     one exception is running out of memory (std::bad_alloc) in the middle of add(): the index
//     must then be thrown away. The C interface added in the next step turns exceptions into
//     return codes, because nothing may throw across the Python boundary.
//
// Thread safety: none. search() is const but reuses scratch memory, so one index must not be used
// from two threads at the same time.
#ifndef PAPER_SEARCH_HNSW_HPP
#define PAPER_SEARCH_HNSW_HPP

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <queue>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace ps {

enum class Metric {
    kCosine = 0,  // vectors must have length 1; distance = 1 - dot product
    kL2 = 1,      // squared Euclidean distance
};

// A (distance, node) pair. Ordering is by distance, then by node number, exactly like the tuples
// in the Python toy, so ties are always settled the same way.
struct Hit {
    double distance;
    int node;
};

inline bool operator<(const Hit& a, const Hit& b) {
    return a.distance < b.distance || (a.distance == b.distance && a.node < b.node);
}
inline bool operator>(const Hit& a, const Hit& b) { return b < a; }

class HnswIndex {
public:
    static constexpr double kNormTolerance = 1e-3;  // how far from length 1 a cosine vector may be
    static constexpr int kMaxLevel = 64;            // highest layer a node may have
    static constexpr int kMaxM = 1 << 20;           // sanity limit on m

    HnswIndex(int dim, int m, int ef_construction, Metric metric, std::uint64_t seed)
        : dim_(dim),
          m_(m),
          m0_(0),
          ef_construction_(ef_construction),
          metric_(metric),
          level_multiplier_(0.0),
          rng_(seed) {
        if (dim < 1) throw std::invalid_argument("dim must be at least 1");
        if (m < 2 || m > kMaxM) throw std::invalid_argument("m must be between 2 and 1048576");
        if (ef_construction < m) throw std::invalid_argument("ef_construction must be at least m");
        if (metric != Metric::kCosine && metric != Metric::kL2) {
            throw std::invalid_argument("unknown metric");
        }
        m0_ = 2 * m;  // layer 0 may hold twice as many links as the layers above
        level_multiplier_ = 1.0 / std::log(static_cast<double>(m));
    }

    // ---- level choice (public so tests can check it directly) -----------------------------------

    // The top layer for a random number u in [0, 1): int(-ln(1 - u) * multiplier), as in the toy.
    // 1 - u lies in (0, 1], so the log is finite and the level is 0 or more.
    static int levelFromUniform(double u, double multiplier) {
        const double level = -std::log(1.0 - u) * multiplier;
        if (!(level < kMaxLevel)) return kMaxLevel;
        return static_cast<int>(level);
    }

    // ---- insert ----------------------------------------------------------------------------------

    // Insert one vector of dim() floats and return its node number (0 for the first, then 1, 2, ...).
    // forced_level >= 0 skips the random choice and uses that layer: for tests and for comparing
    // with the toy; leave it at -1 normally.
    int add(const float* vector, int forced_level = -1) {
        checkVector(vector);
        if (forced_level < -1 || forced_level > kMaxLevel) {
            throw std::invalid_argument("forced_level must be -1 or between 0 and 64");
        }
        if (nodes_.size() >= static_cast<std::size_t>(std::numeric_limits<int>::max())) {
            throw std::length_error("the index is full");
        }
        const int node = static_cast<int>(nodes_.size());
        const int level = forced_level >= 0 ? forced_level : levelFromUniform(nextUniform(), level_multiplier_);

        vectors_.insert(vectors_.end(), vector, vector + dim_);
        nodes_.push_back(Node{level, std::vector<std::vector<int>>(static_cast<std::size_t>(level) + 1)});
        marks_.push_back(0);
        if (entry_ < 0) {
            entry_ = node;
            max_level_ = level;
            return node;
        }
        const float* query = vectorAt(node);

        // 1. Zoomed out: above the new node's top layer just walk greedily toward it (ef = 1).
        std::vector<int> entry_points{entry_};
        for (int layer = max_level_; layer > level; --layer) {
            const std::vector<Hit> nearest = searchLayer(query, entry_points, 1, layer);
            entry_points.assign(1, nearest.front().node);
        }

        // 2. From the new node's top layer down to 0: find nearby nodes and link to the best ones.
        for (int layer = std::min(level, max_level_); layer >= 0; --layer) {
            const std::vector<Hit> found = searchLayer(query, entry_points, ef_construction_, layer);
            const std::vector<Hit> chosen = selectNeighbours(found, m_);
            std::vector<int>& own = nodes_[static_cast<std::size_t>(node)].links[static_cast<std::size_t>(layer)];
            own.clear();
            for (const Hit& hit : chosen) own.push_back(hit.node);
            const int limit = layer == 0 ? m0_ : m_;
            for (const Hit& hit : chosen) {
                const int other = hit.node;
                std::vector<int>& back = nodes_[static_cast<std::size_t>(other)].links[static_cast<std::size_t>(layer)];
                back.push_back(node);
                if (static_cast<int>(back.size()) > limit) {
                    // too many links now: keep the best `limit` using the same rule
                    std::vector<Hit> options;
                    options.reserve(back.size());
                    for (int x : back) options.push_back(Hit{distanceBetween(other, x), x});
                    const std::vector<Hit> kept = selectNeighbours(options, limit);
                    back.clear();
                    for (const Hit& k : kept) back.push_back(k.node);
                }
            }
            entry_points.clear();
            for (const Hit& hit : found) entry_points.push_back(hit.node);
        }

        // 3. A node on a strictly higher layer than any before becomes the entry point.
        if (level > max_level_) {
            entry_ = node;
            max_level_ = level;
        }
        return node;
    }

    // ---- query -----------------------------------------------------------------------------------

    // The k nearest nodes to `query`, nearest first (ties by node number), written to out[0..count).
    // Returns count (fewer than k only if the index holds fewer than k nodes, 0 if it is empty).
    // ef is how many candidates layer 0 keeps while searching (never less than k).
    int search(const float* query, int k, int ef, Hit* out, int capacity) const {
        if (k < 1) throw std::invalid_argument("k must be at least 1");
        if (ef < 1) throw std::invalid_argument("ef must be at least 1");
        if (out == nullptr) throw std::invalid_argument("the output pointer is null");
        if (capacity < k) throw std::invalid_argument("the output buffer is smaller than k");
        checkVector(query);
        if (entry_ < 0) return 0;
        std::vector<int> entry_points{entry_};
        for (int layer = max_level_; layer > 0; --layer) {
            const std::vector<Hit> nearest = searchLayer(query, entry_points, 1, layer);
            entry_points.assign(1, nearest.front().node);
        }
        const std::vector<Hit> found = searchLayer(query, entry_points, std::max(ef, k), 0);
        const int count = std::min(k, static_cast<int>(found.size()));
        for (int i = 0; i < count; ++i) out[i] = found[static_cast<std::size_t>(i)];
        return count;
    }

    // ---- inspection (for tests and for learning) -------------------------------------------------

    int size() const { return static_cast<int>(nodes_.size()); }
    int dim() const { return dim_; }
    int m() const { return m_; }
    int efConstruction() const { return ef_construction_; }
    Metric metric() const { return metric_; }
    int entry() const { return entry_; }
    int maxLevel() const { return max_level_; }
    std::uint64_t distanceCount() const { return distance_count_; }

    int levelOf(int node) const {
        checkNode(node);
        return nodes_[static_cast<std::size_t>(node)].level;
    }

    // The nodes that `node` points to on `layer`, in link order.
    std::vector<int> neighbours(int node, int layer) const {
        checkNode(node);
        if (layer < 0 || layer > nodes_[static_cast<std::size_t>(node)].level) {
            throw std::invalid_argument("the node has no such layer");
        }
        return nodes_[static_cast<std::size_t>(node)].links[static_cast<std::size_t>(layer)];
    }

    // How many nodes live on each layer, from layer 0 up (layer 0 always holds every node).
    std::vector<int> layerSizes() const {
        std::vector<int> sizes(static_cast<std::size_t>(max_level_ + 1), 0);
        for (const Node& node : nodes_) {
            for (int layer = 0; layer <= node.level; ++layer) ++sizes[static_cast<std::size_t>(layer)];
        }
        return sizes;
    }

    // Empty string if the graph obeys all of its own rules, otherwise a description of the first
    // rule that is broken.
    std::string checkInvariants() const {
        const int count = size();
        if (count == 0) {
            if (entry_ != -1 || max_level_ != -1) return "an empty index must have no entry point";
            return "";
        }
        if (marks_.size() != nodes_.size() || vectors_.size() != nodes_.size() * static_cast<std::size_t>(dim_)) {
            return "the stored vectors do not match the number of nodes";
        }
        int highest = -1;
        for (const Node& node : nodes_) highest = std::max(highest, node.level);
        if (entry_ < 0 || entry_ >= count || nodes_[static_cast<std::size_t>(entry_)].level != max_level_ ||
            highest != max_level_) {
            return "the entry point must be on the top layer";
        }
        for (int node = 0; node < count; ++node) {
            const Node& info = nodes_[static_cast<std::size_t>(node)];
            if (info.level < 0 || info.level > kMaxLevel ||
                static_cast<int>(info.links.size()) != info.level + 1) {
                return "node " + std::to_string(node) + " has the wrong number of layers";
            }
            for (int layer = 0; layer <= info.level; ++layer) {
                const std::vector<int>& neighbours = info.links[static_cast<std::size_t>(layer)];
                const int limit = layer == 0 ? m0_ : m_;
                if (static_cast<int>(neighbours.size()) > limit) {
                    return "node " + std::to_string(node) + " has " + std::to_string(neighbours.size()) +
                           " links on layer " + std::to_string(layer) + " (limit " + std::to_string(limit) + ")";
                }
                std::vector<int> sorted = neighbours;
                std::sort(sorted.begin(), sorted.end());
                if (std::adjacent_find(sorted.begin(), sorted.end()) != sorted.end()) {
                    return "node " + std::to_string(node) + " links to the same node twice on layer " +
                           std::to_string(layer);
                }
                for (int other : neighbours) {
                    if (other == node) return "node " + std::to_string(node) + " links to itself";
                    if (other < 0 || other >= count || nodes_[static_cast<std::size_t>(other)].level < layer) {
                        return "node " + std::to_string(node) + " links to node " + std::to_string(other) +
                               ", which is not on layer " + std::to_string(layer);
                    }
                }
            }
        }
        return "";
    }

private:
#ifdef PS_HNSW_TESTING
    friend struct HnswTestAccess;  // lets the C++ tests build and corrupt graphs by hand
#endif

    struct Node {
        int level;                              // top layer of this node
        std::vector<std::vector<int>> links;    // links[layer] = nodes this node points to on that layer
    };

    // ---- input checks ----------------------------------------------------------------------------

    void checkVector(const float* vector) const {
        if (vector == nullptr) throw std::invalid_argument("the vector pointer is null");
        double squared_length = 0.0;
        for (int i = 0; i < dim_; ++i) {
            if (!std::isfinite(vector[i])) throw std::invalid_argument("a vector must not contain NaN or infinity");
            squared_length += static_cast<double>(vector[i]) * static_cast<double>(vector[i]);
        }
        if (metric_ == Metric::kCosine && std::fabs(std::sqrt(squared_length) - 1.0) > kNormTolerance) {
            throw std::invalid_argument("with the cosine metric every vector must have length 1");
        }
    }

    void checkNode(int node) const {
        if (node < 0 || node >= size()) throw std::invalid_argument("no such node");
    }

    // ---- distances -------------------------------------------------------------------------------

    const float* vectorAt(int node) const {
        return vectors_.data() + static_cast<std::size_t>(node) * static_cast<std::size_t>(dim_);
    }

    // Plain loops in float, one distance counted per call: the same arithmetic as the toy.
    double distance(const float* a, const float* b) const {
        ++distance_count_;
        float sum = 0.0f;
        if (metric_ == Metric::kCosine) {
            for (int i = 0; i < dim_; ++i) sum += a[i] * b[i];
            return 1.0 - static_cast<double>(sum);
        }
        for (int i = 0; i < dim_; ++i) {
            const float d = a[i] - b[i];
            sum += d * d;
        }
        return static_cast<double>(sum);
    }

    double distanceBetween(int i, int j) const { return distance(vectorAt(i), vectorAt(j)); }

    double nextUniform() {
        // 53 random bits scaled into [0, 1)
        return static_cast<double>(rng_() >> 11) * (1.0 / 9007199254740992.0);
    }

    // ---- the graph search used by both insert and query ------------------------------------------

    void beginVisit() const {
        if (++epoch_ == 0) {  // the stamp wrapped around: forget all old stamps
            std::fill(marks_.begin(), marks_.end(), 0u);
            epoch_ = 1;
        }
    }

    // Best-first search inside one layer. Returns up to ef hits, nearest first.
    //   candidates: nodes still to explore, nearest first (a min-heap).
    //   found:      the best ef nodes seen so far; its top is the WORST of them (a max-heap).
    //               A node is only worth exploring while it could still beat that worst one.
    std::vector<Hit> searchLayer(const float* query, const std::vector<int>& entries, int ef, int layer) const {
        beginVisit();
        std::priority_queue<Hit, std::vector<Hit>, std::greater<Hit>> candidates;
        std::priority_queue<Hit> found;
        for (int node : entries) {
            marks_[static_cast<std::size_t>(node)] = epoch_;
            const double d = distance(query, vectorAt(node));
            candidates.push(Hit{d, node});
            found.push(Hit{d, node});
        }
        while (!candidates.empty()) {
            const Hit current = candidates.top();
            candidates.pop();
            if (current.distance > found.top().distance) {
                break;  // the nearest unexplored node is worse than all ef we hold: nothing left to gain
            }
            for (int neighbour : nodes_[static_cast<std::size_t>(current.node)].links[static_cast<std::size_t>(layer)]) {
                if (marks_[static_cast<std::size_t>(neighbour)] == epoch_) continue;
                marks_[static_cast<std::size_t>(neighbour)] = epoch_;
                const double nd = distance(query, vectorAt(neighbour));
                if (static_cast<int>(found.size()) < ef || nd < found.top().distance) {
                    candidates.push(Hit{nd, neighbour});
                    found.push(Hit{nd, neighbour});
                    if (static_cast<int>(found.size()) > ef) found.pop();
                }
            }
        }
        std::vector<Hit> result;
        result.reserve(found.size());
        while (!found.empty()) {
            result.push_back(found.top());
            found.pop();
        }
        std::sort(result.begin(), result.end());
        return result;
    }

    // Choose up to `limit` links from (distance to the base node, node) candidates: the heuristic.
    // Go through candidates nearest first and keep one only if it is closer to the base node than to
    // every neighbour kept so far. Candidates that fail are held back, and if fewer than `limit`
    // were kept they fill the remaining places (nearest first).
    std::vector<Hit> selectNeighbours(std::vector<Hit> candidates, int limit) const {
        std::sort(candidates.begin(), candidates.end());
        std::vector<Hit> kept;
        std::vector<Hit> held_back;
        for (const Hit& candidate : candidates) {
            if (static_cast<int>(kept.size()) >= limit) break;
            bool closer_than_all = true;
            for (const Hit& other : kept) {
                if (!(candidate.distance < distanceBetween(candidate.node, other.node))) {
                    closer_than_all = false;
                    break;
                }
            }
            if (closer_than_all) {
                kept.push_back(candidate);
            } else {
                held_back.push_back(candidate);
            }
        }
        for (const Hit& candidate : held_back) {
            if (static_cast<int>(kept.size()) >= limit) break;
            kept.push_back(candidate);
        }
        return kept;
    }

    int dim_;
    int m_;
    int m0_;
    int ef_construction_;
    Metric metric_;
    double level_multiplier_;
    std::mt19937_64 rng_;
    std::vector<float> vectors_;  // node i occupies vectors_[i * dim_ .. (i + 1) * dim_)
    std::vector<Node> nodes_;
    int entry_ = -1;       // where every search starts: a node on the top layer
    int max_level_ = -1;
    mutable std::uint64_t distance_count_ = 0;       // distances computed so far (to compare with brute force)
    mutable std::vector<std::uint32_t> marks_;       // marks_[node] == epoch_ means "seen by the current search"
    mutable std::uint32_t epoch_ = 0;
};

}  // namespace ps

#endif  // PAPER_SEARCH_HNSW_HPP