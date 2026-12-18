// Exact first homology over F3, using one triangle per component of the edge lune.
// Retain a signed primitive edge expansion so the persistent cochain can be recovered.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <map>
#include <numeric>
#include <unordered_map>
#include <vector>
using std::vector;
using Word = uint64_t;
using Chain = std::map<int, int>;

int f3(int x) { return (x % 3 + 4) % 3 - 1; }
void update(Chain &a, const Chain &b, int factor) {
    for (auto [i, x] : b) {
        int v = f3(a[i] + factor * x);
        if (v)
            a[i] = v;
        else
            a.erase(i);
    }
}
struct Graph {
    int n, words;
    const float *dist;
    vector<int> parent, via;
    vector<Word> adj, waiting, front;
    std::unordered_map<int, Chain> cache;
    vector<Chain> killers;
    vector<float> birth, death;
    vector<int> died;
    int alive = 0, event = 0;
    Graph(int size, const float *matrix)
        : n(size), words((n + 63) / 64), dist(matrix), parent(n), via(n * n, 0), adj(n * words),
          waiting(words), front(words), killers(1), birth(1), death(1), died(1) {
        std::iota(parent.begin(), parent.end(), 0);
    }
    int root(int v) {
        while (parent[v] != v) {
            parent[v] = parent[parent[v]];
            v = parent[v];
        }
        return v;
    }
    // Orient each edge from the higher vertex id to the lower one.
    void expand(int i, int j, int sign, Chain &out) {
        if (i < j) {
            std::swap(i, j);
            sign = -sign;
        }
        int edge = i * n + j;
        int v = via[edge];
        if (v == 0)
            return;
        if (v < 0) {
            int a = f3(out[-v] + sign);
            if (a)
                out[-v] = a;
            else
                out.erase(-v);
            return;
        }
        auto [it, inserted] = cache.try_emplace(edge);
        auto &row = it->second;
        if (inserted) {
            expand(i, v - 1, 1, row);
            expand(v - 1, j, 1, row);
        }
        update(out, row, sign);
    }
    void identify(int i, int j, int k, int u, float t) {
        Chain col;
        expand(i, k, 1, col);
        expand(k, j, 1, col);
        expand(i, u, -1, col);
        expand(u, j, -1, col);
        while (!col.empty()) {
            auto [p, q] = *col.rbegin();
            if (died[p])
                update(col, killers[p], -q);
            else {
                if (q == -1)
                    for (auto &[a, b] : col)
                        b = -b;
                killers[p] = std::move(col);
                died[p] = ++event;
                death[p] = t;
                --alive;
                return;
            }
        }
    }
    static int bit(int w, Word a) { return 64 * w + __builtin_ctzll(a); }
    void add(int i, int j, float t) {
        Word *a = adj.data() + i * words;
        Word *b = adj.data() + j * words;
        int w = 0;
        while (w < words && !(a[w] & b[w]))
            ++w;
        if (w == words) {
            int p = root(i), q = root(j);
            if (p != q)
                parent[p] = q;
            else {
                via[i * n + j] = -int(birth.size());
                birth.push_back(t);
                death.push_back(0);
                died.push_back(0);
                killers.emplace_back();
                ++alive;
            }
        } else {
            int last = words - 1;
            while (last > w && !(a[last] & b[last]))
                --last;
            int k = 64 * last + 63 - __builtin_clzll(a[last] & b[last]);
            via[i * n + j] = k + 1;
            if (alive) {
                if (!(w == last && !((a[w] & b[w]) & ((a[w] & b[w]) - 1)))) {
                    for (int m = w; m <= last; ++m)
                        waiting[m] = a[m] & b[m];
                    int seed = k;
                    while (w <= last && alive) {
                        if (seed != k)
                            identify(i, j, k, seed, t);
                        if (!alive)
                            break;
                        waiting[seed / 64] &= ~(Word(1) << (seed % 64));
                        std::fill(front.begin() + w, front.begin() + last + 1, Word(0));
                        int p = seed, read = w;
                        while (true) {
                            const Word *nei = adj.data() + p * words;
                            for (int m = w; m <= last; ++m) {
                                Word step = waiting[m] & nei[m];
                                waiting[m] ^= step;
                                front[m] |= step;
                            }
                            int next = w;
                            while (next <= last && !waiting[next])
                                ++next;
                            if (next > last) {
                                w = next;
                                break;
                            }
                            read = w;
                            while (read <= last && !front[read])
                                ++read;
                            if (read > last) {
                                w = next;
                                while (last > w && !waiting[last])
                                    --last;
                                seed = 64 * last + 63 - __builtin_clzll(waiting[last]);
                                break;
                            }
                            p = bit(read, front[read]);
                            front[read] &= front[read] - 1;
                        }
                    }
                }
            }
        }
        a[j / 64] |= Word(1) << (j % 64);
        b[i / 64] |= Word(1) << (i % 64);
    }
    int run(float *bars, int capacity, int8_t *cocycle) {
        float cone = INFINITY;
        for (int i = 0; i < n; ++i)
            cone = std::min(cone, *std::max_element(dist + n * i, dist + (i + 1) * n));
        struct Edge {
            float d;
            int key;
        };
        vector<Edge> edges;
        edges.reserve(n * (n - 1) / 2);
        for (int i = 1; i < n; ++i)
            for (int j = 0; j < i; ++j) {
                int id = i * n + j;
                if (dist[id] <= cone)
                    edges.push_back({dist[id], id});
            }
        std::sort(edges.begin(), edges.end(),
                  [](Edge e, Edge f) { return e.d != f.d ? e.d < f.d : e.key > f.key; });
        for (auto [d, key] : edges)
            add(key / n, key % n, d);
        if (alive)
            return -1;
        double maxlife = 0;
        int which = 0, total = 0;
        for (int p = 1; p < int(birth.size()); ++p) {
            double span = double(death[p]) - birth[p];
            if (span <= 0)
                continue;
            if (total >= capacity)
                return -2;
            bars[2 * total] = birth[p];
            bars[2 * total + 1] = death[p];
            ++total;
            if (span > maxlife) {
                maxlife = span;
                which = p;
            }
        }
        if (!cocycle || !which)
            return total;
        vector<int> val(birth.size());
        val[which] = 1;
        for (int p = 1; p < int(birth.size()); ++p) {
            if (died[p] < died[which]) {
                int v = 0;
                for (auto [i, q] : killers[p])
                    if (i < p)
                        v -= q * val[i];
                val[p] = f3(v);
            }
        }
        double target = 0.5 * (double(birth[which]) + death[which]);
        for (auto [d, edge] : edges) {
            if (d > target)
                break;
            int v = via[edge], i = edge / n, j = edge % n;
            int x = v > 0 ? f3(cocycle[i * n + v - 1] + cocycle[(v - 1) * n + j]) : val[-v];
            cocycle[edge] = x;
            cocycle[j * n + i] = -x;
        }
        return total;
    }
};
extern "C" int h1(int n, const float *d, float *bars, int capacity, int8_t *alpha) {
    if (n < 3 || n > 10000 || !d || !bars || capacity < 1)
        return -3;
    try {
        return Graph(n, d).run(bars, capacity, alpha);
    } catch (...) {
        return -4;
    }
}
