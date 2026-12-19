// Independent comparison-matrix bounds on Z6 x Z3, with coordinates
// (x+y mod 6, y mod 3). One step in +x adds 1, one in +y adds 7.
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <iostream>
#include <vector>

int translate(int p, int q, int sign = 1) {
    return (p%6 + sign*(q%6) + 6)%6 + 6*((p/6 + sign*(q/6) + 3)%3);
}

struct Row {
    int exchange[36], hop[4], degree = 0;
};

void sector(int h, int d) {
    const int dir[4] = {1, 7, 5, 17};
    std::vector<int> idx(1<<18, -1), bits;
    for (int i = 0; i < (1<<18); ++i) {
        if (!(i & h) && __builtin_popcount(i) == d) {
            idx[i] = bits.size();
            bits.push_back(i);
        }
    }
    const int n = bits.size();
    std::vector<Row> A(n);
    for (int i = 0; i < n; ++i) {
        const int b = bits[i];
        auto &row = A[i];
        for (int u = h; u < 18; ++u) {
            for (int v : {translate(u, 1), translate(u, 7)}) {
                if (v < h || !(((b>>u) ^ (b>>v)) & 1)) continue;
                int k = idx[b ^ (1<<u) ^ (1<<v)];
                assert(k >= 0 && row.degree < 36);
                row.exchange[row.degree++] = k;
            }
        }
        // Move spin at the new hole to site zero, then recenter.
        if (h) for (int e = 0; e < 4; ++e) {
            int c = 0;
            for (int u = 1; u < 18; ++u) if ((b>>u) & 1) {
                int v = translate(u == dir[e] ? 0 : u, dir[e], -1);
                c |= 1<<v;
            }
            int k = idx[c];
            assert(k >= 0);
            row.hop[e] = k;
        }
    }

    std::vector<int> exchanges;
    for (int j = 30000; j <= 100000; j += 5000) exchanges.push_back(j);
    if (h) exchanges.insert(exchanges.end(), {36523, 36532, 36528});
    std::vector<double> x(n, 1), y(n);
    std::vector<int64_t> v(n);
    for (int j : exchanges) {
        // The parent comparison matrix scales linearly in J, so reuse its vector.
        if (h || j == 30000) {
            std::fill(x.begin(), x.end(), 1);
            if (h || d) for (int iter = 0; iter < 180; ++iter) {
                double peak = 0;
                for (int i = 0; i < n; ++i) {
                    const auto &r = A[i];
                    double u = x[i]*r.degree, t = 0;
                    for (int k = 0; k < r.degree; ++k) u += x[r.exchange[k]];
                    if (h) for (int k : r.hop) t += x[k];
                    y[i] = u*j + 200000*t;
                    peak = std::max(peak, y[i]);
                }
                for (int i = 0; i < n; ++i) x[i] = y[i]/peak;
            }
            for (int i = 0; i < n; ++i) {
                assert(0 <= x[i] && x[i] <= 1);
                v[i] = std::max<int64_t>(1, x[i]*(1<<29));
                assert(v[i] > 0 && v[i] <= (1<<29));
            }
        }
        // Only the following integer comparison determines the radius.
        int R = 0;
        for (int i = 0; i < n; ++i) {
            const auto &r = A[i];
            int64_t u = v[i]*r.degree, t = 0;
            for (int k = 0; k < r.degree; ++k) u += v[r.exchange[k]];
            if (h) for (int k : r.hop) t += v[k];
            __int128 num = (u*j + 200000*t)*(__int128)1024;
            int64_t den = 200000*v[i];
            assert(num >= 0 && den > 0 && num < 25*1024*(__int128)den);
            R = std::max(R, (int)((num + den - 1)/den));
        }
        std::cout << h << " " << d << " " << j << " " << R << '\n';
    }
}

int main() {
    for (int h : {0, 1}) for (int d = 0; d < 10-h; ++d) sector(h, d);
}
