// Copyright 2026 Edgar Chávez and contributors
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

/* levenshtein.hpp -- bit-parallel edit distance on byte strings.
 *
 * Myers (JACM 1999) in Hyyro's global-distance form: one 64-bit word when the
 * pattern has at most 64 bytes, blocks of words otherwise. The distance is
 * over BYTES: for UTF-8 text with multi-byte characters it is a metric, but
 * not the edit distance over characters.
 *
 * Self-contained (standard library only) so other projects can vendor it.
 */
#pragma once
#include <cstdint>
#include <cstring>
#include <vector>

namespace lev {

struct Str { const uint8_t *p; int32_t len; };

/* A pattern compiled once and matched against many texts. The match table
 * lives in per-thread scratch: at most ONE Pattern per thread may be alive. */
class Pattern {
public:
    explicit Pattern(Str s) : s_(s), W_(s.len <= 64 ? 1 : (s.len + 63) / 64) {
        std::vector<uint64_t> &t = table();
        if (t.size() < (size_t)W_ * 256) t.resize((size_t)W_ * 256, 0);
        eq_ = t.data();
        for (int32_t i = 0; i < s_.len; i++)
            eq_[(size_t)s_.p[i] * W_ + (i >> 6)] |= 1ull << (i & 63);
    }
    ~Pattern() {                                  /* zero only what was set */
        for (int32_t i = 0; i < s_.len; i++)
            eq_[(size_t)s_.p[i] * W_ + (i >> 6)] = 0;
    }
    Pattern(const Pattern &) = delete;
    Pattern &operator=(const Pattern &) = delete;

    int32_t distance(Str t) const {
        if (s_.len == 0) return t.len;
        if (t.len == 0) return s_.len;
        return W_ == 1 ? one_word(t) : blocks(t);
    }

private:
    Str       s_;
    int       W_;
    uint64_t *eq_;

    static std::vector<uint64_t> &table() {
        static thread_local std::vector<uint64_t> t(256, 0);
        return t;
    }
    int32_t one_word(Str t) const {
        uint64_t Pv = ~0ull, Mv = 0;
        const int top = s_.len - 1;
        int32_t score = s_.len;
        for (int32_t j = 0; j < t.len; j++) {
            const uint64_t Eq = eq_[t.p[j]];
            const uint64_t Xv = Eq | Mv;
            const uint64_t Xh = (((Eq & Pv) + Pv) ^ Pv) | Eq;
            uint64_t Ph = Mv | ~(Xh | Pv), Mh = Pv & Xh;
            score += (int32_t)((Ph >> top) & 1) - (int32_t)((Mh >> top) & 1);
            Ph = (Ph << 1) | 1;                   /* row 0 grows by one */
            Mh <<= 1;
            Pv = Mh | ~(Xv | Ph);
            Mv = Ph & Xv;
        }
        return score;
    }
    int32_t blocks(Str t) const {
        static thread_local std::vector<uint64_t> P, M;
        P.assign((size_t)W_, ~0ull);
        M.assign((size_t)W_, 0);
        const int top = (s_.len - 1) & 63;
        int32_t score = s_.len;
        for (int32_t j = 0; j < t.len; j++) {
            const uint64_t *eq = eq_ + (size_t)t.p[j] * W_;
            uint64_t hp = 1, hm = 0;              /* row 0 grows by one */
            for (int b = 0; b < W_; b++) {
                const uint64_t Pv = P[b], Mv = M[b];
                const uint64_t Xv = eq[b] | Mv, Eq = eq[b] | hm;
                const uint64_t Xh = (((Eq & Pv) + Pv) ^ Pv) | Eq;
                uint64_t Ph = Mv | ~(Xh | Pv), Mh = Pv & Xh;
                if (b == W_ - 1)
                    score += (int32_t)((Ph >> top) & 1) - (int32_t)((Mh >> top) & 1);
                const uint64_t op = Ph >> 63, om = Mh >> 63;
                Ph = (Ph << 1) | hp;
                Mh = (Mh << 1) | hm;
                P[b] = Mh | ~(Xv | Ph);
                M[b] = Ph & Xv;
                hp = op; hm = om;
            }
        }
        return score;
    }
};

/* one pair: the shorter string is compiled */
static inline int32_t distance(Str a, Str b) {
    return a.len <= b.len ? Pattern(a).distance(b) : Pattern(b).distance(a);
}

}  /* namespace lev */
