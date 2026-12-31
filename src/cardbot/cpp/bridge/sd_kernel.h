#pragma once
// Empirical 5-bin Single-Dummy (SD) trick kernel over Double-Dummy (DD) tricks.
//
// Models the conditional residual distribution P(delta in {-2, -1, 0, +1, +2} |
// is_nt, level_cat, doubled, dd_margin_bin) learned from historical CardBot full-play
// tables, and evaluates exact pairwise expected IMP / MP differences across the
// trick-outcome product distribution.

#include "bridge/scoring.h"

#include <algorithm>
#include <array>
#include <cmath>

namespace bridge {

struct SdLeaf {
    bool passed_out = true;
    int level = 0;        // 1..7
    int strain = 0;       // 0=C, 1=D, 2=H, 3=S, 4=NT
    int declarer = 0;     // 0..3
    int decl_team = 0;    // 0=NS, 1=EW
    int doubled = 0;      // 0, 1, 2
    bool decl_vul = false;
    int dd_tricks = 0;    // 0..13
    int my_team = 0;      // team whose perspective scores are signed for
    bool down_doubled = false;  // penalize failing (tr < 6 + level) bins as doubled when undoubled
};

/**
 * 5-bin empirical SD-minus-DD residual probabilities for delta in {-2, -1, 0, +1, +2}.
 * Indexed by [is_nt 0..1][lvl_cat 0..2 (part,game,slam)][dbl 0..1][margin_bin 0..2 (down,exact,over)].
 */
inline const std::array<double, 5>& sdKernelProbs(int level, int strain, int doubled, int dd_tricks) {
    static constexpr std::array<double, 5> kTable[2][3][2][3] = {
        // Suit (is_nt = 0)
        {
                // lvl_cat = 0 (partscore)
                {
                    // dbl = 0
                    {
                        {0.0120, 0.0795, 0.5070, 0.3199, 0.0816},  // mb=0 (DD down)
                        {0.0085, 0.1330, 0.6226, 0.2122, 0.0237},  // mb=1 (DD exact)
                        {0.0612, 0.2134, 0.6005, 0.1177, 0.0072},  // mb=2 (DD over)
                    },
                    // dbl = 1
                    {
                        {0.0007, 0.0823, 0.6163, 0.2424, 0.0583},
                        {0.0179, 0.0994, 0.5803, 0.2798, 0.0226},
                        {0.0146, 0.1955, 0.6214, 0.1424, 0.0261},
                    },
                },
                // lvl_cat = 1 (game)
                {
                    // dbl = 0
                    {
                        {0.0086, 0.1008, 0.5143, 0.3165, 0.0598},
                        {0.0239, 0.1160, 0.6638, 0.1757, 0.0206},
                        {0.0474, 0.2663, 0.6094, 0.0722, 0.0047},
                    },
                    // dbl = 1
                    {
                        {0.0156, 0.0417, 0.5841, 0.2995, 0.0591},
                        {0.0091, 0.0749, 0.6530, 0.2314, 0.0317},
                        {0.0208, 0.1936, 0.6092, 0.1605, 0.0160},
                    },
                },
                // lvl_cat = 2 (slam)
                {
                    // dbl = 0
                    {
                        {0.0228, 0.1620, 0.4803, 0.2305, 0.1044},
                        {0.0210, 0.1668, 0.7768, 0.0326, 0.0029},
                        {0.0235, 0.1830, 0.7636, 0.0281, 0.0017},
                    },
                    // dbl = 1
                    {
                        {0.0058, 0.0602, 0.6240, 0.2578, 0.0523},
                        {0.0115, 0.0744, 0.7038, 0.1907, 0.0197},
                        {0.0245, 0.2024, 0.6158, 0.1386, 0.0187},
                    },
                },
            },
            // Notrump (is_nt = 1)
            {
                // lvl_cat = 0 (partscore)
                {
                    // dbl = 0
                    {
                        {0.0079, 0.0620, 0.4327, 0.2710, 0.2264},
                        {0.0732, 0.1424, 0.3422, 0.2743, 0.1679},
                        {0.0636, 0.2241, 0.5228, 0.1386, 0.0510},
                    },
                    // dbl = 1
                    {
                        {0.0037, 0.0485, 0.3660, 0.3337, 0.2482},
                        {0.0222, 0.0984, 0.5406, 0.2269, 0.1119},
                        {0.0423, 0.3162, 0.3532, 0.2739, 0.0144},
                    },
                },
                // lvl_cat = 1 (game)
                {
                    // dbl = 0
                    {
                        {0.0421, 0.1202, 0.4573, 0.1523, 0.2280},
                        {0.0486, 0.1579, 0.4246, 0.2422, 0.1267},
                        {0.0935, 0.2064, 0.4935, 0.1856, 0.0210},
                    },
                    // dbl = 1
                    {
                        {0.0079, 0.0801, 0.4170, 0.2600, 0.2350},
                        {0.0305, 0.1350, 0.4859, 0.2415, 0.1071},
                        {0.0432, 0.3020, 0.4022, 0.2379, 0.0147},
                    },
                },
                // lvl_cat = 2 (slam)
                {
                    // dbl = 0
                    {
                        {0.0347, 0.1116, 0.5182, 0.1935, 0.1420},
                        {0.0586, 0.0898, 0.6492, 0.1291, 0.0732},
                        {0.0607, 0.2568, 0.5949, 0.0751, 0.0125},
                    },
                    // dbl = 1
                    {
                        {0.0089, 0.0652, 0.3941, 0.2925, 0.2394},
                        {0.0328, 0.1202, 0.4974, 0.2346, 0.1151},
                        {0.0518, 0.2874, 0.4077, 0.2355, 0.0176},
                    },
                },
            },
    };

    const int is_nt = (strain == kNT) ? 1 : 0;
    const int lvl_cat =
        (level >= 6) ? 2
                     : (((is_nt && level >= 3) || ((strain == kHearts || strain == kSpades) && level >= 4) ||
                         ((strain == kClubs || strain == kDiamonds) && level >= 5))
                            ? 1
                            : 0);
    const int dbl = (doubled >= 1) ? 1 : 0;
    const int margin = dd_tricks - (6 + level);
    const int mb = (margin < 0) ? 0 : ((margin == 0) ? 1 : 2);
    return kTable[is_nt][lvl_cat][dbl][mb];
}

inline void sdLeafDistribution(const SdLeaf& lf, std::array<int, 5>& out_scores,
                               std::array<double, 5>& out_probs, int& out_n) {
    if (lf.passed_out) {
        out_n = 1;
        out_scores[0] = 0;
        out_probs[0] = 1.0;
        return;
    }
    out_n = 5;
    const auto& p = sdKernelProbs(lf.level, lf.strain, lf.doubled, lf.dd_tricks);
    const int sign = (lf.my_team == lf.decl_team) ? 1 : -1;
    for (int k = 0; k < 5; ++k) {
        const int tr = std::clamp(lf.dd_tricks + (k - 2), 0, 13);
        const int under = (6 + lf.level) - tr;
        const int eff_dbl = (lf.down_doubled && lf.doubled == 0 &&
                             (under >= 2 || (under > 0 && lf.level >= 4)))
                                ? 1
                                : lf.doubled;
        const int dsc = contractScore(lf.level, lf.strain, eff_dbl, lf.decl_vul, tr);
        out_scores[std::size_t(k)] = sign * dsc;
        out_probs[std::size_t(k)] = p[std::size_t(k)];
    }
}

inline bool sameSdOutcome(const SdLeaf& a, const SdLeaf& b) {
    if (a.passed_out && b.passed_out) return true;
    if (a.passed_out != b.passed_out) return false;
    return a.level == b.level && a.strain == b.strain && a.declarer == b.declarer &&
           a.doubled == b.doubled && a.down_doubled == b.down_doubled;
}

inline double expectedSdScore(const SdLeaf& lf) {
    if (lf.passed_out) return 0.0;
    std::array<int, 5> sc{};
    std::array<double, 5> pr{};
    int n = 0;
    sdLeafDistribution(lf, sc, pr, n);
    double ev = 0.0;
    for (int i = 0; i < n; ++i) ev += pr[std::size_t(i)] * double(sc[std::size_t(i)]);
    return ev;
}

inline double expectedSdImpDiff(const SdLeaf& a, const SdLeaf& b) {
    if (sameSdOutcome(a, b)) return 0.0;
    std::array<int, 5> sa{}, sb{};
    std::array<double, 5> pa{}, pb{};
    int na = 0, nb = 0;
    sdLeafDistribution(a, sa, pa, na);
    sdLeafDistribution(b, sb, pb, nb);
    double ev = 0.0;
    for (int i = 0; i < na; ++i) {
        for (int j = 0; j < nb; ++j) {
            ev += pa[std::size_t(i)] * pb[std::size_t(j)] *
                  double(impFromDiff(sa[std::size_t(i)] - sb[std::size_t(j)]));
        }
    }
    return ev;
}

inline double expectedSdMpWin(const SdLeaf& a, const SdLeaf& b) {
    if (sameSdOutcome(a, b)) return 0.5;
    std::array<int, 5> sa{}, sb{};
    std::array<double, 5> pa{}, pb{};
    int na = 0, nb = 0;
    sdLeafDistribution(a, sa, pa, na);
    sdLeafDistribution(b, sb, pb, nb);
    double ev = 0.0;
    for (int i = 0; i < na; ++i) {
        for (int j = 0; j < nb; ++j) {
            const int va = sa[std::size_t(i)];
            const int vb = sb[std::size_t(j)];
            const double w = (va > vb) ? 1.0 : ((va == vb) ? 0.5 : 0.0);
            ev += pa[std::size_t(i)] * pb[std::size_t(j)] * w;
        }
    }
    return ev;
}

}  // namespace bridge
