// Standalone C ABI implementation for CardBot v4/v5 native C++ card play.
// Compiles cleanly with zero bidding-model or DDS dependencies (GCC, Clang, MSVC, C++20).

#define CARDBOT_C_BUILD 1
#define CARDBOT_NO_DDS 1
#include "cardbot_c_api.h"

#include "bridge/card.h"
#include "bridge/deal.h"
#include "bridge/encoder.h"
#include "bridge/play_model_v5.h"
#include "bridge/sampler.h"
#include "bridge/scoring.h"
#include "cardbot/search.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <exception>
#include <memory>
#include <random>
#include <string>
#include <vector>

struct CbEngine {
    bridge::DualQModelV5 suit_q;
    bridge::DualQModelV5 nt_q;
    bridge::BeliefModelV5 suit_belief;
    bridge::BeliefModelV5 nt_belief;
    int default_threads = 4;
};

namespace {

using namespace bridge;

void writeErr(char* err_buf, int32_t err_cap, const std::string& msg) {
    if (!err_buf || err_cap <= 0) return;
    const std::size_t n = std::min<std::size_t>(msg.size(), std::size_t(err_cap - 1));
    std::memcpy(err_buf, msg.data(), n);
    err_buf[n] = '\0';
}

// Fearnhead-Clifford (2003) minimum-variance unbiased stratified resampling without replacement.
// Exact match to bridge::optimalStratifiedResample in cpp/bridge/search.cpp.
void stratifiedResample(
    std::vector<std::size_t>& active_idx,
    const std::vector<double>& ll_tot,
    std::size_t target_k,
    double inv_t,
    std::mt19937_64& rng,
    std::vector<double>& out_wts) {
    const std::size_t n = active_idx.size();
    out_wts.clear();
    if (n == 0 || target_k == 0) {
        active_idx.clear();
        return;
    }

    std::sort(active_idx.begin(), active_idx.end(), [&](std::size_t a, std::size_t b) {
        if (ll_tot[a] != ll_tot[b]) return ll_tot[a] > ll_tot[b];
        return a < b;
    });

    const double mx_ll = ll_tot[active_idx[0]];
    std::vector<double> probs(n, 0.0);
    double sum_p = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double z = (ll_tot[active_idx[i]] - mx_ll) * inv_t;
        probs[i] = (z > -700.0) ? std::exp(z) : 0.0;
        sum_p += probs[i];
    }
    if (sum_p <= 0.0) {
        const std::size_t k = std::min(n, target_k);
        active_idx.resize(k);
        out_wts.assign(k, 1.0 / double(k));
        return;
    }
    const double inv_sum = 1.0 / sum_p;
    for (double& p : probs) p *= inv_sum;

    if (n <= target_k) {
        out_wts = std::move(probs);
        return;
    }

    std::size_t n_pos = n;
    while (n_pos > 0 && probs[n_pos - 1] <= 0.0) --n_pos;
    if (n_pos <= target_k) {
        active_idx.resize(target_k);
        out_wts.assign(probs.begin(), probs.begin() + std::ptrdiff_t(target_k));
        return;
    }

    std::vector<double> suf(n_pos + 1, 0.0);
    for (std::size_t i = n_pos; i-- > 0;) {
        suf[i] = suf[i + 1] + probs[i];
    }

    std::size_t m = 0;
    double c = suf[0] / double(target_k);
    while (m + 1 < target_k && probs[m] > c) {
        ++m;
        c = suf[m] / double(target_k - m);
    }

    const std::size_t r = target_k - m;
    std::vector<std::size_t> kept_idx;
    kept_idx.reserve(target_k);
    out_wts.reserve(target_k);

    for (std::size_t i = 0; i < m; ++i) {
        kept_idx.push_back(active_idx[i]);
        out_wts.push_back(probs[i]);
    }

    if (r > 0) {
        std::uniform_real_distribution<double> udist(0.0, 1.0);
        const double u = udist(rng);
        double acc = 0.0;
        std::size_t picked = 0;
        for (std::size_t i = m; i < n_pos && picked < r; ++i) {
            acc += probs[i];
            if (acc >= (u + double(picked)) * c) {
                kept_idx.push_back(active_idx[i]);
                out_wts.push_back(c);
                ++picked;
            }
        }
        for (std::size_t i = n_pos; i-- > m && picked < r;) {
            const std::size_t cand = active_idx[i];
            bool already = false;
            for (std::size_t k = m; k < kept_idx.size(); ++k) {
                if (kept_idx[k] == cand) {
                    already = true;
                    break;
                }
            }
            if (!already) {
                kept_idx.push_back(cand);
                out_wts.push_back(c);
                ++picked;
            }
        }
    }

    double wsum = 0.0;
    for (double w : out_wts) wsum += w;
    if (wsum > 0.0) {
        const double inv_w = 1.0 / wsum;
        for (double& w : out_wts) w *= inv_w;
    }
    active_idx = std::move(kept_idx);
}

struct FourthHandPenalty {
    int card = 0;
    int slot = 0;
    double eps = 1.0;
};

std::vector<FourthHandPenalty> computeFourthHandPenalties(
    const BridgeGame& g, const std::array<int, 3>& hidden_seats, int nh,
    const std::array<std::array<double, 3>, kCards>& m_raw) {
    std::vector<FourthHandPenalty> out;
    if (nh < 2 || g.nPlies() < 4) return out;

    std::array<int, 4> slot_of{-1, -1, -1, -1};
    for (int k = 0; k < nh; ++k) slot_of[std::size_t(hidden_seats[std::size_t(k)])] = k;

    const int strain = g.contract().strain;
    const int decl_team = g.contract().declarerTeam();
    const auto& hist = g.history();
    const int n_tricks = g.nPlies() / 4;

    std::array<std::array<double, 3>, kCards> min_eps;
    for (auto& row : min_eps) row.fill(1.0);

    for (int t = 0; t < n_tricks; ++t) {
        TrickState tr{};
        tr.n = 4;
        for (int p = 0; p < 4; ++p) {
            const auto& rec = hist[std::size_t(4 * t + p)];
            tr.seats[std::size_t(p)] = int(rec.seat);
            tr.cards[std::size_t(p)] = int(rec.card);
        }
        const int led_su = suitOf(tr.cards[0]);
        const int seat4 = tr.seats[3];
        const int c4 = tr.cards[3];
        const int slot4 = slot_of[std::size_t(seat4)];
        if (slot4 < 0 || suitOf(c4) != led_su) continue;

        const int wi = trickWinnerIndex(tr, strain);
        const int win_seat = tr.seats[std::size_t(wi)];
        const int wc = tr.cards[std::size_t(wi)];
        if (suitOf(wc) != led_su || teamOf(win_seat) == teamOf(seat4)) continue;

        const int wc_rk = rankOf(wc);
        const bool seat4_is_def = (teamOf(seat4) != decl_team);
        double eps = 0.0;
        if (strain == kNT) {
            if (seat4_is_def && wc_rk >= 9) eps = 0.06;
        } else {
            const bool is_trump_suit = (led_su == strain);
            if (seat4_is_def) {
                eps = is_trump_suit ? 0.05 : 0.03;
            } else if (!is_trump_suit && wc_rk >= 9) {
                eps = 0.05;
            }
        }
        if (eps <= 0.0) continue;

        for (int rk = wc_rk + 1; rk < 13; ++rk) {
            const int hi = makeCard(led_su, rk);
            if (m_raw[std::size_t(hi)][std::size_t(slot4)] <= 0.0) continue;
            int n_pos = 0;
            for (int k = 0; k < nh; ++k) {
                if (m_raw[std::size_t(hi)][std::size_t(k)] > 0.0) ++n_pos;
            }
            if (n_pos >= 2 && eps < min_eps[std::size_t(hi)][std::size_t(slot4)]) {
                min_eps[std::size_t(hi)][std::size_t(slot4)] = eps;
            }
        }
    }

    for (int c = 0; c < kCards; ++c) {
        for (int k = 0; k < nh; ++k) {
            if (min_eps[std::size_t(c)][std::size_t(k)] < 0.999) {
                out.push_back(FourthHandPenalty{c, k, min_eps[std::size_t(c)][std::size_t(k)]});
            }
        }
    }
    return out;
}

std::vector<int> touchingGroups(const BridgeGame& g, int seat, const std::vector<int>& legal) {
    Mask completed_played = 0;
    const int n_done = (g.nPlies() / 4) * 4;
    const auto& hist = g.history();
    for (int p = 0; p < n_done; ++p) {
        completed_played |= bit(int(hist[std::size_t(p)].card));
    }
    const Mask other_unplayed = kAllCards & ~(completed_played | g.hand(seat));

    std::vector<int> group(legal.size(), 0);
    for (std::size_t i = 0; i < legal.size(); ++i) {
        group[i] = int(i);
        if (i == 0) continue;
        const int prev = legal[i - 1];
        const int cur = legal[i];
        if (suitOf(prev) == suitOf(cur)) {
            bool sep = false;
            for (int c = prev + 1; c < cur; ++c) {
                if (other_unplayed & bit(c)) {
                    sep = true;
                    break;
                }
            }
            if (!sep) group[i] = group[i - 1];
        }
    }
    return group;
}

// Reconstruct an imperfect-information BridgeGame + exact Observation from CbPosition.
// Visible seats receive (played_by_seat | known_rem); hidden seats receive only played_by_seat so
// replaying the play history can never falsely trip follow-suit on an arbitrary hidden partition,
// and obs.hand_counts is set to the exact remaining counts (13 - popcount(played_by_seat[s])).
bool buildGameAndObs(const CbPosition& pos, BridgeGame& g_out, Observation& obs_out) {
    if (pos.seat < 0 || pos.seat >= 4 || pos.declarer < 0 || pos.declarer >= 4) return false;
    if (pos.strain < 0 || pos.strain > 4 || pos.level < 1 || pos.level > 7) return false;
    if (pos.doubled < 0 || pos.doubled > 2) return false;
    if (pos.n_calls < 0 || pos.n_calls > CB_MAX_AUCTION_CALLS) return false;
    if (pos.n_plies < 0 || pos.n_plies >= CB_MAX_PLIES) return false;

    Contract ct{};
    ct.level = pos.level;
    ct.strain = pos.strain;
    ct.doubled = pos.doubled;
    ct.declarer = pos.declarer;
    ct.vul_ns = (pos.vul_ns != 0);
    ct.vul_ew = (pos.vul_ew != 0);
    ct.ns_sys = std::uint8_t(std::max(0, std::min(31, int(pos.ns_sys_id))));
    ct.ew_sys = std::uint8_t(std::max(0, std::min(31, int(pos.ew_sys_id))));
    if (pos.n_calls > 0) {
        ct.auction.dealer = std::uint8_t(pos.dealer & 3);
        ct.auction.n_calls = std::uint8_t(pos.n_calls);
        for (int i = 0; i < pos.n_calls; ++i) ct.auction.calls[std::size_t(i)] = pos.calls[i];
    }
    if (pos.has_bidinfo) {
        ct.has_bidinfo = true;
        for (int i = 0; i < 15; ++i) {
            ct.seat_bidinfo[std::size_t(pos.seat)][std::size_t(i)] = pos.seat_bidinfo[i];
        }
    }

    // First trace trick winners to assign every played card to the exact seat that played it.
    std::array<Mask, 4> played_by_seat{0, 0, 0, 0};
    int leader = ct.openingLeader();
    TrickState cur{};
    for (int p = 0; p < pos.n_plies; ++p) {
        const int c = int(pos.play_cards[p]);
        if (c < 0 || c >= kCards) return false;
        const int s = (cur.n == 0) ? leader : lhoOf(cur.seats[std::size_t(cur.n - 1)]);
        played_by_seat[std::size_t(s)] |= bit(c);
        cur.cards[std::size_t(cur.n)] = c;
        cur.seats[std::size_t(cur.n)] = s;
        ++cur.n;
        if (cur.n == 4) {
            const int wi = trickWinnerIndex(cur, ct.strain);
            leader = cur.seats[std::size_t(wi)];
            cur = TrickState{};
        }
    }

    // Initial hands for replay: exact initial hands for visible seats, played_by_seat for hidden seats.
    const int dummy = ct.dummy();
    const int decl = ct.declarer;
    const bool dum_vis = (pos.dummy_visible != 0) || (pos.seat == dummy) || (pos.n_plies >= 1);
    const bool decl_vis = (pos.seat == decl) || (pos.seat == dummy);

    std::array<Mask, 4> init_hands = played_by_seat;
    init_hands[std::size_t(pos.seat)] |= pos.own_mask;
    if (dum_vis) init_hands[std::size_t(dummy)] |= pos.dummy_mask;
    if (decl_vis) init_hands[std::size_t(decl)] |= pos.decl_mask;

    BridgeGame g(init_hands, ct, BridgeGame::PayoffMode::kDuplicateScore);
    for (int p = 0; p < pos.n_plies; ++p) {
        g.apply(int(pos.play_cards[p]));
    }
    if (g.toMove() != pos.seat) return false;

    Observation obs = g.observe(pos.seat);
    obs.dummy_visible = dum_vis;
    if (!dum_vis) obs.dummy_hand = 0;
    for (int s = 0; s < 4; ++s) {
        obs.hand_counts[std::size_t(s)] = kHandSize - popcount(played_by_seat[std::size_t(s)]);
    }

    g_out = std::move(g);
    obs_out = std::move(obs);
    return true;
}

// Partner-only Bayesian opening-lead carding log-likelihood matching bridge::openingLeadCardingLogLik
// (universal honor-deny Q->!K / J->!Q / T->!J, top of doubleton, honor-sequence support; safe across all BEN lead systems).
double openingLeadCardingLogLik(Mask lho_init_hand, int lead_card, bool apply_honor_deny) {
    const int led_su = suitOf(lead_card);
    const int lead_r = rankOf(lead_card);
    const int bits = suitBits(lho_init_hand, led_su);
    if (!((bits >> lead_r) & 1)) return 0.0;
    const int n = popcount(Mask(bits));
    if (n <= 1) return 0.0;

    double ll = 0.0;
    // 1. Universal honor-top deny: Q denies K, J denies Q, T denies J
    if (apply_honor_deny) {
        if (lead_r == 10 && (bits & (1 << 11))) ll -= 2.5;
        else if (lead_r == 9 && (bits & (1 << 10))) ll -= 2.5;
        else if (lead_r == 8 && (bits & (1 << 9))) ll -= 2.0;
    }
    // 2. Universal doubleton rule: top of doubleton is led (never small from Hx/xx)
    if (n == 2) {
        const int higher_mask = bits & ~((1 << (lead_r + 1)) - 1);
        if (higher_mask != 0) ll -= 2.5;
        return ll;
    }
    // 3. Universal honor-sequence support (n >= 3): leading Q/J/K favors touching support
    if (lead_r == 10 && !(bits & (1 << 9))) ll -= 1.0;
    else if (lead_r == 9 && !(bits & (1 << 8))) ll -= 1.0;
    else if (lead_r == 11 && !(bits & ((1 << 12) | (1 << 10)))) ll -= 1.5;
    return ll;
}

const DualQModelV5* pickQ(const CbEngine* eng, int strain) {
    const auto* m = (strain == kNT) ? &eng->nt_q : &eng->suit_q;
    return m->loaded() ? m : nullptr;
}

const BeliefModelV5* pickBelief(const CbEngine* eng, int strain) {
    const auto* m = (strain == kNT) ? &eng->nt_belief : &eng->suit_belief;
    return m->loaded() ? m : nullptr;
}

}  // namespace

extern "C" {

CB_API int32_t cb_abi_version(void) {
    return CB_ABI_VERSION;
}

CB_API CbEngine* cb_engine_create(
    const char* suit_q_path,
    const char* nt_q_path,
    const char* suit_belief_path,
    const char* nt_belief_path,
    int32_t default_threads,
    char* err_buf,
    int32_t err_cap) {
    try {
        auto eng = std::make_unique<CbEngine>();
        eng->default_threads = std::max(1, int(default_threads));

        if (!suit_q_path || !*suit_q_path || !eng->suit_q.load(suit_q_path)) {
            writeErr(err_buf, err_cap, std::string("Failed to load suit Q model: ") + (suit_q_path ? suit_q_path : "(null)"));
            return nullptr;
        }
        if (!nt_q_path || !*nt_q_path || !eng->nt_q.load(nt_q_path)) {
            writeErr(err_buf, err_cap, std::string("Failed to load NT Q model: ") + (nt_q_path ? nt_q_path : "(null)"));
            return nullptr;
        }
        if (suit_belief_path && *suit_belief_path && !eng->suit_belief.load(suit_belief_path)) {
            writeErr(err_buf, err_cap, std::string("Failed to load suit belief model: ") + suit_belief_path);
            return nullptr;
        }
        if (nt_belief_path && *nt_belief_path && !eng->nt_belief.load(nt_belief_path)) {
            writeErr(err_buf, err_cap, std::string("Failed to load NT belief model: ") + nt_belief_path);
            return nullptr;
        }
        return eng.release();
    } catch (const std::exception& e) {
        writeErr(err_buf, err_cap, e.what());
        return nullptr;
    } catch (...) {
        writeErr(err_buf, err_cap, "Unknown C++ exception in cb_engine_create");
        return nullptr;
    }
}

CB_API void cb_engine_destroy(CbEngine* eng) {
    delete eng;
}

CB_API void cb_engine_info(
    const CbEngine* eng,
    int32_t* suit_q_ver,
    int32_t* nt_q_ver,
    int32_t* suit_belief_ver,
    int32_t* nt_belief_ver) {
    if (!eng) return;
    if (suit_q_ver) *suit_q_ver = eng->suit_q.loaded() ? eng->suit_q.version() : 0;
    if (nt_q_ver) *nt_q_ver = eng->nt_q.loaded() ? eng->nt_q.version() : 0;
    if (suit_belief_ver) *suit_belief_ver = eng->suit_belief.loaded() ? eng->suit_belief.version() : 0;
    if (nt_belief_ver) *nt_belief_ver = eng->nt_belief.loaded() ? eng->nt_belief.version() : 0;
}

CB_API int32_t cb_sample_candidates(
    const CbEngine* eng,
    const CbPosition* pos,
    const CbSampleConfig* cfg,
    int32_t max_cands,
    uint64_t* out_cand_hands,
    double* out_base_ll,
    CbSampleOutput* out_meta) {
    if (!eng || !pos || !cfg || !out_meta || max_cands < 0) return -1;
    try {
        std::memset(out_meta, 0, sizeof(CbSampleOutput));
        BridgeGame g;
        Observation obs;
        if (!buildGameAndObs(*pos, g, obs)) return -2;

        const int seat = pos->seat;
        const int strain = pos->strain;
        const int n_plies = g.nPlies();
        const bool is_mp = (pos->matchpoint != 0);
        const auto legal = g.legalActions();
        const int nl = int(legal.size());
        if (nl <= 0 || nl > CB_MAX_LEGAL) return -3;

        out_meta->n_legal = nl;
        for (int i = 0; i < nl; ++i) out_meta->legal_cb[i] = legal[std::size_t(i)];

        // 1. Root DualQV5Seq Q values & calibrated policy probabilities
        const auto* dq5 = pickQ(eng, strain);
        if (!dq5) return -4;

        std::array<float, kCards * kBridgeV5CardDim> cf;
        std::array<float, kBridgeV5GlobDim> gf;
        encodeBridgeV5(g, seat, cf.data(), gf.data());
        if (cfg->mask_bidinfo == 2) {
            // glob_feat[50..65) = rich[570..585) BEN bidinfo block
            std::memset(gf.data() + 50, 0, 15 * sizeof(float));
        }

        int leg_cc[CB_MAX_LEGAL];
        for (int i = 0; i < nl; ++i) leg_cc[i] = canonCard(legal[std::size_t(i)], strain);
        dq5->forwardQAndProbs(g, seat, cf.data(), gf.data(), leg_cc, nl,
                              out_meta->root_q, out_meta->fast_probs, is_mp);
        int best_k = 0;
        for (int i = 1; i < nl; ++i) {
            if (out_meta->fast_probs[i] > out_meta->fast_probs[best_k]) best_k = i;
        }
        out_meta->prior_idx = best_k;

        // Fast exit on forced singleton (no world sampling needed)
        if (nl == 1 || max_cands == 0 || cfg->n_draw <= 0) {
            out_meta->n_cands = 0;
            return 0;
        }
        if (!out_cand_hands || !out_base_ll) return -1;

        // 2. Exact DP sampler + BeliefModelV5 + optional 4th-hand logical inference
        const BridgeSampler sampler(obs);
        const auto& hseats = sampler.hiddenSeats();
        const int nh = sampler.numHiddenSeats();
        out_meta->n_hidden = nh;
        for (int k = 0; k < nh; ++k) out_meta->hidden_seats[k] = hseats[std::size_t(k)];

        const auto* b5 = pickBelief(eng, strain);
        const bool run_belief = (b5 != nullptr && nh >= 2) &&
                                (n_plies > 0 || cfg->lead_belief_temp > 0.0);

        const bool do_lead_card_lik = (n_plies >= 1) && (nh >= 2) && (cfg->lead_carding_weight > 0.0) &&
                                      (g.contract().openingLeader() == partnerOf(seat));
        std::array<std::array<double, 3>, kCards> m_raw{};
        std::array<std::array<double, 3>, kCards> belief_probs{};
        bool has_belief = false;

        if (run_belief || (cfg->fourth_hand_logic && n_plies >= 4 && nh >= 2) || do_lead_card_lik) {
            m_raw = sampler.cardMarginals();
        }
        if (run_belief) {
            const double btemp = (n_plies == 0 && cfg->lead_belief_temp > 0.0)
                                     ? cfg->lead_belief_temp
                                     : ((strain == kNT) ? cfg->nt_belief_temp : cfg->suit_belief_temp);
            std::array<float, kCards * 3> marg_in{};
            for (int c = 0; c < kCards; ++c) {
                const int cc = canonCard(c, strain);
                for (int k = 0; k < 3; ++k) {
                    marg_in[std::size_t(cc * 3 + k)] = float(m_raw[std::size_t(c)][std::size_t(k)]);
                }
            }
            std::array<float, kBridgeV5GlobDim> gf_bel = gf;
            if (cfg->mask_bidinfo >= 1) {
                std::memset(gf_bel.data() + 50, 0, 15 * sizeof(float));
            }
            std::array<float, kCards * 3> probs_out{};
            b5->forwardProbsFromGame(g, seat, cf.data(), gf_bel.data(), marg_in.data(),
                                     probs_out.data(), float(std::max(btemp, 1e-4)));
            for (int c = 0; c < kCards; ++c) {
                const int cc = canonCard(c, strain);
                for (int k = 0; k < 3; ++k) {
                    belief_probs[std::size_t(c)][std::size_t(k)] = double(probs_out[std::size_t(cc * 3 + k)]);
                }
            }
            has_belief = true;
        }

        std::vector<FourthHandPenalty> fourth_pens;
        if (cfg->fourth_hand_logic && n_plies >= 4 && nh >= 2) {
            fourth_pens = computeFourthHandPenalties(g, hseats, nh, m_raw);
            if (!fourth_pens.empty()) {
                if (!has_belief) {
                    belief_probs = m_raw;
                    has_belief = true;
                }
                for (const auto& fp : fourth_pens) {
                    belief_probs[std::size_t(fp.card)][std::size_t(fp.slot)] *= fp.eps;
                    double row_sum = 0.0;
                    for (int k = 0; k < nh; ++k) row_sum += belief_probs[std::size_t(fp.card)][std::size_t(k)];
                    if (row_sum > 0.0) {
                        for (int k = 0; k < nh; ++k) belief_probs[std::size_t(fp.card)][std::size_t(k)] /= row_sum;
                    }
                }
            }
        }

        // Opening-lead carding marginal prior (partner only: Q denies K, J denies Q, T denies J)
        int lho_slot = -1;
        int lho_lead_card = kNoCard;
        int lead_margin_deny_card = kNoCard;
        double lead_margin_deny_pen = 0.0;
        if (do_lead_card_lik) {
            const auto& hist0 = g.history();
            const int lho_seat = g.contract().openingLeader();
            if (!hist0.empty() && int(hist0[0].seat) == lho_seat) {
                for (int k = 0; k < nh; ++k) {
                    if (hseats[std::size_t(k)] == lho_seat) {
                        lho_slot = k;
                        break;
                    }
                }
                if (lho_slot >= 0) {
                    lho_lead_card = int(hist0[0].card);
                    const int lr = rankOf(lho_lead_card);
                    if (lr == 10 || lr == 9 || lr == 8) {
                        const int hi_c = makeCard(suitOf(lho_lead_card), lr + 1);
                        int n_pos = 0;
                        for (int k = 0; k < nh; ++k) {
                            if (m_raw[std::size_t(hi_c)][std::size_t(k)] > 0.0) ++n_pos;
                        }
                        if (n_pos >= 2 && m_raw[std::size_t(hi_c)][std::size_t(lho_slot)] > 0.0) {
                            const double pen_deny = (lr == 8) ? 2.0 : 2.5;
                            const double eps = std::exp(-cfg->lead_carding_weight * pen_deny);
                            if (!has_belief) {
                                belief_probs = m_raw;
                                has_belief = true;
                            }
                            belief_probs[std::size_t(hi_c)][std::size_t(lho_slot)] *= eps;
                            double row_sum = 0.0;
                            for (int k = 0; k < nh; ++k) row_sum += belief_probs[std::size_t(hi_c)][std::size_t(k)];
                            if (row_sum > 0.0) {
                                for (int k = 0; k < nh; ++k) belief_probs[std::size_t(hi_c)][std::size_t(k)] /= row_sum;
                            }
                            lead_margin_deny_card = hi_c;
                            lead_margin_deny_pen = cfg->lead_carding_weight * pen_deny;
                        }
                    }
                }
            }
        }

        const int n_draw = std::min(int(cfg->n_draw), int(max_cands));
        const int eff_enum_cap = std::min(
            int(max_cands),
            (n_plies >= 16 && cfg->late_enum_cap > n_draw) ? int(cfg->late_enum_cap) : n_draw);

        std::mt19937_64 rng(cfg->seed);
        const double total_worlds = sampler.count();
        std::vector<std::array<Mask, 4>> raw_hands;
        bool enumerated = false;
        bool used_bdraw = false;

        if (total_worlds > 0.0 && total_worlds <= double(eff_enum_cap)) {
            raw_hands = sampler.enumerate(std::uint64_t(eff_enum_cap));
            enumerated = !raw_hands.empty();
        } else {
            if (has_belief) {
                raw_hands = sampler.sampleWeightedBatch(rng, belief_probs, n_draw);
                for (int i = int(raw_hands.size()); i < n_draw; ++i) {
                    if (auto h = sampler.sample(rng)) raw_hands.push_back(*h);
                }
            } else {
                raw_hands.reserve(std::size_t(n_draw));
                for (int i = 0; i < n_draw; ++i) {
                    if (auto h = sampler.sample(rng)) raw_hands.push_back(*h);
                }
            }
            used_bdraw = has_belief;
        }

        if (raw_hands.empty()) {
            out_meta->n_cands = 0;
            return 0;
        }

        // 3. Multiplicity-preserving deduplication for belief-weighted draws
        std::vector<std::array<Mask, 4>> cand_hands;
        std::vector<double> base_ll;
        if (used_bdraw && raw_hands.size() > 1) {
            std::vector<std::size_t> ord(raw_hands.size());
            for (std::size_t i = 0; i < ord.size(); ++i) ord[i] = i;
            std::sort(ord.begin(), ord.end(), [&](std::size_t a, std::size_t b) {
                return raw_hands[a] < raw_hands[b];
            });
            cand_hands.reserve(raw_hands.size());
            base_ll.reserve(raw_hands.size());
            for (std::size_t i = 0; i < ord.size();) {
                std::size_t j = i + 1;
                while (j < ord.size() && raw_hands[ord[j]] == raw_hands[ord[i]]) ++j;
                cand_hands.push_back(raw_hands[ord[i]]);
                base_ll.push_back(std::log(double(j - i)));
                i = j;
            }
        } else {
            cand_hands = std::move(raw_hands);
            base_ll.assign(cand_hands.size(), 0.0);
        }

        const std::size_t nc = cand_hands.size();

        // Exact-enumeration belief log-likelihood
        if (enumerated && has_belief && cfg->belief_weight > 0.0) {
            std::array<bool, kCards> uncertain{};
            std::array<std::array<double, 3>, kCards> logp{};
            for (int c = 0; c < kCards; ++c) {
                int npos = 0;
                for (int k = 0; k < nh; ++k) {
                    if (m_raw[std::size_t(c)][std::size_t(k)] > 0.0) ++npos;
                    logp[std::size_t(c)][std::size_t(k)] = std::log(std::max(belief_probs[std::size_t(c)][std::size_t(k)], 1e-4));
                }
                uncertain[std::size_t(c)] = (npos >= 2);
            }
            for (std::size_t i = 0; i < nc; ++i) {
                double acc = 0.0;
                for (int k = 0; k < nh; ++k) {
                    Mask hm = cand_hands[i][std::size_t(hseats[std::size_t(k)])];
                    for (; hm; hm &= hm - 1) {
                        const int c = lowestCard(hm);
                        if (uncertain[std::size_t(c)]) acc += logp[std::size_t(c)][std::size_t(k)];
                    }
                }
                base_ll[i] += cfg->belief_weight * acc;
            }
        }

        // Extra 4th-hand penalty log-likelihood (exact match to search.cpp, zero double-count)
        if (!fourth_pens.empty() && !used_bdraw) {
            const double extra_w = enumerated ? std::max(0.0, 1.0 - (has_belief ? cfg->belief_weight : 0.0)) : 1.0;
            if (extra_w > 0.0) {
                for (std::size_t i = 0; i < nc; ++i) {
                    double acc = 0.0;
                    for (const auto& fp : fourth_pens) {
                        const int s4 = hseats[std::size_t(fp.slot)];
                        if ((cand_hands[i][std::size_t(s4)] >> fp.card) & Mask(1)) {
                            acc += extra_w * std::log(fp.eps);
                        }
                    }
                    base_ll[i] += acc;
                }
            }
        }

        // Opening-lead carding log-likelihood (partner only, zero double-count with marginal honor deny)
        if (do_lead_card_lik && lho_slot >= 0 && lho_lead_card != kNoCard) {
            const int lho_seat = hseats[std::size_t(lho_slot)];
            Mask lho_played = 0;
            for (const auto& rec : g.history()) {
                if (int(rec.seat) == lho_seat) lho_played |= (Mask(1) << int(rec.card));
            }
            const bool margin_applied = (lead_margin_deny_card != kNoCard);
            const double deny_extra_w =
                used_bdraw ? 0.0 : (enumerated ? std::max(0.0, 1.0 - (has_belief ? cfg->belief_weight : 0.0)) : 1.0);
            for (std::size_t i = 0; i < nc; ++i) {
                const Mask lho_init = cand_hands[i][std::size_t(lho_seat)] | lho_played;
                base_ll[i] += cfg->lead_carding_weight *
                              openingLeadCardingLogLik(lho_init, lho_lead_card, !margin_applied);
                if (margin_applied && deny_extra_w > 0.0 &&
                    ((cand_hands[i][std::size_t(lho_seat)] >> lead_margin_deny_card) & Mask(1))) {
                    base_ll[i] -= deny_extra_w * lead_margin_deny_pen;
                }
            }
        }

        const int32_t out_n = int32_t(std::min<std::size_t>(nc, std::size_t(max_cands)));
        for (int32_t i = 0; i < out_n; ++i) {
            for (int s = 0; s < 4; ++s) {
                out_cand_hands[std::size_t(i) * 4 + std::size_t(s)] = cand_hands[std::size_t(i)][std::size_t(s)];
            }
            out_base_ll[i] = base_ll[std::size_t(i)];
        }
        out_meta->enumerated = enumerated ? 1 : 0;
        out_meta->used_bdraw = used_bdraw ? 1 : 0;
        out_meta->n_cands = out_n;
        return 0;
    } catch (const std::exception&) {
        return -99;
    } catch (...) {
        return -100;
    }
}

CB_API int32_t cb_select_worlds(
    const CbEngine* eng,
    const CbPosition* pos,
    const CbSelectConfig* cfg,
    int32_t n_cands,
    const uint64_t* cand_hands,
    const double* ll_in,
    const float* hidden_bidinfo,
    int32_t hidden_bidinfo_mask,
    int32_t* out_n_selected,
    int32_t* out_selected_idx,
    double* out_weights,
    double* out_ess) {
    if (!eng || !pos || !cfg || !out_n_selected || !out_selected_idx || !out_weights) return -1;
    if (n_cands <= 0 || cfg->target_worlds <= 0) {
        *out_n_selected = 0;
        if (out_ess) *out_ess = 0.0;
        return 0;
    }
    if (!cand_hands || !ll_in) return -1;
    try {
        BridgeGame g;
        Observation obs;
        if (!buildGameAndObs(*pos, g, obs)) return -2;

        const int strain = pos->strain;
        const int n_plies = g.nPlies();
        const bool is_mp = (pos->matchpoint != 0);
        const auto* pi5 = pickQ(eng, strain);
        const BridgeSampler sampler(obs);
        const auto& hseats = sampler.hiddenSeats();
        const int nh = sampler.numHiddenSeats();

        const std::size_t nc = std::size_t(n_cands);
        const std::size_t w_cnt = std::size_t(cfg->target_worlds);
        const unsigned threads = unsigned(cfg->threads > 0 ? cfg->threads : eng->default_threads);
        std::mt19937_64 rng(cfg->seed);

        std::vector<double> ll_tot(ll_in, ll_in + nc);
        std::vector<std::size_t> active_idx(nc);
        for (std::size_t i = 0; i < nc; ++i) active_idx[i] = i;

        const bool do_play_lik = (n_plies >= 1) && (pi5 != nullptr) &&
                                 (cfg->play_lik_weight > 0.0 || cfg->lead_lik_weight > 0.0);
        const int pre_mult = std::max(1, int(cfg->play_lik_pre_mult));
        const double post_t = std::max(0.05, cfg->posterior_temp);

        // Stage 1 pre-trim before batched neural play_lik
        if (do_play_lik && nc > w_cnt * std::size_t(pre_mult)) {
            const std::size_t pre_k = w_cnt * std::size_t(pre_mult);
            if (cfg->stratified_resample) {
                std::vector<double> pre_wts;
                stratifiedResample(active_idx, ll_tot, pre_k, 1.0 / post_t, rng, pre_wts);
                for (std::size_t k = 0; k < active_idx.size(); ++k) {
                    ll_tot[active_idx[k]] = std::log(std::max(pre_wts[k], 1e-300)) * post_t;
                }
            } else {
                std::nth_element(active_idx.begin(), active_idx.begin() + std::ptrdiff_t(pre_k), active_idx.end(),
                                 [&](std::size_t a, std::size_t b) { return ll_tot[a] > ll_tot[b]; });
                active_idx.resize(pre_k);
            }
        }

        // Batched multi-threaded C++ DualQV5Seq past-play likelihood (world-invariant seq_h cached per ply)
        if (do_play_lik) {
            const auto& hist = g.history();
            const int lho_seat = g.contract().openingLeader();
            auto is_hidden = [&](int s) {
                for (int k = 0; k < nh; ++k)
                    if (hseats[std::size_t(k)] == s) return true;
                return false;
            };
            const bool score_lead = (cfg->lead_lik_weight > 0.0) && is_hidden(lho_seat) &&
                                    (int(hist[0].seat) == lho_seat);
            const bool score_play = (cfg->play_lik_weight > 0.0) && (n_plies >= 2);
            const double floor_p = std::max(cfg->play_lik_floor, 1e-6);
            const double pl_temp = std::max(0.05, cfg->play_lik_temp);
            const double lead_t = (cfg->lead_lik_temp > 0.0) ? cfg->lead_lik_temp : pl_temp;

            int n_hidden_play_plies = 0;
            if (score_play) {
                for (int p = 1; p < n_plies; ++p) {
                    if (is_hidden(int(hist[std::size_t(p)].seat))) ++n_hidden_play_plies;
                }
            }

            if (score_lead || (score_play && n_hidden_play_plies > 0)) {
                std::vector<float> seq_h_cache;
                const int sqh = (pi5->version() >= 3) ? pi5->seqHidden() : 0;
                if (sqh > 0) {
                    seq_h_cache.resize(std::size_t(n_plies) * std::size_t(sqh));
                    for (int p = 0; p < n_plies; ++p) {
                        const int ps = int(hist[std::size_t(p)].seat);
                        const bool want_this = (p == 0 && score_lead) ||
                                               (p >= 1 && score_play && is_hidden(ps));
                        if (want_this) {
                            pi5->computePublicSeqHFromHistory(g.contract(), hist.data(), p, ps,
                                                              seq_h_cache.data() + std::size_t(p) * std::size_t(sqh));
                        }
                        if (!score_play && p == 0) break;
                    }
                }

                const std::size_t na = active_idx.size();
                const unsigned nt = (na >= 16) ? threads : 1u;
                constexpr std::size_t kMaxPlayChunk = 32;
                const std::size_t raw_chunks = (na + kMaxPlayChunk - 1) / kMaxPlayChunk;
                const std::size_t n_chunks = std::min(
                    na, std::max<std::size_t>(nt, ((raw_chunks + nt - 1) / nt) * nt));
                const std::size_t chunk_sz = (na + n_chunks - 1) / n_chunks;

                cardbot::detail::globalSearchPool().parallelRange(0, n_chunks, nt, [&](std::size_t ci) {
                    const std::size_t p0 = ci * chunk_sz;
                    if (p0 >= na) return;
                    const int B = int(std::min(chunk_sz, na - p0));

                    std::vector<BridgeGame> sims;
                    sims.reserve(std::size_t(B));
                    for (int b = 0; b < B; ++b) {
                        const std::size_t wi = active_idx[p0 + std::size_t(b)];
                        std::array<Mask, 4> rem{};
                        for (int s = 0; s < 4; ++s) rem[std::size_t(s)] = cand_hands[wi * 4 + std::size_t(s)];
                        const BridgeGame wg = g.withRemainingHands(rem);
                        sims.emplace_back(wg.initialHands(), g.contract(), g.payoffMode());
                        if (hidden_bidinfo && hidden_bidinfo_mask != 0) {
                            BridgeGame& sim = sims.back();
                            for (int k = 0; k < nh; ++k) {
                                const int hs = hseats[std::size_t(k)];
                                if ((hidden_bidinfo_mask >> hs) & 1) {
                                    std::array<float, 15> bi{};
                                    const float* src = hidden_bidinfo + (wi * 4 + std::size_t(hs)) * 15;
                                    std::memcpy(bi.data(), src, 15 * sizeof(float));
                                    sim.setSeatBidInfo(hs, bi);
                                }
                            }
                        }
                    }

                    double lead_prob[kMaxPlayChunk];
                    double play_ll[kMaxPlayChunk];
                    bool any_play[kMaxPlayChunk];
                    for (int b = 0; b < B; ++b) {
                        lead_prob[b] = 1.0;
                        play_ll[b] = 0.0;
                        any_play[b] = false;
                    }

                    thread_local std::vector<float> cf_batch, gf_batch;
                    const std::size_t cf_stride = std::size_t(kCards * kBridgeV5CardDim);
                    const std::size_t gf_stride = std::size_t(kBridgeV5GlobDim);
                    if (cf_batch.size() < std::size_t(B) * cf_stride) cf_batch.resize(std::size_t(B) * cf_stride);
                    if (gf_batch.size() < std::size_t(B) * gf_stride) gf_batch.resize(std::size_t(B) * gf_stride);

                    int leg_cc_batch[kMaxPlayChunk * 13];
                    int eval_b[kMaxPlayChunk];
                    int eval_n_leg[kMaxPlayChunk];
                    int eval_played_k[kMaxPlayChunk];
                    double probs_played[kMaxPlayChunk];

                    for (int p = 0; p < n_plies; ++p) {
                        const int ps = int(hist[std::size_t(p)].seat);
                        const int played = int(hist[std::size_t(p)].card);
                        const bool want_this = (p == 0 && score_lead) || (p >= 1 && score_play && is_hidden(ps));
                        if (want_this) {
                            int n_eval = 0;
                            for (int b = 0; b < B; ++b) {
                                const auto leg_p = sims[std::size_t(b)].legalActions();
                                if (leg_p.size() <= 1) continue;
                                int* lcc = leg_cc_batch + n_eval * 13;
                                int played_k = -1;
                                for (std::size_t k = 0; k < leg_p.size(); ++k) {
                                    lcc[k] = canonCard(leg_p[k], strain);
                                    if (leg_p[k] == played) played_k = int(k);
                                }
                                if (played_k < 0) {
                                    const double prob_played = 1.0 / double(leg_p.size());
                                    if (p == 0) {
                                        lead_prob[b] = prob_played;
                                    } else {
                                        play_ll[b] += cfg->play_lik_weight * std::log(std::max(prob_played, floor_p));
                                        any_play[b] = true;
                                    }
                                    continue;
                                }
                                eval_b[n_eval] = b;
                                eval_n_leg[n_eval] = int(leg_p.size());
                                eval_played_k[n_eval] = played_k;
                                encodeBridgeV5(sims[std::size_t(b)], ps,
                                               cf_batch.data() + std::size_t(n_eval) * cf_stride,
                                               gf_batch.data() + std::size_t(n_eval) * gf_stride);
                                ++n_eval;
                            }
                            if (n_eval > 0) {
                                const float* sh_ptr = (sqh > 0) ? (seq_h_cache.data() + std::size_t(p) * std::size_t(sqh))
                                                                : nullptr;
                                const double eff_t = (p == 0) ? lead_t : pl_temp;
                                pi5->forwardProbsBatch(cf_batch.data(), gf_batch.data(), leg_cc_batch, 13,
                                                       eval_n_leg, n_eval, nullptr, eval_played_k, probs_played,
                                                       is_mp, sh_ptr, eff_t, 0.0);
                                for (int e = 0; e < n_eval; ++e) {
                                    const int b = eval_b[e];
                                    const double prob_played = probs_played[e];
                                    if (p == 0) {
                                        lead_prob[b] = prob_played;
                                    } else {
                                        play_ll[b] += cfg->play_lik_weight * std::log(std::max(prob_played, floor_p));
                                        any_play[b] = true;
                                    }
                                }
                            }
                        }
                        if (!score_play && p == 0) break;
                        for (int b = 0; b < B; ++b) sims[std::size_t(b)].apply(played);
                    }
                    for (int b = 0; b < B; ++b) {
                        const std::size_t wi = active_idx[p0 + std::size_t(b)];
                        if (score_lead) {
                            ll_tot[wi] += cfg->lead_lik_weight * std::log(std::max(lead_prob[b], floor_p));
                        }
                        if (score_play && any_play[b]) {
                            ll_tot[wi] += play_ll[b];
                        }
                    }
                });
            }
        }

        // Stage 2: Final world selection & posterior weights (:sir or top-W)
        std::vector<double> wts;
        if (cfg->stratified_resample) {
            stratifiedResample(active_idx, ll_tot, w_cnt, 1.0 / post_t, rng, wts);
        } else {
            if (active_idx.size() > w_cnt) {
                std::nth_element(active_idx.begin(), active_idx.begin() + std::ptrdiff_t(w_cnt), active_idx.end(),
                                 [&](std::size_t a, std::size_t b) { return ll_tot[a] > ll_tot[b]; });
                active_idx.resize(w_cnt);
            }
            std::sort(active_idx.begin(), active_idx.end(), [&](std::size_t a, std::size_t b) {
                if (ll_tot[a] != ll_tot[b]) return ll_tot[a] > ll_tot[b];
                return a < b;
            });
            const std::size_t nw = active_idx.size();
            wts.assign(nw, 0.0);
            const double mx_ll = ll_tot[active_idx[0]];
            double w_sum = 0.0;
            for (std::size_t w = 0; w < nw; ++w) {
                wts[w] = std::exp(std::max(-40.0, (ll_tot[active_idx[w]] - mx_ll) / post_t));
                w_sum += wts[w];
            }
            const double inv_wsum = 1.0 / std::max(w_sum, 1e-12);
            for (double& wt : wts) wt *= inv_wsum;
        }

        const std::size_t nw = active_idx.size();
        double w2_sum = 0.0;
        for (std::size_t w = 0; w < nw; ++w) {
            out_selected_idx[w] = int32_t(active_idx[w]);
            out_weights[w] = wts[w];
            w2_sum += wts[w] * wts[w];
        }
        *out_n_selected = int32_t(nw);
        if (out_ess) *out_ess = (w2_sum > 1e-15) ? (1.0 / w2_sum) : double(nw);
        return 0;
    } catch (const std::exception&) {
        return -99;
    } catch (...) {
        return -100;
    }
}

CB_API int32_t cb_score_moves(
    const CbEngine* eng,
    const CbPosition* pos,
    const CbScoreConfig* cfg,
    int32_t n_legal,
    const int32_t* legal_cb,
    const double* root_q,
    const double* fast_probs,
    int32_t nw_in,
    const uint64_t* sel_hands,
    const double* weights,
    const int32_t* dd_tricks,
    const float* dummy_bidinfo,
    double* out_move_scores,
    double* out_exp_tricks,
    double* out_p_make) {
    if (!eng || !pos || !cfg || !legal_cb || !root_q || !fast_probs ||
        !weights || !dd_tricks || !out_move_scores) {
        return -1;
    }
    if (n_legal <= 0 || n_legal > CB_MAX_LEGAL || nw_in <= 0) return -1;
    try {
        BridgeGame g;
        Observation obs;
        if (!buildGameAndObs(*pos, g, obs)) return -2;

        const int seat = pos->seat;
        const int strain = pos->strain;
        const int n_plies = g.nPlies();
        const bool is_mp = (pos->matchpoint != 0);
        const bool seat_is_decl = (g.team(seat) == g.contract().declarerTeam());
        const int decl_tr = g.declTricks();
        const int rem_total = g.tricksRemaining();
        const int decl_target = g.contract().target();
        const int nm = int(n_legal);
        const std::size_t nw = std::size_t(nw_in);

        // 1. Build signed duplicate score matrix & expected tricks / p_make
        std::vector<int> ds_mat(std::size_t(nm) * nw, 0);
        std::vector<double> exp_tr(std::size_t(nm), 0.0);
        std::vector<double> p_make(std::size_t(nm), 0.0);
        for (int i = 0; i < nm; ++i) {
            double et = 0.0;
            double pm = 0.0;
            for (std::size_t w = 0; w < nw; ++w) {
                const int rem_side = std::max(0, int(dd_tricks[std::size_t(i) * nw + w]));
                const int tot_decl = std::max(
                    0, std::min(13, seat_is_decl ? (decl_tr + rem_side) : (decl_tr + (rem_total - rem_side))));
                const int ds = contractScore(g.contract(), tot_decl);
                ds_mat[std::size_t(i) * nw + w] = seat_is_decl ? ds : -ds;
                const double wt = weights[w];
                et += wt * double(rem_side);
                const bool made = seat_is_decl ? (tot_decl >= decl_target) : (tot_decl < decl_target);
                if (made) pm += wt;
            }
            exp_tr[std::size_t(i)] = et;
            p_make[std::size_t(i)] = pm;
            if (out_exp_tricks) out_exp_tricks[i] = et;
            if (out_p_make) out_p_make[i] = pm;
        }

        // 2. Pairwise round-robin (weighted by fast_probs when cfg->weighted_rr != 0)
        std::vector<double> move_score(std::size_t(nm), 0.0);
        const double inv_nm1 = (nm > 1) ? (1.0 / double(nm - 1)) : 1.0;
        std::vector<double> cmp_w(std::size_t(nm), inv_nm1);
        if (cfg->weighted_rr) {
            for (int j = 0; j < nm; ++j) cmp_w[std::size_t(j)] = fast_probs[j];
        }

        if (is_mp) {
            std::vector<double> mat(std::size_t(nm) * std::size_t(nm), 0.0);
            for (int i = 0; i < nm; ++i) {
                for (int j = i + 1; j < nm; ++j) {
                    double e_sgn = 0.0;
                    for (std::size_t w = 0; w < nw; ++w) {
                        const int di = ds_mat[std::size_t(i) * nw + w];
                        const int dj = ds_mat[std::size_t(j) * nw + w];
                        if (di > dj) e_sgn += weights[w];
                        else if (di < dj) e_sgn -= weights[w];
                    }
                    mat[std::size_t(i) * std::size_t(nm) + std::size_t(j)] = e_sgn;
                    mat[std::size_t(j) * std::size_t(nm) + std::size_t(i)] = -e_sgn;
                }
            }
            for (int i = 0; i < nm; ++i) {
                double rr = 0.0;
                for (int j = 0; j < nm; ++j) {
                    if (j == i) continue;
                    rr += cmp_w[std::size_t(j)] * mat[std::size_t(i) * std::size_t(nm) + std::size_t(j)];
                }
                const double mp_pct = 50.0 + 50.0 * rr;
                move_score[std::size_t(i)] = mp_pct + 1e-3 * exp_tr[std::size_t(i)] +
                                             1e-4 * fast_probs[i] - 1e-6 * double(rankOf(legal_cb[i]));
            }
        } else {
            std::vector<double> mat(std::size_t(nm) * std::size_t(nm), 0.0);
            for (int i = 0; i < nm; ++i) {
                for (int j = i + 1; j < nm; ++j) {
                    double e_imp = 0.0;
                    for (std::size_t w = 0; w < nw; ++w) {
                        const int diff = ds_mat[std::size_t(i) * nw + w] - ds_mat[std::size_t(j) * nw + w];
                        if (diff != 0) e_imp += weights[w] * double(impFromDiff(diff));
                    }
                    mat[std::size_t(i) * std::size_t(nm) + std::size_t(j)] = e_imp;
                    mat[std::size_t(j) * std::size_t(nm) + std::size_t(i)] = -e_imp;
                }
            }
            for (int i = 0; i < nm; ++i) {
                double rr = 0.0;
                for (int j = 0; j < nm; ++j) {
                    if (j == i) continue;
                    rr += cmp_w[std::size_t(j)] * mat[std::size_t(i) * std::size_t(nm) + std::size_t(j)];
                }
                move_score[std::size_t(i)] = rr + 1e-3 * exp_tr[std::size_t(i)] +
                                             1e-4 * fast_probs[i] - 1e-6 * double(rankOf(legal_cb[i]));
            }
        }

        // 3. Tapered + capped single-dummy Q-value blend (exact match to search.cpp)
        double base_qb = (strain == kNT && cfg->nt_q_blend >= 0.0) ? cfg->nt_q_blend : cfg->q_blend;
        if (n_plies == 0 && cfg->lead_q_blend >= 0.0) {
            base_qb = cfg->lead_q_blend;
        } else if (n_plies >= 1 && !seat_is_decl) {
            if (strain == kNT && cfg->nt_def_q_blend >= 0.0) base_qb = cfg->nt_def_q_blend;
            else if (cfg->def_q_blend >= 0.0) base_qb = cfg->def_q_blend;
        }
        const int trick1 = n_plies / 4 + 1;
        double q_taper = 1.0;
        if (cfg->q_taper_trick > 1 && trick1 >= cfg->q_taper_trick) {
            q_taper = 0.0;
        } else if (cfg->q_taper_trick > 1) {
            q_taper = double(cfg->q_taper_trick - trick1) / double(cfg->q_taper_trick - 1);
        }
        const double eff_qb = std::max(0.0, base_qb) * q_taper;
        const double q_scale = is_mp ? 65.0 : 10.0;

        if (eff_qb > 0.0) {
            double max_q = root_q[0];
            for (int i = 1; i < nm; ++i) max_q = std::max(max_q, root_q[i]);
            for (int i = 0; i < nm; ++i) {
                double dq_val = eff_qb * q_scale * (root_q[i] - max_q);
                if (n_plies >= 1 && cfg->q_blend_cap > 0.0) {
                    const double cap = cfg->q_blend_cap * (is_mp ? 10.0 : 1.0);
                    if (dq_val < -cap) dq_val = -cap;
                }
                move_score[std::size_t(i)] += dq_val;
            }
        }

        // 4. Optional 1-ply imperfect-info opening-lead V_Q5 evaluation: E_w[-V_Q5(w + lead, dummy)]
        const auto* dq5 = pickQ(eng, strain);
        if (n_plies == 0 && cfg->lead_val_q_blend > 0.0 && dq5 != nullptr && sel_hands != nullptr && nw > 0) {
            const std::size_t lv_nw = std::min(nw, std::size_t(std::max(1, int(cfg->lead_val_worlds))));
            double lv_wsum = 0.0;
            for (std::size_t w = 0; w < lv_nw; ++w) lv_wsum += weights[w];
            const double inv_lv_wsum = (lv_wsum > 1e-15) ? (1.0 / lv_wsum) : (1.0 / double(lv_nw));
            const int dum = g.contract().dummy();

            std::vector<int> legal_vec(legal_cb, legal_cb + nm);
            const auto tgrp = touchingGroups(g, seat, legal_vec);
            std::vector<int> unique_reps;
            unique_reps.reserve(std::size_t(nm));
            for (int i = 0; i < nm; ++i) {
                if (tgrp[std::size_t(i)] == i) unique_reps.push_back(i);
            }
            const int n_reps = int(unique_reps.size());
            const int sqh = (dq5->version() >= 3) ? dq5->seqHidden() : 0;
            std::vector<float> rep_seq_h(std::size_t(n_reps) * std::size_t(sqh), 0.0f);
            if (sqh > 0) {
                for (int ri = 0; ri < n_reps; ++ri) {
                    const int c = legal_vec[std::size_t(unique_reps[std::size_t(ri)])];
                    PlayRecord pr{};
                    pr.seat = std::uint8_t(seat);
                    pr.card = std::uint8_t(c);
                    pr.pos = 0;
                    pr.led_suit = std::uint8_t(suitOf(c));
                    dq5->computePublicSeqHFromHistory(g.contract(), &pr, 1, dum,
                                                      rep_seq_h.data() + std::size_t(ri) * std::size_t(sqh));
                }
            }

            std::vector<BridgeGame> lv_worlds;
            lv_worlds.reserve(lv_nw);
            for (std::size_t w = 0; w < lv_nw; ++w) {
                std::array<Mask, 4> rem{};
                for (int s = 0; s < 4; ++s) rem[std::size_t(s)] = sel_hands[w * 4 + std::size_t(s)];
                BridgeGame wg = g.withRemainingHands(rem);
                if (dummy_bidinfo != nullptr) {
                    std::array<float, 15> bi{};
                    std::memcpy(bi.data(), dummy_bidinfo + w * 15, 15 * sizeof(float));
                    wg.setSeatBidInfo(dum, bi);
                }
                lv_worlds.push_back(std::move(wg));
            }

            std::vector<double> rep_ev(std::size_t(n_reps), 0.0);
            const unsigned threads = unsigned(cfg->threads > 0 ? cfg->threads : eng->default_threads);
            const unsigned nt_lv = (n_reps >= 2 && lv_nw >= 8) ? threads : 1u;

            cardbot::detail::globalSearchPool().parallelRange(0, std::size_t(n_reps), nt_lv, [&](std::size_t ri) {
                const int c = legal_vec[std::size_t(unique_reps[ri])];
                const float* sh_ptr = (sqh > 0) ? (rep_seq_h.data() + ri * std::size_t(sqh)) : nullptr;
                constexpr std::size_t kLvChunk = 32;
                const std::size_t cf_stride = std::size_t(kCards * kBridgeV5CardDim);
                const std::size_t gf_stride = std::size_t(kBridgeV5GlobDim);
                thread_local std::vector<float> cf_b, gf_b;
                if (cf_b.size() < kLvChunk * cf_stride) cf_b.resize(kLvChunk * cf_stride);
                if (gf_b.size() < kLvChunk * gf_stride) gf_b.resize(kLvChunk * gf_stride);
                double v_out[kLvChunk];
                double acc = 0.0;
                for (std::size_t w0 = 0; w0 < lv_nw; w0 += kLvChunk) {
                    const int B = int(std::min(kLvChunk, lv_nw - w0));
                    for (int b = 0; b < B; ++b) {
                        BridgeGame sim = lv_worlds[w0 + std::size_t(b)];
                        sim.apply(c);
                        encodeBridgeV5(sim, dum, cf_b.data() + std::size_t(b) * cf_stride,
                                       gf_b.data() + std::size_t(b) * gf_stride);
                    }
                    dq5->forwardValuesBatch(cf_b.data(), gf_b.data(), B, v_out, is_mp, sh_ptr);
                    for (int b = 0; b < B; ++b) {
                        acc -= weights[w0 + std::size_t(b)] * inv_lv_wsum * v_out[b];
                    }
                }
                rep_ev[ri] = acc;
            });

            std::vector<double> sd_lead_v(std::size_t(nm), 0.0);
            for (int ri = 0; ri < n_reps; ++ri) {
                sd_lead_v[std::size_t(unique_reps[std::size_t(ri)])] = rep_ev[std::size_t(ri)];
            }
            for (int i = 0; i < nm; ++i) {
                sd_lead_v[std::size_t(i)] = sd_lead_v[std::size_t(tgrp[std::size_t(i)])];
            }
            double max_lv = sd_lead_v[0];
            for (int i = 1; i < nm; ++i) max_lv = std::max(max_lv, sd_lead_v[std::size_t(i)]);
            for (int i = 0; i < nm; ++i) {
                move_score[std::size_t(i)] += cfg->lead_val_q_blend * q_scale * (sd_lead_v[std::size_t(i)] - max_lv);
            }
        }

        for (int i = 0; i < nm; ++i) out_move_scores[i] = move_score[std::size_t(i)];
        return 0;
    } catch (const std::exception&) {
        return -99;
    } catch (...) {
        return -100;
    }
}

}  // extern "C"
