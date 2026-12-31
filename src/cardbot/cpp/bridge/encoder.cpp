#include "bridge/encoder.h"
#include "bridge/sampler.h"

#include <algorithm>
#include <bit>
#include <cstring>

namespace bridge {

namespace {

bool isMasterRemaining(int card, Mask played_mask) {
    const int su = suitOf(card);
    const int unplayed = int(kSuitBits) & ~suitBits(played_mask, su);
    if (!unplayed) return false;
    const int top_r = 31 - std::countl_zero(static_cast<unsigned int>(unplayed));
    return rankOf(card) == top_r;
}

}  // namespace

int encodeBridgeState(const BridgeGame& g, int seat, float* state, float* history) {
    std::memset(state, 0, std::size_t(kBridgeStateDim) * sizeof(float));

    const Contract& c = g.contract();
    const int strain = c.strain;
    const int dummy = c.dummy();
    const int decl = c.declarer;
    const bool dummy_vis = g.dummyVisible();
    const int decider = (seat == dummy) ? decl : seat;
    const Mask own_hand = g.hand(seat);
    const Mask dummy_hand = (dummy_vis || seat == dummy) ? g.hand(dummy) : 0;
    const Mask decl_hand = (decider == decl) ? g.hand(decl) : 0;
    const int n_plies = g.nPlies();
    const auto& hist = g.history();

    // [0..52): observer's own hand
    for (Mask m = own_hand; m; m &= m - 1) {
        state[canonCard(lowestCard(m), strain)] = 1.0f;
    }

    // [52..104): known partner hand (dummy when decl at ply>=1; decl when dummy)
    // [104..156): known LHO hand (dummy when RHO at ply>=1)
    // [156..208): known RHO hand (dummy when LHO at ply>=1)
    auto writeKnown = [&](int other_seat, Mask hand) {
        if (!hand || other_seat == seat) return;
        const int r = relSeat(other_seat, seat);  // 1=LHO, 2=partner, 3=RHO
        int offset = 0;
        if (r == 2) offset = 52;
        else if (r == 1) offset = 104;
        else if (r == 3) offset = 156;
        if (offset > 0) {
            for (Mask m = hand; m; m &= m - 1) {
                state[offset + canonCard(lowestCard(m), strain)] = 1.0f;
            }
        }
    };
    if (dummy_vis || seat == dummy) writeKnown(dummy, dummy_hand);
    if (decider == decl) writeKnown(decl, decl_hand);

    // [208..416): played cards by relative seat (4 x 52)
    for (int i = 0; i < n_plies; ++i) {
        const PlayRecord& pr = hist[std::size_t(i)];
        const int r = relSeat(int(pr.seat), seat);
        state[208 + r * 52 + canonCard(int(pr.card), strain)] = 1.0f;
    }

    // [416..468): current trick cards
    const TrickState& tr = g.currentTrick();
    for (int i = 0; i < tr.n; ++i) {
        state[416 + canonCard(tr.cards[std::size_t(i)], strain)] = 1.0f;
    }

    // [468..520): current trick winning card
    // [532..536): leader rel-seat
    // [536..540): winner rel-seat
    // [540..544): cur_trick.n one-hot
    // [544..549): led canon suit one-hot (4 = leading)
    if (tr.n > 0) {
        const int wi = trickWinnerIndex(tr, strain);
        state[468 + canonCard(tr.cards[std::size_t(wi)], strain)] = 1.0f;
        state[532 + relSeat(tr.seats[0], seat)] = 1.0f;
        state[536 + relSeat(tr.seats[std::size_t(wi)], seat)] = 1.0f;
        state[544 + canonSuit(tr.ledSuit(), strain)] = 1.0f;
    } else {
        state[548] = 1.0f;
    }
    state[540 + std::min(tr.n, 3)] = 1.0f;

    // [520..532): void suits for relative seats 1, 2, 3 (3 x 4 canon suits)
    const auto& voids = g.allVoidSuits();
    for (int off = 1; off <= 3; ++off) {
        const int s = (seat + off) & 3;
        const std::uint8_t vs = voids[std::size_t(s)];
        for (int su = 0; su < 4; ++su) {
            if (vs & (1u << su)) {
                state[520 + (off - 1) * 4 + canonSuit(su, strain)] = 1.0f;
            }
        }
    }

    // [549..556): contract info
    state[549] = (strain == kNT) ? 1.0f : 0.0f;
    state[550] = dummy_vis ? 1.0f : 0.0f;
    state[551] = float(c.level - 1) / 6.0f;
    state[552] = (c.doubled == 0) ? 0.0f : (c.doubled == 1 ? 0.5f : 1.0f);
    state[553] = c.declarerVul() ? 1.0f : 0.0f;
    const bool we_decl = (teamOf(seat) == c.declarerTeam());
    state[554] = we_decl ? 1.0f : 0.0f;
    state[555] = (seat == dummy) ? 1.0f : 0.0f;

    // [556..560): role relative to declarer (0=decl, 1=LHO, 2=dummy, 3=RHO)
    state[556 + relSeat(seat, decl)] = 1.0f;

    // [560..566): trick progress & contract target
    const int my_team = teamOf(seat);
    const int our_tr = (my_team == 0) ? g.tricksNS() : g.tricksEW();
    const int opp_tr = (my_team == 0) ? g.tricksEW() : g.tricksNS();
    const int decl_tr = (c.declarerTeam() == 0) ? g.tricksNS() : g.tricksEW();
    const int def_tr = (c.declarerTeam() == 0) ? g.tricksEW() : g.tricksNS();
    const int rem_tr = 13 - (n_plies / 4);
    const int decl_need = std::max(0, c.target() - decl_tr);
    const int def_need = std::max(0, (14 - c.target()) - def_tr);

    state[560] = float(our_tr) / 13.0f;
    state[561] = float(opp_tr) / 13.0f;
    state[562] = float(rem_tr) / 13.0f;
    state[563] = float(decl_need) / 13.0f;
    state[564] = float(def_need) / 13.0f;
    state[565] = (decl_tr >= c.target()) ? 1.0f : 0.0f;

    // [566..570): unseen cards remaining per canonical suit / 13.0
    const Mask known = g.playedMask() | own_hand | dummy_hand | decl_hand;
    const Mask unseen = kAllCards & ~known;
    for (int su = 0; su < 4; ++su) {
        state[566 + canonSuit(su, strain)] = float(popcount(unseen & suitMask(su))) / 13.0f;
    }

    // Play history [n_plies, kBridgePlyDim]
    if (history && n_plies > 0) {
        std::memset(history, 0, std::size_t(n_plies) * kBridgePlyDim * sizeof(float));
        for (int i = 0; i < n_plies; ++i) {
            const PlayRecord& pr = hist[std::size_t(i)];
            float* row = history + std::size_t(i) * kBridgePlyDim;
            row[canonCard(int(pr.card), strain)] = 1.0f;
            row[52 + relSeat(int(pr.seat), seat)] = 1.0f;
            row[56 + int(pr.pos)] = 1.0f;
            row[60 + canonSuit(int(pr.led_suit), strain)] = 1.0f;
            row[64] = float(i / 4) / 12.0f;
            row[65] = (strain != kNT && suitOf(int(pr.card)) == strain) ? 1.0f : 0.0f;
        }
    }
    return n_plies;
}

int encodeBridgeAucState(const BridgeGame& g, int seat, float* state, float* history) {
    const int n_plies = encodeBridgeState(g, seat, state, history);
    std::memset(state + kBridgeStateDim, 0, 15 * sizeof(float));
    const Contract& c = g.contract();
    if (c.has_bidinfo) {
        const auto& bi = c.seat_bidinfo[std::size_t(seat & 3)];
        const int strain = c.strain;
        for (int rel = 0; rel < 3; ++rel) state[570 + rel] = bi[std::size_t(rel)];
        // BEN bidinfo suit order is [0=S, 1=H, 2=D, 3=C] -> our_suit = 3 - bs
        for (int rel = 0; rel < 3; ++rel) {
            for (int bs = 0; bs < 4; ++bs) {
                const int our_s = 3 - bs;
                const int cs = canonSuit(our_s, strain);
                state[573 + rel * 4 + cs] = bi[std::size_t(3 + rel * 4 + bs)];
            }
        }
    }
    return n_plies;
}

int encodeBridgeRichHistory(const BridgeGame& g, int seat, int max_auc, float* history) {
    const Contract& c = g.contract();
    const int strain = c.strain;
    const int n_calls = c.hasAuction() ? int(c.auction.n_calls) : 0;
    const int n_play = g.nPlies();
    const int auc_start = std::max(0, n_calls - max_auc);
    const int n_auc = n_calls - auc_start;
    const int total_len = n_auc + n_play;
    if (history && total_len > 0) {
        std::memset(history, 0, std::size_t(total_len) * kBridgeRichPlyDim * sizeof(float));
        // Auction prefix tokens
        for (int i = 0; i < n_auc; ++i) {
            const int ci = auc_start + i;
            const int call = int(c.auction.calls[std::size_t(ci)]);
            const int caller = c.auction.seatOf(ci);
            float* row = history + std::size_t(i) * kBridgeRichPlyDim;
            row[52 + relSeat(caller, seat)] = 1.0f;
            row[66] = 1.0f;  // is_bid token
            if (call == kCallPass) {
                row[75] = 1.0f;
            } else if (call == kCallDouble) {
                row[76] = 1.0f;
            } else if (call == kCallRedouble) {
                row[77] = 1.0f;
            } else if (isBidCall(call)) {
                const int lvl = bidLevel(call);
                const int bs = bidStrain(call);
                row[67 + (lvl - 1)] = 1.0f;
                if (bs == kNT) {
                    row[74] = 1.0f;
                } else {
                    row[60 + canonSuit(bs, strain)] = 1.0f;
                    row[65] = (strain != kNT && bs == strain) ? 1.0f : 0.0f;
                }
            }
        }
        // Play ply tokens (identical [0..66) layout to encodeBridgeState)
        const auto& hist = g.history();
        for (int i = 0; i < n_play; ++i) {
            const PlayRecord& pr = hist[std::size_t(i)];
            float* row = history + std::size_t(n_auc + i) * kBridgeRichPlyDim;
            row[canonCard(int(pr.card), strain)] = 1.0f;
            row[52 + relSeat(int(pr.seat), seat)] = 1.0f;
            row[56 + int(pr.pos)] = 1.0f;
            row[60 + canonSuit(int(pr.led_suit), strain)] = 1.0f;
            row[64] = float(i / 4) / 12.0f;
            row[65] = (strain != kNT && suitOf(int(pr.card)) == strain) ? 1.0f : 0.0f;
        }
    }
    return total_len;
}

int encodeBridgeRichState(const BridgeGame& g, int seat, float* state, float* history) {
    // 1. Base 585-dim state (570 base + 15 canonical bidinfo)
    encodeBridgeAucState(g, seat, state, nullptr);
    std::memset(state + kBridgeAucStateDim, 0,
                std::size_t(kBridgeRichStateDim - kBridgeAucStateDim) * sizeof(float));

    const Contract& c = g.contract();
    const int strain = c.strain;
    const int n_calls = c.hasAuction() ? int(c.auction.n_calls) : 0;

    // 2. Append 44 canonical raw-auction summary features at [585..629):
    //    [585..605): 4 rel-seats x 5 strains (canon_suit 0..3, 4=NT) bid indicator
    //    [605..621): 4 rel-seats x 4 (opened, max_level/7, doubled, redoubled)
    //    [621..625): 4 global flags (nonpass_cnt/16, competitive, preempt, slam_try)
    //    [625..629): 4 rel-seats x 1 (first_bid_level/7)
    if (n_calls > 0) {
        int opener_rel = -1;
        int n_nonpass = 0;
        int team_bid_mask = 0;
        bool has_preempt = false;
        bool has_slam_try = false;
        std::array<int, 4> max_lvl{};
        std::array<int, 4> first_lvl{};
        std::array<bool, 4> has_x{};
        std::array<bool, 4> has_xx{};
        int prev_lvl = 0;

        for (int ci = 0; ci < n_calls; ++ci) {
            const int call = int(c.auction.calls[std::size_t(ci)]);
            if (call == kCallPass) continue;
            const int caller = c.auction.seatOf(ci);
            const int r = relSeat(caller, seat);
            ++n_nonpass;
            team_bid_mask |= (1 << teamOf(caller));
            if (call == kCallDouble) {
                has_x[std::size_t(r)] = true;
            } else if (call == kCallRedouble) {
                has_xx[std::size_t(r)] = true;
            } else if (isBidCall(call)) {
                const int lvl = bidLevel(call);
                const int bs = bidStrain(call);
                const int cbs = (bs == kNT) ? 4 : canonSuit(bs, strain);
                state[585 + r * 5 + cbs] = 1.0f;
                if (opener_rel < 0) opener_rel = r;
                if (first_lvl[std::size_t(r)] == 0) first_lvl[std::size_t(r)] = lvl;
                if (lvl > max_lvl[std::size_t(r)]) max_lvl[std::size_t(r)] = lvl;
                if ((prev_lvl == 0 && lvl >= 3) || (prev_lvl > 0 && lvl - prev_lvl >= 2 && lvl >= 3)) {
                    has_preempt = true;
                }
                if ((lvl == 4 && bs == kNT) || lvl >= 5) {
                    has_slam_try = true;
                }
                prev_lvl = lvl;
            }
        }
        for (int r = 0; r < 4; ++r) {
            state[605 + r * 4 + 0] = (r == opener_rel) ? 1.0f : 0.0f;
            state[605 + r * 4 + 1] = float(max_lvl[std::size_t(r)]) / 7.0f;
            state[605 + r * 4 + 2] = has_x[std::size_t(r)] ? 1.0f : 0.0f;
            state[605 + r * 4 + 3] = has_xx[std::size_t(r)] ? 1.0f : 0.0f;
            state[625 + r] = float(first_lvl[std::size_t(r)]) / 7.0f;
        }
        state[621] = float(std::min(n_nonpass, 16)) / 16.0f;
        state[622] = (team_bid_mask == 3) ? 1.0f : 0.0f;
        state[623] = has_preempt ? 1.0f : 0.0f;
        state[624] = has_slam_try ? 1.0f : 0.0f;
    }

    // 3. Unified chronological 78-dim GRU sequence: [auction calls (up to 32)..., play plies...]
    return encodeBridgeRichHistory(g, seat, kBridgeRichMaxAuc, history);
}

int encodeBridgeRichV2State(const BridgeGame& g, int seat, float* state, float* history) {
    // 1. Base 629-dim Rich state
    encodeBridgeRichState(g, seat, state, nullptr);
    std::memset(state + kBridgeRichStateDim, 0,
                std::size_t(kBridgeRichV2StateDim - kBridgeRichStateDim) * sizeof(float));

    const Contract& c = g.contract();
    const int strain = c.strain;
    const int n_calls = c.hasAuction() ? int(c.auction.n_calls) : 0;

    // 2. Append 168 canonical full-auction features at [629..797):
    //    [629..769): 4 rel-seats x 35 bids (7 levels x {canon_suit 0..3, 4=NT})
    //    [769..773): 4 rel-seats early_pass (passed before own team's first bid)
    //    [773..777): 4-hot dealer rel-seat
    //    [777..797): 4 rel-seats x 5 doubled_strain (doubled a contract in canon_strain cbs)
    if (n_calls > 0) {
        std::array<bool, 2> team_has_bid{};
        int last_bid_strain = -1;
        for (int ci = 0; ci < n_calls; ++ci) {
            const int call = int(c.auction.calls[std::size_t(ci)]);
            const int caller = c.auction.seatOf(ci);
            const int r = relSeat(caller, seat);
            if (call == kCallPass) {
                if (!team_has_bid[std::size_t(teamOf(caller))]) {
                    state[769 + r] = 1.0f;
                }
            } else if (call == kCallDouble) {
                if (last_bid_strain >= 0) {
                    state[777 + r * 5 + last_bid_strain] = 1.0f;
                }
            } else if (isBidCall(call)) {
                const int lvl = bidLevel(call) - 1;
                const int bs = bidStrain(call);
                const int cbs = (bs == kNT) ? 4 : canonSuit(bs, strain);
                state[629 + r * 35 + lvl * 5 + cbs] = 1.0f;
                team_has_bid[std::size_t(teamOf(caller))] = true;
                last_bid_strain = cbs;
            }
        }
        state[773 + relSeat(int(c.auction.dealer), seat)] = 1.0f;
    }

    // 3. Unified chronological 78-dim GRU sequence: [all auction calls (up to 64)..., play plies...]
    return encodeBridgeRichHistory(g, seat, kBridgeRichV2MaxAuc, history);
}

void encodeBridgeV5(const BridgeGame& g, int seat, float* card_feat, float* glob_feat) {
    std::memset(card_feat, 0, std::size_t(kCards * kBridgeV5CardDim) * sizeof(float));
    std::memset(glob_feat, 0, std::size_t(kBridgeV5GlobDim) * sizeof(float));

    // Reuse exact RichV2 state [0..797): [0..520) card visibility/played/cur-trick, [520..797) global+auction
    float rich[kBridgeRichV2StateDim];
    encodeBridgeRichV2State(g, seat, rich, nullptr);

    // 1. Copy per-card visibility, played-by-seat, and current trick bits from rich[0..520)
    for (int cc = 0; cc < kCards; ++cc) {
        float* row = card_feat + std::size_t(cc) * std::size_t(kBridgeV5CardDim);
        row[0] = rich[0 + cc];    // own hand
        row[1] = rich[52 + cc];   // partner hand
        row[2] = rich[104 + cc];  // LHO hand
        row[3] = rich[156 + cc];  // RHO hand
        row[4] = rich[208 + cc];  // played by self (rel 0)
        row[5] = rich[260 + cc];  // played by LHO  (rel 1)
        row[6] = rich[312 + cc];  // played by par  (rel 2)
        row[7] = rich[364 + cc];  // played by RHO  (rel 3)
        row[8] = rich[416 + cc];  // in current trick
        row[9] = rich[468 + cc];  // is current trick winner
    }

    // 2. Chronological play-history metadata per played card [10..23] + previous completed trick continuity
    const Contract& c = g.contract();
    const int strain = c.strain;
    const int n_plies = g.nPlies();
    const int n_full_tricks = n_plies / 4;
    const auto& hist = g.history();
    std::array<bool, 4> seen_first_disc{};

    int prev_winner_rel = -1;
    int prev_led_cs = -1;
    for (int t = 0; t < n_full_tricks; ++t) {
        const int base = t * 4;
        const int led_s = int(hist[std::size_t(base)].led_suit);
        int best_k = 0;
        int best_pwr = -1;
        for (int k = 0; k < 4; ++k) {
            const int card = int(hist[std::size_t(base + k)].card);
            const int su = suitOf(card);
            const int rk = rankOf(card);
            const int pwr = ((strain != kNT && su == strain) ? 100 : ((su == led_s) ? 20 : 0)) + rk;
            if (pwr > best_pwr) {
                best_pwr = pwr;
                best_k = k;
            }
        }
        const int win_card = int(hist[std::size_t(base + best_k)].card);
        const int win_cc = canonCard(win_card, strain);
        card_feat[std::size_t(win_cc) * std::size_t(kBridgeV5CardDim) + 21] = 1.0f;  // won_trick
        if (t == n_full_tricks - 1) {
            prev_winner_rel = relSeat(int(hist[std::size_t(base + best_k)].seat), seat);
            prev_led_cs = canonSuit(led_s, strain);
        }
    }

    for (int i = 0; i < n_plies; ++i) {
        const PlayRecord& pr = hist[std::size_t(i)];
        const int card = int(pr.card);
        const int cc = canonCard(card, strain);
        const int su = suitOf(card);
        const int led_s = int(pr.led_suit);
        const int led_cs = canonSuit(led_s, strain);
        const int r = relSeat(int(pr.seat), seat);
        const int tr_num = i / 4;
        const bool off_suit = (su != led_s);
        const bool is_ruff = off_suit && (strain != kNT && su == strain);
        const bool is_disc = off_suit && !is_ruff;

        float* row = card_feat + std::size_t(cc) * std::size_t(kBridgeV5CardDim);
        row[10] = float(tr_num + 1) / 13.0f;            // trick_idx in (0, 1]
        row[11 + int(pr.pos)] = 1.0f;                   // pos_in_trick 4-hot
        row[15 + led_cs] = 1.0f;                        // led_suit_when_played 4-hot
        row[19] = is_disc ? 1.0f : 0.0f;                // was_discard
        row[20] = is_ruff ? 1.0f : 0.0f;                // was_ruff
        if (i == 0) row[22] = 1.0f;                     // is_opening_lead
        if (is_disc && !seen_first_disc[std::size_t(r)]) {
            seen_first_disc[std::size_t(r)] = true;
            row[23] = 1.0f;                             // is_first_discard_of_seat
        }
    }

    // 3. Live tactical flags [24..27]: is_trump_suit, is_master_remaining, is_legal, beats_cur_winner
    const Mask played_mask = g.playedMask();
    const Mask legal_mask = (!g.finished() && seat == g.toMove()) ? g.legalMask() : 0;
    const TrickState& tr = g.currentTrick();
    int cur_wc = kNoCard;
    bool par_winning = false;
    if (tr.n > 0) {
        const int wi = trickWinnerIndex(tr, strain);
        cur_wc = tr.cards[std::size_t(wi)];
        const int wseat = tr.seats[std::size_t(wi)];
        par_winning = (teamOf(wseat) == teamOf(seat) && wseat != seat);
    }

    for (int su = 0; su < 4; ++su) {
        const int cs = canonSuit(su, strain);
        const bool is_tr_suit = (strain != kNT && su == strain);
        const int unplayed_bits = int(kSuitBits) & ~suitBits(played_mask, su);
        const int top_r = unplayed_bits ? (31 - std::countl_zero(static_cast<unsigned int>(unplayed_bits))) : -1;
        for (int rk = 0; rk < 13; ++rk) {
            const int card = makeCard(su, rk);
            const int cc = cs * 13 + rk;
            float* row = card_feat + std::size_t(cc) * std::size_t(kBridgeV5CardDim);
            if (is_tr_suit) row[24] = 1.0f;
            if (rk == top_r) row[25] = 1.0f;
            if ((legal_mask >> card) & 1ull) {
                row[26] = 1.0f;
                if (tr.n > 0 && cur_wc != kNoCard) {
                    const int wsu = suitOf(cur_wc);
                    const bool beats = (su == wsu && rk > rankOf(cur_wc)) ||
                                       (strain != kNT && su == strain && wsu != strain);
                    if (beats) row[27] = 1.0f;
                }
            }
        }
    }

    // 4. Global + auction context [0..288): exact rich2[520..797) (277 floats) + 11 continuity scalars
    std::memcpy(glob_feat, rich + 520, 277 * sizeof(float));
    glob_feat[277] = float(n_plies) / 52.0f;
    if (prev_winner_rel >= 0) glob_feat[278 + prev_winner_rel] = 1.0f;
    if (prev_led_cs >= 0) glob_feat[282 + prev_led_cs] = 1.0f;
    glob_feat[286] = par_winning ? 1.0f : 0.0f;
    glob_feat[287] = float(std::min(n_full_tricks, 12)) / 12.0f;
}

void encodeBridgeAction(const BridgeGame& g, int seat, int card, float* out) {
    std::memset(out, 0, std::size_t(kBridgeActionDim) * sizeof(float));
    const int strain = g.contract().strain;
    const int su = suitOf(card);
    const int rk = rankOf(card);
    const int cs = canonSuit(su, strain);
    const int cc = makeCard(cs, rk);

    out[cc] = 1.0f;
    out[52 + cs] = 1.0f;
    out[56 + rk] = 1.0f;
    out[69] = (strain != kNT && su == strain) ? 1.0f : 0.0f;

    const TrickState& tr = g.currentTrick();
    bool beats = false;
    bool follows = true;
    bool is_ruff = false;
    bool partner_win = false;
    if (tr.n > 0) {
        const int led = tr.ledSuit();
        follows = (su == led);
        is_ruff = (!follows && strain != kNT && su == strain);
        const int wi = trickWinnerIndex(tr, strain);
        const int wc = tr.cards[std::size_t(wi)];
        partner_win = (teamOf(tr.seats[std::size_t(wi)]) == teamOf(seat));
        beats = (su == suitOf(wc) && rk > rankOf(wc)) ||
                (strain != kNT && su == strain && suitOf(wc) != strain);
    }
    out[70] = beats ? 1.0f : 0.0f;
    out[71] = isMasterRemaining(card, g.playedMask()) ? 1.0f : 0.0f;
    out[72] = follows ? 1.0f : 0.0f;
    out[73] = is_ruff ? 1.0f : 0.0f;
    out[74] = partner_win ? 1.0f : 0.0f;
    out[75] = float(popcount(g.hand(seat) & suitMask(su))) / 13.0f;
}

void encodeBridgeBelief(const BridgeGame& g, int seat, std::int8_t* targets, float* marginals) {
    std::fill(targets, targets + kCards, std::int8_t(-1));
    std::memset(marginals, 0, std::size_t(kCards * 3) * sizeof(float));
    if (g.finished()) return;
    const Observation obs = g.observe(seat);
    const BridgeSampler sampler(obs);
    const auto m = sampler.cardMarginals();
    const auto& hseats = sampler.hiddenSeats();
    const int nh = sampler.numHiddenSeats();
    const int strain = g.contract().strain;

    for (int k = 0; k < nh; ++k) {
        const int hs = hseats[std::size_t(k)];
        for (Mask h = g.hand(hs); h; h &= h - 1) {
            const int c = lowestCard(h);
            targets[canonCard(c, strain)] = std::int8_t(k);
        }
    }
    for (int c = 0; c < kCards; ++c) {
        const int cc = canonCard(c, strain);
        for (int k = 0; k < 3; ++k) {
            marginals[cc * 3 + k] = float(m[std::size_t(c)][std::size_t(k)]);
        }
    }
}

}  // namespace bridge
