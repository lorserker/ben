#pragma once
// Bridge card-play feature encoder implementing cardbot::Encoder (cardbot/env.h).
//
// All card and suit features use canonical suit numbering (canonSuit: trump -> 0,
// plain suits -> 1..3; NT -> 0..3), making the representation 100% equivariant under
// plain-suit permutations (3! = 6x for Suit, 4! = 24x for NT).

#include "bridge/card.h"
#include "bridge/deal.h"

#include <random>

namespace bridge {

inline constexpr int kBridgeStateDim = 570;
inline constexpr int kBridgeAucStateDim = 585;  // 570 + 15 canonical bidinfo floats (hcp[3] + shp[3*4])
inline constexpr int kBridgeRichStateDim = 629; // 585 + 44 canonical raw-auction summary floats
inline constexpr int kBridgeRichV2StateDim = 797; // 629 + 168 canonical full-auction matrix & metadata
inline constexpr int kBridgeV5CardDim = 28;       // per-card lossless play-history channels [4, 13, 28]
inline constexpr int kBridgeV5GlobDim = 288;      // 277 RichV2 global/auction features + 11 live continuity floats
inline constexpr int kBridgeV5StateDim = kCards * kBridgeV5CardDim + kBridgeV5GlobDim;  // 1744 (zero-GRU)
inline constexpr int kBridgePlyDim = 66;
inline constexpr int kBridgeRichPlyDim = 78;    // 66 play-ply dims + 12 auction-call token dims
inline constexpr int kBridgeMaxPlies = 52;
inline constexpr int kBridgeRichMaxAuc = 32;    // up to 32 auction calls prepended before play plies (v1)
inline constexpr int kBridgeRichV2MaxAuc = 64;  // full untruncated auction (kMaxAuctionCalls = 64)
inline constexpr int kBridgeRichMaxPlies = kBridgeRichMaxAuc + kBridgeMaxPlies;      // 84
inline constexpr int kBridgeRichV2MaxPlies = kBridgeRichV2MaxAuc + kBridgeMaxPlies;  // 116
inline constexpr int kBridgeActionDim = 76;
inline constexpr int kBridgeMaxLegal = 13;
inline constexpr int kBridgePolicyDim = 52;

/** Encodes observer's public+private state and play history; returns n_plies written. */
int encodeBridgeState(const BridgeGame& g, int seat, float* state, float* history);

/** Encodes 585-dim state = 570-dim base + 15 canonical-suit BEN bidinfo features; returns n_plies. */
int encodeBridgeAucState(const BridgeGame& g, int seat, float* state, float* history);

/**
 * Encodes 629-dim state (585 + 44 canonicalized raw-auction summary features) and, when
 * `history != nullptr`, writes a unified chronological 78-dim sequence of
 * [auction_calls (up to 32) ..., play_plies (0..52) ...]; returns total sequence length.
 */
int encodeBridgeRichState(const BridgeGame& g, int seat, float* state, float* history);

/**
 * Encodes 797-dim RichV2 state (629 + 168 canonicalized full-auction matrix & metadata) and,
 * when `history != nullptr`, writes a unified chronological 78-dim sequence of
 * [auction_calls (up to 64, untruncated) ..., play_plies (0..52) ...]; returns total length.
 */
int encodeBridgeRichV2State(const BridgeGame& g, int seat, float* state, float* history);

/**
 * Encodes lossless zero-GRU CardNetV5 play features:
 *   - card_feat[52 * 28]: per-card [4 canonical suits x 13 ranks x 28 channels]
 *   - glob_feat[288]:     277 RichV2 global/auction features + 11 live play-flow continuity scalars
 */
void encodeBridgeV5(const BridgeGame& g, int seat, float* card_feat, float* glob_feat);

/** Dispatches 570 / 585 / 629 / 797 state (and 66 / 78 history) encoding according to model dimensions. */
inline int encodeBridgeStateForDim(const BridgeGame& g, int seat, int state_dim, float* state, float* history) {
    if (state_dim == kBridgeRichV2StateDim) return encodeBridgeRichV2State(g, seat, state, history);
    if (state_dim == kBridgeRichStateDim) return encodeBridgeRichState(g, seat, state, history);
    if (state_dim == kBridgeAucStateDim) return encodeBridgeAucState(g, seat, state, history);
    return encodeBridgeState(g, seat, state, history);
}

/** Encodes one legal action `card` for `seat` at state `g`. */
void encodeBridgeAction(const BridgeGame& g, int seat, int card, float* out);

/**
 * Encodes BeliefNet targets [52] (hidden seat index 0..2, or -1 if visible/played) and
 * exact BridgeSampler marginals [52, 3], both indexed by canonCard(card, strain).
 */
void encodeBridgeBelief(const BridgeGame& g, int seat, std::int8_t* targets, float* marginals);

}  // namespace bridge
