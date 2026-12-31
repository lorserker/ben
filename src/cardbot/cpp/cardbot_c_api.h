#pragma once
// Flat C ABI for the CardBot v4/v5 native C++ card-play engine (DualQV5Seq + BV5B v2).
//
// Designed for zero-dependency ctypes loading (Python-version independent, matching BEN's
// bsolver pattern): BEN runs its own bidder (TF2 or ONNX) and its own DDSolver, while this
// library accelerates the V5 neural models, exact DP sampler, Fearnhead-Clifford stratified
// resampling (:sir), batched multi-threaded past-play likelihood (play_lik), 1-ply opening-lead
// single-dummy value evaluation (lvqb), and WRR + capped Q-blend move scoring.

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32)
  #if defined(CARDBOT_C_BUILD)
    #define CB_API __declspec(dllexport)
  #else
    #define CB_API __declspec(dllimport)
  #endif
#elif defined(__GNUC__) || defined(__clang__)
  #define CB_API __attribute__((visibility("default")))
#else
  #define CB_API
#endif

#define CB_ABI_VERSION 1
#define CB_MAX_AUCTION_CALLS 64
#define CB_MAX_PLIES 52
#define CB_MAX_LEGAL 13

typedef struct CbEngine CbEngine;

/** Imperfect-information Bridge card-play position (all card codes: 0=2C..51=AS, NESW=0..3). */
typedef struct CbPosition {
    int32_t seat;             // seat to play (NESW: 0=N, 1=E, 2=S, 3=W)
    int32_t declarer;         // declarer seat (NESW: 0..3)
    int32_t strain;           // 0=C, 1=D, 2=H, 3=S, 4=NT
    int32_t level;            // 1..7
    int32_t doubled;          // 0=none, 1=X, 2=XX
    int32_t vul_ns;           // 0 or 1
    int32_t vul_ew;           // 0 or 1
    int32_t dealer;           // NESW: 0..3
    int32_t n_calls;          // 0..64
    uint8_t calls[CB_MAX_AUCTION_CALLS];  // scoring.h codes: 0=Pass, 1=X, 2=XX, 3..37=(lvl-1)*5+strain+3
    int32_t ns_sys_id;        // optional partnership system ID 0..31 (0=unknown)
    int32_t ew_sys_id;        // optional partnership system ID 0..31 (0=unknown)
    int32_t n_plies;          // 0..51
    uint8_t play_cards[CB_MAX_PLIES];     // chronological played cards (0=2C..51=AS)
    uint64_t own_mask;        // remaining cards of `seat`
    uint64_t dummy_mask;      // remaining cards of dummy (0 if not visible and seat != dummy)
    uint64_t decl_mask;       // remaining cards of declarer (0 if seat is defender)
    int32_t dummy_visible;    // 0 at ply 0, 1 at ply >= 1
    int32_t has_bidinfo;      // 0 or 1
    float seat_bidinfo[15];   // BEN bidinfo for `seat`: [hcp(3), shp(3x4 in S,H,D,C order)]
    int32_t matchpoint;       // 0=IMP, 1=MP
} CbPosition;

typedef struct CbSampleConfig {
    int32_t n_draw;            // proposal pool size (e.g. worlds * eff_pool)
    int32_t late_enum_cap;     // optional larger enumeration cap at ply >= 16 (0 = use n_draw)
    int32_t mask_bidinfo;      // 0=off, 1=belief only, 2=all (belief + Q/policy)
    int32_t fourth_hand_logic; // 0 or 1
    double suit_belief_temp;   // e.g. 2.5
    double nt_belief_temp;     // e.g. 1.5
    double lead_belief_temp;   // e.g. 2.0 (<= 0 disables ply-0 BeliefNet bdraw)
    double belief_weight;      // e.g. 0.25 (applied when exact enumeration is used)
    double lead_carding_weight; // e.g. 1.0 (partner-only Bayesian opening-lead carding at ply >= 1; 0 disables)
    uint64_t seed;             // RNG seed
} CbSampleConfig;

typedef struct CbSampleOutput {
    int32_t n_legal;              // 1..13
    int32_t legal_cb[CB_MAX_LEGAL];
    double root_q[CB_MAX_LEGAL];
    double fast_probs[CB_MAX_LEGAL];
    int32_t prior_idx;
    int32_t n_hidden;             // 0..3
    int32_t hidden_seats[3];      // NESW seats of hidden hands
    int32_t enumerated;           // 1 if exact enumeration, 0 if sampled
    int32_t used_bdraw;           // 1 if BeliefNet-weighted sampling was used
    int32_t n_cands;              // number of unique candidate worlds written to output buffers
} CbSampleOutput;

typedef struct CbSelectConfig {
    int32_t target_worlds;        // W (e.g. 300)
    int32_t stratified_resample;  // 1 = Fearnhead-Clifford unbiased (:sir), 0 = legacy top-W
    int32_t play_lik_pre_mult;    // Stage-1 pre-trim multiplier (default 2 -> 2*W before play_lik)
    double play_lik_weight;       // e.g. 1.0 (0 disables C++ DualQV5Seq play_lik)
    double play_lik_temp;         // e.g. 0.55
    double play_lik_floor;        // e.g. 1e-3
    double lead_lik_weight;       // optional DualQV5Seq ply-0 lead lik (0 = disabled / let BEN lead_weight handle)
    double lead_lik_temp;         // <= 0 reuses play_lik_temp
    double posterior_temp;        // e.g. 1.0
    int32_t threads;              // <= 0 uses engine default
    uint64_t seed;                // RNG seed for :sir
} CbSelectConfig;

typedef struct CbScoreConfig {
    int32_t weighted_rr;          // 1 = root-policy-weighted round-robin (WRR), 0 = unweighted RR
    double q_blend;               // Suit declarer Q-blend (e.g. 0.35)
    double def_q_blend;           // Suit defense Q-blend (e.g. 0.0; < 0 reuses q_blend)
    double nt_q_blend;            // NT declarer Q-blend (e.g. 0.35; < 0 reuses q_blend)
    double nt_def_q_blend;        // NT defense Q-blend (e.g. 0.0; < 0 reuses nt_q_blend)
    double lead_q_blend;          // Opening-lead Q-blend (e.g. 0.50; < 0 reuses base_qb)
    double q_blend_cap;           // Max single-dummy penalty in IMPs (x10 for MP; 0 = uncapped), e.g. 0.40
    int32_t q_taper_trick;        // Linearly taper Q-blend to 0 by this 1-based trick (e.g. 9)
    double lead_val_q_blend;      // Ply-0 1-ply V_Q5 lead blend (e.g. 0.50; 0 disables)
    int32_t lead_val_worlds;      // Top-posterior worlds evaluated by lvqb (e.g. 64)
    int32_t threads;              // <= 0 uses engine default
} CbScoreConfig;

/** Returns CB_ABI_VERSION (1). */
CB_API int32_t cb_abi_version(void);

/** Load DualQV5Seq (.bin BRQ3) + BeliefModelV5 (.bin BV5B) models for Suit & NT. Returns NULL on error. */
CB_API CbEngine* cb_engine_create(
    const char* suit_q_path,
    const char* nt_q_path,
    const char* suit_belief_path,
    const char* nt_belief_path,
    int32_t default_threads,
    char* err_buf,
    int32_t err_cap);

/** Free an engine created by cb_engine_create. Safe to call with NULL. */
CB_API void cb_engine_destroy(CbEngine* eng);

/** Query loaded model versions (0 if not loaded). Any output pointer may be NULL. */
CB_API void cb_engine_info(
    const CbEngine* eng,
    int32_t* suit_q_ver,
    int32_t* nt_q_ver,
    int32_t* suit_belief_ver,
    int32_t* nt_belief_ver);

/**
 * Stage 1: Compute root Q/policy probs, run BV5B BeliefNet (+ optional 4th-hand logic),
 * and sample/enumerate candidate worlds with multiplicity-preserving dedup.
 *
 * Returns 0 on success, negative error code on failure.
 */
CB_API int32_t cb_sample_candidates(
    const CbEngine* eng,
    const CbPosition* pos,
    const CbSampleConfig* cfg,
    int32_t max_cands,
    uint64_t* out_cand_hands,  // [max_cands * 4] remaining card masks (N, E, S, W)
    double* out_base_ll,       // [max_cands] log(mult)/bel_ll + 4th-hand penalty log-lik
    CbSampleOutput* out_meta);

/**
 * Stage 2: Given candidate hands + combined log-weights (base_ll + auction_ll + optional lead_ll),
 * run Stage-1 pre-trim (:sir or top-K), batched multi-threaded C++ DualQV5Seq play_lik, and
 * Stage-2 selection (:sir or top-W) to produce final W worlds and normalized posterior weights.
 *
 * Returns 0 on success, negative error code on failure.
 */
CB_API int32_t cb_select_worlds(
    const CbEngine* eng,
    const CbPosition* pos,
    const CbSelectConfig* cfg,
    int32_t n_cands,
    const uint64_t* cand_hands,   // [n_cands * 4]
    const double* ll_in,          // [n_cands]
    const float* hidden_bidinfo,  // optional [n_cands * 4 * 15] or NULL
    int32_t hidden_bidinfo_mask,  // bitmask of seats valid in hidden_bidinfo (0 if NULL)
    int32_t* out_n_selected,
    int32_t* out_selected_idx,    // [cfg->target_worlds] indices in 0..n_cands-1
    double* out_weights,          // [cfg->target_worlds] normalized weights summing to 1.0
    double* out_ess);             // optional ESS output (may be NULL)

/**
 * Stage 3: Score legal moves from solved DD tricks using WRR/RR, tapered/capped Q-blend,
 * and optional ply-0 1-ply single-dummy V_Q5 lead evaluation (lvqb).
 *
 * dd_tricks[i * nw + w] = remaining tricks for side-to-play after legal_cb[i] on world w.
 * Output move scores are on BEN's exact IMP (-24..+24) or MP (0..100) scale.
 *
 * Returns 0 on success, negative error code on failure.
 */
CB_API int32_t cb_score_moves(
    const CbEngine* eng,
    const CbPosition* pos,
    const CbScoreConfig* cfg,
    int32_t n_legal,
    const int32_t* legal_cb,      // [n_legal]
    const double* root_q,         // [n_legal]
    const double* fast_probs,     // [n_legal]
    int32_t nw,
    const uint64_t* sel_hands,    // [nw * 4] (required only when ply==0 and lead_val_q_blend > 0)
    const double* weights,        // [nw]
    const int32_t* dd_tricks,     // [n_legal * nw]
    const float* dummy_bidinfo,   // optional [min(nw, lead_val_worlds) * 15] for dummy at ply 0, or NULL
    double* out_move_scores,      // [n_legal]
    double* out_exp_tricks,       // [n_legal] (may be NULL)
    double* out_p_make);          // [n_legal] (may be NULL)

#ifdef __cplusplus
}  // extern "C"
#endif
