"""Unit tests for the pure Python + ONNX cardbot card-play backend."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

SRC_DIR = Path(__file__).resolve().parent.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from cardbot.encoder import (
    K_NT,
    K_PLY_DIM,
    K_STATE_DIM,
    ben_card_to_cb,
    ben_strain_to_cb,
    canon_card,
    canon_suit,
    cb_card_to_ben,
    encode_state,
    trick_winner_idx,
)
from cardbot.sampler import HiddenSampler


def test_card_and_suit_roundtrip() -> None:
    for c52 in range(52):
        cb = ben_card_to_cb(c52)
        assert 0 <= cb < 52
        assert cb_card_to_ben(cb) == c52
    # BEN 0=AS -> cardbot 51=AS; BEN 51=2C -> cardbot 0=2C
    assert ben_card_to_cb(0) == 51
    assert ben_card_to_cb(51) == 0
    assert ben_strain_to_cb(0) == K_NT
    assert ben_strain_to_cb(1) == 3  # S
    assert ben_strain_to_cb(4) == 0  # C
    for strain in range(4):
        assert canon_suit(strain, strain) == 0


def test_trick_winner() -> None:
    # Clubs led: 2C, AC, 2S (spades trump) -> 2S wins; in NT -> AC wins
    cards = [0, 12, 39]
    assert trick_winner_idx(cards, 3) == 2
    assert trick_winner_idx(cards, K_NT) == 1


def test_sampler_counts_marginals_and_weighted_draw() -> None:
    # 2 hidden seats, 10 unseen cards (5 each), seat 0 void in clubs (suit 0)
    # 3 clubs unseen (must all go to seat 1), 7 diamonds unseen (5 to seat 0, 2 to seat 1) -> C(7, 5) = 21 deals
    unseen_clubs = (1 << 0) | (1 << 1) | (1 << 2)
    unseen_diamonds = sum(1 << (13 + r) for r in range(7))
    unseen = unseen_clubs | unseen_diamonds
    played = ((1 << 52) - 1) ^ unseen

    samp = HiddenSampler(
        observer=0,
        declarer=2,
        dummy_visible=True,
        known_masks={0: 0, 2: 0},
        played_mask=played,
        hand_counts=[0, 5, 0, 5],
        void_suits=[0, 1 << 0, 0, 0],  # seat 1 (hidden slot 0) void in clubs
    )
    assert samp.hidden_seats == [1, 3]
    assert samp.count() == float(math.comb(7, 5))

    enum = samp.enumerate(100)
    assert len(enum) == 21
    keys = {(h[1], h[3]) for h in enum}
    assert len(keys) == 21

    marg = samp.card_marginals()
    for r in range(3):
        assert marg[r, 0] == 0.0 and abs(marg[r, 1] - 1.0) < 1e-9
    for r in range(7):
        assert abs(marg[13 + r, 0] - 5.0 / 7.0) < 1e-9
        assert abs(marg[13 + r, 1] - 2.0 / 7.0) < 1e-9

    rng = np.random.default_rng(42)
    w = np.ones((52, 3), dtype=np.float64)
    w[13, 0] = 10.0  # strongly favor hidden slot 0 holding 2D
    batch = samp.sample_batch(500, rng, card_weights=w)
    assert len(batch) == 500
    hits = 0
    for h in batch:
        assert h[1].bit_count() == 5 and h[3].bit_count() == 5
        assert (h[1] & unseen_clubs) == 0
        assert (h[1] | h[3]) == unseen
        if (h[1] >> 13) & 1:
            hits += 1
    assert hits > 420  # strongly shifted above uniform 5/7 (~357)


def test_encoder_shapes() -> None:
    st, hi, np_len = encode_state(
        seat=1,
        declarer=0,
        cb_strain=3,
        level=4,
        doubled=0,
        decl_vul=True,
        own_mask=(1 << 51) | (1 << 50),
        dummy_mask=0,
        decl_mask=0,
        dummy_visible=False,
        history_records=[],
        cur_trick_seats=[],
        cur_trick_cards=[],
        void_suits=[0, 0, 0, 0],
        tricks_ns=0,
        tricks_ew=0,
        bidinfo_seat=np.zeros(15, dtype=np.float32),
    )
    assert st.shape == (K_STATE_DIM,)
    assert hi.shape == (1, K_PLY_DIM)
    assert np_len == 0
    # Trump=spades -> canon card of AS (51) is 0*13 + 12 = 12
    assert st[canon_card(51, 3)] == 1.0
    assert st[548] == 1.0  # leading
    assert st[553] == 1.0  # decl vul


def test_cardbot_role() -> None:
    from types import SimpleNamespace
    from cardbot.role import cardbot_role

    def models(**kw):
        base = dict(cardbot=object(), cardbot_use_declaring=True, cardbot_use_defending=False,
                    cardbot_own_pick=False, cardbot_start_trick=2, cardbot_stop_trick=8,
                    cardbot_ben_dd_declaring=True, cardbot_ben_dd_defending=False)
        base.update(kw)
        return SimpleNamespace(**base)

    m = models()
    assert cardbot_role(m, 3, 1) == 'blend'           # declarer, trick 2
    assert cardbot_role(m, 1, 7) == 'blend'           # dummy, trick 8 (last one on)
    assert cardbot_role(m, 3, 0) is None              # trick 1: before cardbot_start_trick
    assert cardbot_role(m, 3, 8) is None              # trick 9: after cardbot_stop_trick
    assert cardbot_role(m, 0, 3) is None              # defender, defending off
    assert cardbot_role(models(cardbot_use_defending=True), 2, 3) == 'alone'
    assert cardbot_role(models(cardbot_own_pick=True), 3, 3) == 'own'
    assert cardbot_role(models(cardbot=None), 3, 3) is None   # engine not loaded


def test_fast_scores_nn() -> None:
    from types import SimpleNamespace
    import deck52
    from cardbot.engine import CardbotEngine
    from cardbot.encoder import ben_card_to_cb

    # Two spade pips (2S=12, 3S=11 in BEN52) + AS (0 in BEN52)
    ev = SimpleNamespace(
        legal_cb=[ben_card_to_cb(0), ben_card_to_cb(11), ben_card_to_cb(12)],
        fast_probs=np.array([0.6, 0.25, 0.15], dtype=np.float32),
    )
    s32 = CardbotEngine.fast_scores_nn(None, ev, 32)
    assert s32.shape == (32,)
    assert abs(float(s32[deck52.card52to32(0)]) - 0.6) < 1e-6
    # Both pips collapse into the same 32-card pip slot and sum to 0.40
    assert abs(float(s32[deck52.card52to32(11)]) - 0.40) < 1e-6
    assert abs(float(s32.sum()) - 1.0) < 1e-6

    s52 = CardbotEngine.fast_scores_nn(None, ev, 52)
    assert s52.shape == (52,)
    assert abs(float(s52[0]) - 0.6) < 1e-6
    assert abs(float(s52[11]) - 0.25) < 1e-6
    assert abs(float(s52[12]) - 0.15) < 1e-6


def test_auction_ll_opponent_weight() -> None:
    from cardbot.engine import CardbotConfig, CardbotEngine

    ll_p = np.array([-1.0, -2.0])
    ll_o = np.array([-4.0, -8.0])
    # Default: opponents weighted like partner (the previous single auc_weight behaviour)
    cfg = CardbotConfig(auc_weight=0.45)
    assert np.allclose(CardbotEngine._weigh_auction_ll(cfg, ll_p, ll_o), 0.45 * (ll_p + ll_o))
    # Opponents' bids ignored
    cfg = CardbotConfig(auc_weight=0.45, auc_weight_opponents=0.0)
    assert np.allclose(CardbotEngine._weigh_auction_ll(cfg, ll_p, ll_o), 0.45 * ll_p)
    cfg = CardbotConfig(auc_weight=0.45, auc_weight_opponents=0.1)
    assert np.allclose(CardbotEngine._weigh_auction_ll(cfg, ll_p, ll_o), 0.45 * ll_p + 0.1 * ll_o)


def test_mask_bidinfo_states() -> None:
    from cardbot.encoder import K_BIDINFO
    from cardbot.engine import CardbotConfig, CardbotEngine

    for dim in (K_STATE_DIM, 629):
        shared = np.ones(dim, dtype=np.float32)  # v1 path: fast_state is belief_state
        f, b = CardbotEngine._mask_bidinfo_states("off", shared, shared)
        assert f is shared and b is shared

        f, b = CardbotEngine._mask_bidinfo_states("belief", shared, shared)
        assert np.all(b[K_BIDINFO] == 0.0) and b.sum() == dim - 15
        assert np.all(f == 1.0)
        assert np.all(shared == 1.0)  # never masked in place

        f, b = CardbotEngine._mask_bidinfo_states("all", shared, shared)
        assert np.all(f[K_BIDINFO] == 0.0) and np.all(b[K_BIDINFO] == 0.0)
        assert f.sum() == dim - 15 and np.all(shared == 1.0)

    try:
        CardbotEngine(CardbotConfig(mask_bidinfo="opponents"))
    except ValueError:
        pass
    else:
        raise AssertionError("invalid mask_bidinfo accepted")


def test_select_lead_card_in_suit() -> None:
    import types
    from types import SimpleNamespace
    if "colorama" not in sys.modules:  # carding imports colorama for its printing only
        try:
            import colorama  # noqa: F401
        except ImportError:
            col = types.ModuleType("colorama")
            col.Fore = col.Back = col.Style = SimpleNamespace(__getattr__=lambda _: "")
            col.init = lambda *a, **k: None
            sys.modules["colorama"] = col
    import binary
    import carding
    import deck52

    hand52 = binary.parse_hand_f(52)("KQJ5.A832.T76.94")
    models = SimpleNamespace(lead_from_pips_nt="24", lead_from_pips_suit="135")
    rng = np.random.default_rng(1)
    S, H, D, C = 0, 13, 26, 39  # BEN52: suit * 13 + rank, rank 0 = ace

    def lead(c52, contract):
        return carding.select_lead_card_in_suit(hand52, c52, rng, contract, models, False)

    # Honours and 9s: top of the touching sequence in our hand
    assert lead(S + 2, "4H") == S + 1  # Q from KQJ -> K
    assert lead(S + 3, "3N") == S + 1  # J from KQJ -> K
    assert lead(H + 0, "4S") == H + 0  # A stays
    assert lead(D + 4, "4S") == D + 4  # T from T76 stays (9 not held)
    assert lead(C + 5, "4S") == C + 5  # 9 from 94 stays
    # Small cards: BEN's select_right_card for that suit
    for c52, contract in ((H + 11, "4S"), (D + 8, "3N"), (S + 9, "3N")):
        expect = int(carding.select_right_card(hand52, deck52.card52to32(c52), np.random.default_rng(1), contract, models, False))
        got = carding.select_lead_card_in_suit(hand52, c52, np.random.default_rng(1), contract, models, False)
        assert got == expect and got // 13 == c52 // 13 and hand52.reshape(-1)[got] == 1
    # Small trump: lowest trump
    assert lead(H + 11, "4H") == H + 12


def test_rich_encoder_shapes_and_auction() -> None:
    from cardbot.encoder import K_RICH_PLY_DIM, K_RICH_STATE_DIM, encode_rich_state, parse_ben_auction

    dealer, calls = parse_ben_auction(["PAD_START", "1S", "PASS", "4S", "X", "XX", "PASS", "PASS", "PASS"])
    assert dealer == 1
    assert len(calls) == 8
    assert calls[0] == 4  # 1S: (1-1)*5 + 3 + 1
    assert calls[3] == 36  # X
    assert calls[4] == 37  # XX

    st, hi, total_len = encode_rich_state(
        seat=1,
        declarer=1,
        cb_strain=3,
        level=4,
        doubled=2,
        decl_vul=True,
        own_mask=(1 << 51) | (1 << 50),
        dummy_mask=0,
        decl_mask=0,
        dummy_visible=False,
        history_records=[],
        cur_trick_seats=[],
        cur_trick_cards=[],
        void_suits=[0, 0, 0, 0],
        tricks_ns=0,
        tricks_ew=0,
        bidinfo_seat=np.zeros(15, dtype=np.float32),
        auction=["PAD_START", "1S", "PASS", "4S", "X", "XX", "PASS", "PASS", "PASS"],
    )
    assert st.shape == (K_RICH_STATE_DIM,)
    assert hi.shape == (8, K_RICH_PLY_DIM)
    assert total_len == 8
    assert st[585 + 0 * 5 + 0] == 1.0  # seat 1 (rel 0) bid trump (canon suit 0)
    assert st[605 + 0 * 4 + 0] == 1.0  # opener = rel 0
    assert st[605 + 3 * 4 + 2] == 1.0  # RHO (seat 0) doubled
    assert st[605 + 0 * 4 + 3] == 1.0  # opener (rel 0) redoubled
    assert st[622] == 1.0              # competitive (both teams made non-pass calls)
    assert st[623] == 1.0              # jump 1S -> 4S preempt flag
    assert hi[0, 66] == 1.0            # is_bid token
    assert hi[0, 67] == 1.0            # level 1
    assert hi[0, 60] == 1.0            # canon suit 0 (spades = trump)
    assert hi[0, 65] == 1.0            # is trump suit
    assert hi[3, 76] == 1.0            # double token
    assert hi[4, 77] == 1.0            # redouble token


def test_sampler_3seat_weighted_draw() -> None:
    import time

    own = (1 << 13) - 1  # observer holds all 13 clubs
    unseen = ((1 << 52) - 1) ^ own
    samp = HiddenSampler(
        observer=0,
        declarer=3,
        dummy_visible=False,
        known_masks={0: own},
        played_mask=0,
        hand_counts=[13, 13, 13, 13],
        void_suits=[0, 0, 0, 0],
    )
    assert samp.hidden_seats == [1, 2, 3]

    rng = np.random.default_rng(123)
    w = np.ones((52, 3), dtype=np.float64)
    w[13] = [20.0, 1.0, 1.0]  # favor hidden slot 0 (seat 1)
    w[14] = [1.0, 20.0, 1.0]  # favor hidden slot 1 (seat 2)
    w[15] = [1.0, 1.0, 20.0]  # favor hidden slot 2 (seat 3)

    _ = samp.sample_batch(32, rng, card_weights=w)  # warm up NumPy allocators
    t0 = time.perf_counter()
    batch = samp.sample_batch(4000, rng, card_weights=w)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms < 50.0, f"3-seat weighted sample_batch(4000) took {elapsed_ms:.1f} ms (>= 50 ms)"
    assert len(batch) == 4000

    hits = [0, 0, 0]
    for h in batch:
        assert h[0] == own
        assert h[1].bit_count() == 13 and h[2].bit_count() == 13 and h[3].bit_count() == 13
        assert (h[1] & h[2]) == 0 and (h[1] & h[3]) == 0 and (h[2] & h[3]) == 0
        assert (h[1] | h[2] | h[3]) == unseen
        hits[0] += (h[1] >> 13) & 1
        hits[1] += (h[2] >> 14) & 1
        hits[2] += (h[3] >> 15) & 1
    for k in range(3):
        assert hits[k] > 3000, f"slot {k} hits={hits[k]}/4000 did not shift strongly toward card_weights"

    # Invalid negative weights cleanly fall back to valid uniform 3-seat deals
    bad_w = np.full((52, 3), -1.0, dtype=np.float64)
    fb = samp.sample_batch(16, rng, card_weights=bad_w)
    assert len(fb) == 16
    for h in fb:
        assert h[1].bit_count() == 13 and h[2].bit_count() == 13 and h[3].bit_count() == 13
        assert (h[1] | h[2] | h[3]) == unseen


def test_fast_scores_nn_max_pool() -> None:
    from types import SimpleNamespace
    import deck52
    from cardbot.engine import CardbotConfig, CardbotEngine
    from cardbot.encoder import ben_card_to_cb

    ev = SimpleNamespace(
        legal_cb=[ben_card_to_cb(0), ben_card_to_cb(11), ben_card_to_cb(12)],
        fast_probs=np.array([0.6, 0.25, 0.15], dtype=np.float32),
    )
    s_max = CardbotEngine.fast_scores_nn(SimpleNamespace(cfg=CardbotConfig(pip_pool="max")), ev, 32)
    assert abs(float(s_max[deck52.card52to32(0)]) - 0.6) < 1e-6
    assert abs(float(s_max[deck52.card52to32(11)]) - 0.25) < 1e-6

    s_sum = CardbotEngine.fast_scores_nn(SimpleNamespace(cfg=CardbotConfig(pip_pool="sum")), ev, 32)
    assert abs(float(s_sum[deck52.card52to32(11)]) - 0.40) < 1e-6

    try:
        CardbotEngine(CardbotConfig(pip_pool="invalid"))
        assert False, "expected ValueError for invalid pip_pool"
    except ValueError:
        pass


def test_fourth_hand_penalties() -> None:
    from cardbot.encoder import K_NT
    from cardbot.engine import CardbotEngine

    # Cardbot card codes: suit (0=C, 1=D, 2=H, 3=S) * 13 + rank (0=2..12=A).
    def cb(su: int, rk: int) -> int:
        return su * 13 + rk

    m_raw = np.zeros((52, 3), dtype=np.float32)
    ace_c = cb(0, 12)  # CA
    king_c = cb(0, 11)  # CK
    queen_c = cb(0, 10)  # CQ
    ten_c = cb(0, 8)  # CT
    # Both hidden slots (0 and 1 -> e.g. seats 1=E, 3=W when N/S known) can hold CA & CQ
    m_raw[ace_c, 0] = 0.5
    m_raw[ace_c, 1] = 0.5
    m_raw[queen_c, 0] = 0.5
    m_raw[queen_c, 1] = 0.5

    # Dummy(N=0) leads C3, RHO(E=1) plays C4, Decl(S=2) wins with CK, LHO(W=3) follows with C2.
    # declarer=2 (S), hidden_seats=[1, 3] (E, W) -> both defenders; slot4 = slot of W(3) = 1.
    hist_def4_k = [(0, cb(0, 1), 0, 0), (1, cb(0, 2), 1, 0), (2, king_c, 2, 0), (3, cb(0, 0), 3, 0)]

    # 1. Defender 4th hand loses to K in Suit side suit (hearts trump=2, clubs led=0) -> CA penalized 0.03
    p1 = CardbotEngine._fourth_hand_penalties(
        history=hist_def4_k, cb_strain=2, declarer_nesw=2, hidden_seats=[1, 3], m_raw=m_raw
    )
    assert p1 == {(ace_c, 1): 0.03}, f"expected side-suit def4 penalty 0.03, got {p1}"

    # 2. Defender 4th hand loses to K in Suit trump (clubs trump=0, clubs led=0) -> CA penalized 0.05
    p2 = CardbotEngine._fourth_hand_penalties(
        history=hist_def4_k, cb_strain=0, declarer_nesw=2, hidden_seats=[1, 3], m_raw=m_raw
    )
    assert p2 == {(ace_c, 1): 0.05}, f"expected trump def4 penalty 0.05, got {p2}"

    # 3. Defender 4th hand loses to K in NT -> 0.06; loses to CT (spot <=T) in NT -> no penalty
    p3 = CardbotEngine._fourth_hand_penalties(
        history=hist_def4_k, cb_strain=K_NT, declarer_nesw=2, hidden_seats=[1, 3], m_raw=m_raw
    )
    assert p3 == {(ace_c, 1): 0.06}, f"expected NT def4 penalty 0.06, got {p3}"

    hist_def4_t = [(0, cb(0, 1), 0, 0), (1, cb(0, 2), 1, 0), (2, ten_c, 2, 0), (3, cb(0, 0), 3, 0)]
    assert CardbotEngine._fourth_hand_penalties(
        history=hist_def4_t, cb_strain=K_NT, declarer_nesw=2, hidden_seats=[1, 3], m_raw=m_raw
    ) == {}

    # 4. Declarer 4th hand loses: declarer=0(N), observer defender=1(E), hidden_seats=[0, 3](N, W).
    # Trick: E(1) leads C3, S(2) C4, W(3) CK, N(0) C2 -> slot4 = 0 (N).
    hist_decl4_k = [(1, cb(0, 1), 0, 0), (2, cb(0, 2), 1, 0), (3, king_c, 2, 0), (0, cb(0, 0), 3, 0)]
    assert CardbotEngine._fourth_hand_penalties(
        history=hist_decl4_k, cb_strain=K_NT, declarer_nesw=0, hidden_seats=[0, 3], m_raw=m_raw
    ) == {}
    p4 = CardbotEngine._fourth_hand_penalties(
        history=hist_decl4_k, cb_strain=2, declarer_nesw=0, hidden_seats=[0, 3], m_raw=m_raw
    )
    assert p4 == {(ace_c, 0): 0.05}, f"expected decl4 side-suit JQK penalty 0.05, got {p4}"

    # 5. Guards: ruffed trick, partner won, forced (only 1 hidden seat can hold CA) -> {}
    hist_ruff = [(0, cb(0, 1), 0, 0), (1, cb(0, 2), 1, 0), (2, cb(2, 0), 2, 0), (3, cb(0, 0), 3, 0)]
    assert CardbotEngine._fourth_hand_penalties(
        history=hist_ruff, cb_strain=2, declarer_nesw=2, hidden_seats=[1, 3], m_raw=m_raw
    ) == {}
    # Lead by E(1) CK, S(2) C4, N(0) C3, W(3) C2 -> E(1) won, partner of W(3)!
    hist_pwon = [(1, king_c, 0, 0), (2, cb(0, 2), 1, 0), (0, cb(0, 1), 2, 0), (3, cb(0, 0), 3, 0)]
    assert CardbotEngine._fourth_hand_penalties(
        history=hist_pwon, cb_strain=2, declarer_nesw=2, hidden_seats=[1, 3], m_raw=m_raw
    ) == {}
    m_forced = m_raw.copy()
    m_forced[ace_c, 0] = 0.0
    m_forced[ace_c, 1] = 1.0
    assert CardbotEngine._fourth_hand_penalties(
        history=hist_def4_k, cb_strain=2, declarer_nesw=2, hidden_seats=[1, 3], m_raw=m_forced
    ) == {}


def test_score_worlds_opening_lead() -> None:
    from types import SimpleNamespace
    import deck52
    from cardbot.encoder import K_NT, cb_card_to_ben
    from cardbot.engine import CardbotConfig, CardbotEngine

    eng = object.__new__(CardbotEngine)
    eng.cfg = CardbotConfig()
    assert eng.cfg.lead_weight == 0.0
    assert eng.cfg.fourth_hand_logic is False
    worlds = [[(1 << 13) - 1, ((1 << 13) - 1) << 13, ((1 << 13) - 1) << 26, ((1 << 13) - 1) << 39]]
    played_by = [0, 0, 0, 0]
    lead_cb = 12  # CA -> BEN S/C mapping handled by cb_card_to_ben
    captured = {}

    class _StubSampler:
        def get_opening_lead_scores_nn(self, auction, vuln, models, handsamples, opening_lead_card):
            captured["shape"] = handsamples.shape
            captured["sum0"] = float(handsamples[0].sum())
            captured["lead_c"] = opening_lead_card
            return np.full(len(handsamples), 0.25, dtype=np.float32)

    models_ok = SimpleNamespace(
        binfo_model=object(),
        lead_suit_model=object(),
        lead_nt_model=object(),
        n_cards_play=32,
    )
    sc = eng._score_worlds_opening_lead(
        worlds=worlds,
        lho_nesw=1,
        played_by_seat=played_by,
        opening_lead_cb=lead_cb,
        cb_strain=2,
        auction=["1H", "Pass", "2H", "Pass", "4H", "Pass", "Pass", "Pass"],
        vuln=[False, False],
        models=models_ok,
        sampler=_StubSampler(),
    )
    assert sc is not None and sc.shape == (1,) and abs(float(sc[0]) - 0.25) < 1e-6
    assert captured["shape"] == (1, 32)
    assert abs(captured["sum0"] - 13.0) < 1e-6
    assert captured["lead_c"] == deck52.card52to32(cb_card_to_ben(lead_cb))

    # Graceful None return when sampler or lead model is absent (e.g. cardbot_api.py)
    assert eng._score_worlds_opening_lead(
        worlds=worlds, lho_nesw=1, played_by_seat=played_by, opening_lead_cb=lead_cb,
        cb_strain=2, auction=["1H", "Pass", "Pass", "Pass"], vuln=[False, False],
        models=models_ok, sampler=None,
    ) is None
    models_no_lead = SimpleNamespace(binfo_model=object(), lead_suit_model=None, lead_nt_model=None, n_cards_play=32)
    assert eng._score_worlds_opening_lead(
        worlds=worlds, lho_nesw=1, played_by_seat=played_by, opening_lead_cb=lead_cb,
        cb_strain=K_NT, auction=["1NT", "Pass", "Pass", "Pass"], vuln=[False, False],
        models=models_no_lead, sampler=_StubSampler(),
    ) is None


def test_cardbot_play_reward_threshold_override() -> None:
    from configparser import ConfigParser
    import types
    from types import SimpleNamespace

    # 1. Verify shipped configs keep [cardplay] at 0.8 and override [cardbot] where intended
    cfg_dir = SRC_DIR / "config"
    for name, expected_cb in (
        ("BENCB.conf", -1.0),
        ("default_api.conf", -1.0),
        ("cardbot-alone-onnx.conf", -1.0),
        ("cardbot-blend-onnx.conf", None),
    ):
        cp = ConfigParser()
        assert cp.read(cfg_dir / name), f"failed to read {name}"
        assert cp.getfloat("cardplay", "play_reward_threshold_NN") == 0.8, name
        got_cb = (
            cp.getfloat("cardbot", "play_reward_threshold_NN")
            if cp.has_option("cardbot", "play_reward_threshold_NN") else None
        )
        assert got_cb == expected_cb, f"{name}: expected [cardbot] threshold {expected_cb}, got {got_cb}"

    # 2. Verify CardPlayer applies [cardbot] override only when cardbot picks the card,
    #    and falls back to [cardplay] play_reward_threshold_NN when unset (None).
    for mod in ("tensorflow", "colorama", "scipy", "scipy.stats"):
        if mod not in sys.modules:
            try:
                __import__(mod)
            except ImportError:
                m = types.ModuleType(mod)
                if mod == "colorama":
                    m.Fore = m.Back = m.Style = SimpleNamespace(__getattr__=lambda _: "")
                    m.init = lambda *a, **k: None
                sys.modules[mod] = m

    import deck52
    from botcardplayer import CardPlayer

    # Two cards: AS (0) has higher DD score (1.0) and low NN score (0.1);
    # AH (13) has lower DD score (0.0) and high NN score (0.9).
    # With threshold=0.8 and IMP factor=2, AH gets +1.8 -> 1.8 > 1.0 (AH wins).
    # With threshold=-1 or 0.0, no bonus is added -> AS wins (1.0 > 0.0).
    c_dd = 0     # AS
    c_nn = 13    # AH
    card_dd = {
        c_dd: (9.0, 1.0, 0.9, "dd"),
        c_nn: (9.0, 0.0, 0.9, "dd"),
    }
    nn_scores = np.zeros(32, dtype=np.float32)
    nn_scores[deck52.card52to32(c_dd)] = 0.1
    nn_scores[deck52.card52to32(c_nn)] = 0.9

    def make_player(ben_thresh: float, cb_thresh):
        class _StubCardbot:
            def evaluate_play(self, player, cur, tricks, play_check=None):
                return SimpleNamespace(fallback=None, dd_solved=None, weights=None, quality=1.0)
            def fast_scores_nn(self, ev, n_cards):
                return nn_scores
            def review_samples(self, ev, n):
                return []

        p = object.__new__(CardPlayer)
        p.models = SimpleNamespace(
            n_cards_play=32,
            pimc_trust_NN=0.0,
            play_reward_threshold_NN=ben_thresh,
            cardbot_play_reward_threshold_NN=cb_thresh,
            play_reward_threshold_NN_factor_IMP=2.0,
            play_reward_threshold_NN_factor_MP=5.0,
            matchpoint=False,
            use_real_imp_or_mp=True,
            pimc_ben_dd_declaring=False,
            pimc_ben_dd_defending=False,
            use_suit_adjust=False,
            draw_trump_reward=0.0,
            draw_trump_penalty=0.0,
            cardbot=_StubCardbot(),
            cardbot_weight=0.5,
            force_suitc=False,
            use_suitc=False,
        )
        p.player_i = 3
        p.strain_i = 0  # NT
        p.contract = "3NS"
        p.hand_str = "A2.A2.32.5432"
        p.public_hand_str = "K3.K3.54.9876"
        p.missing_cards = np.zeros(4, dtype=int)
        p.sample_hands_for_review = 0
        p.verbose = False
        p.get_random_generator = lambda: np.random.default_rng(0)
        p.calculate_trump_adjust = lambda *a, **k: [0, 0, 0, 0]
        p.calculate_suit_adjust_for_nt = lambda *a, **k: [0, 0, 0, 0]
        p.cardbot_play_check = lambda *a, **k: None
        p.score_dd_solved = lambda *a, **k: (card_dd, ([], 0))
        return p

    # Shared models: [cardplay]=0.8, [cardbot]=-1 -> BEN gets bonus (AH), cardbot disables bonus (AS)
    p = make_player(ben_thresh=0.8, cb_thresh=-1.0)
    ben_resp = p.pick_card_after_pimc_eval(
        0, 0, [], [], None, card_dd, None, 1.0, [], "Lead", p.missing_cards, ([], 0), None, nn_scores
    )
    assert ben_resp.card.code() == c_nn, f"stock BEN should apply 0.8 bonus and pick AH, got {ben_resp.card}"

    cb_resp = p.play_card_cardbot("alone", 0, 0, [], [], None, 1.0, None, None, "Lead")
    assert cb_resp.card.code() == c_dd, f"cardbot with -1 override should skip bonus and pick AS, got {cb_resp.card}"

    # Fallback: [cardbot] unset (None) inherits [cardplay]=0.8 -> cardbot applies bonus (AH)
    p_fallback = make_player(ben_thresh=0.8, cb_thresh=None)
    cb_fb = p_fallback.play_card_cardbot("alone", 0, 0, [], [], None, 1.0, None, None, "Lead")
    assert cb_fb.card.code() == c_nn, f"cardbot with None override should inherit 0.8, got {cb_fb.card}"

    # Edge case: [cardbot]=0.0 must disable bonus rather than falling back to [cardplay]=0.8
    p_zero = make_player(ben_thresh=0.8, cb_thresh=0.0)
    cb_zero = p_zero.play_card_cardbot("alone", 0, 0, [], [], None, 1.0, None, None, "Lead")
    assert cb_zero.card.code() == c_dd, f"cardbot with 0.0 override should disable bonus, got {cb_zero.card}"

    # Symmetric case: [cardplay]=-1, [cardbot]=0.5 -> BEN skips bonus (AS), cardbot applies bonus (AH)
    p_sym = make_player(ben_thresh=-1.0, cb_thresh=0.5)
    ben_sym = p_sym.pick_card_after_pimc_eval(
        0, 0, [], [], None, card_dd, None, 1.0, [], "Lead", p_sym.missing_cards, ([], 0), None, nn_scores
    )
    cb_sym = p_sym.play_card_cardbot("alone", 0, 0, [], [], None, 1.0, None, None, "Lead")
    assert ben_sym.card.code() == c_dd
    assert cb_sym.card.code() == c_nn


def test_parse_ben_auction_v5() -> None:
    from cardbot.native import parse_ben_auction_v5

    dealer, calls = parse_ben_auction_v5(
        ["PAD_START", "PAD_START", "1C", "1N", "X", "XX", "PASS", "7N", "PASS", "PASS", "PASS", "PAD_END"]
    )
    assert dealer == 2
    # scoring.h encoding: 0=Pass, 1=X, 2=XX, 3..37=(lvl-1)*5+cb_strain+3 (C=0,D=1,H=2,S=3,N=4)
    assert calls == [3, 7, 1, 2, 0, 37, 0, 0, 0]


def test_config_backward_compat_and_v4_defaults() -> None:
    import configparser
    from cardbot.engine import CardbotConfig

    repo_root = SRC_DIR.parent
    # Existing ONNX configs must keep ALL v4 native features disabled by default
    for name in ("cardbot-alone-onnx.conf", "cardbot-blend-onnx.conf", "cardbot_api.conf"):
        conf = configparser.ConfigParser()
        assert conf.read(str(repo_root / "src" / "config" / name))
        cfg = CardbotConfig.from_configparser(conf)
        assert cfg.fast_suit.endswith(".onnx"), f"{name} unexpectedly changed fast_suit={cfg.fast_suit}"
        assert cfg.belief_suit.endswith(".onnx"), f"{name} unexpectedly changed belief_suit={cfg.belief_suit}"
        assert cfg.stratified_resample is False
        assert cfg.weighted_rr is False
        assert cfg.play_lik_weight == 0.0
        assert cfg.lead_lik_weight == 0.0
        assert cfg.lead_carding_weight == 0.0
        assert cfg.q_blend == 0.0
        assert cfg.lead_val_q_blend == 0.0
        assert cfg.auc_model == ""
        assert cfg.auc_opp_model == ""

    # BENCB.conf, Muppet.conf and default_api.conf (playEngine=BENCB) use native C++ v4 .bin play/belief models + BEN's own bidder + v8.2.6 parameters
    for name in ("BENCB.conf", "Muppet.conf", "default_api.conf"):
        conf = configparser.ConfigParser()
        assert conf.read(str(repo_root / "src" / "config" / name))
        cfg = CardbotConfig.from_configparser(conf)
        assert cfg.fast_suit == "models/cardbot/cardbot_v4_q_suit.bin"
        assert cfg.fast_nt == "models/cardbot/cardbot_v4_q_nt.bin"
        assert cfg.belief_suit == "models/cardbot/cardbot_v4_belief_suit.bin"
        assert cfg.belief_nt == "models/cardbot/cardbot_v4_belief_nt.bin"
        assert cfg.auc_model == ""
        assert abs(cfg.auc_weight - 0.45) < 1e-9
        assert abs(cfg.lead_weight - 0.5) < 1e-9
        assert cfg.lead_lik_weight == 0.0
        assert cfg.lead_carding_weight == 0.0
        assert cfg.use_ben_lead_suit_adjust is False
        assert cfg.worlds == 200
        assert cfg.stratified_resample is True
        assert cfg.weighted_rr is True
        assert cfg.play_weight == 0.0
        assert cfg.play_lik_weight == 1.0
        assert abs(cfg.play_lik_temp - 0.55) < 1e-9
        assert abs(cfg.q_blend - 0.35) < 1e-9
        assert abs(cfg.def_q_blend - 0.0) < 1e-9
        assert abs(cfg.nt_q_blend - 0.35) < 1e-9
        assert abs(cfg.nt_def_q_blend - 0.0) < 1e-9
        assert abs(cfg.lead_q_blend - 0.50) < 1e-9
        assert abs(cfg.q_blend_cap - 0.40) < 1e-9
        assert abs(cfg.lead_val_q_blend - 0.50) < 1e-9
        assert cfg.lead_val_worlds == 64


def test_native_v4_engine_end_to_end() -> None:
    import configparser
    from types import SimpleNamespace
    from cardbot.engine import CardbotConfig, CardbotEngine, _mask_to_pbn
    from cardbot.native import find_library

    repo_root = SRC_DIR.parent
    if find_library(base_path=str(repo_root)) is None:
        return  # skip on platforms without prebuilt libcardbot

    conf = configparser.ConfigParser()
    assert conf.read(str(repo_root / "src" / "config" / "BENCB.conf"))
    cfg = CardbotConfig.from_configparser(conf)
    cfg.worlds = 32
    cfg.lead_val_worlds = 16
    eng = CardbotEngine(cfg, base_path=str(repo_root))
    assert eng._native is not None
    assert eng._has_native_auc is False
    assert eng._native.has_auc is False
    assert eng._native.info() == (4, 4, 2, 2)

    # Synthetic 4-hand deal for 4S by South (declarer=2, LHO=3 West on lead, dummy=0 North)
    # Partition 52 cards cleanly into 4 x 13-card hands
    rng = np.random.default_rng(2026)
    perm = rng.permutation(52)
    hands = [0, 0, 0, 0]
    for s in range(4):
        for c in perm[s * 13 : (s + 1) * 13]:
            hands[s] |= 1 << int(c)

    class _StubDDS:
        def solve(self, strain_i, leader, cur_trick, hands_pbn, solutions, purpose="play"):
            # Return legal cards of the active seat with deterministic synthetic tricks
            out = {}
            nw = len(hands_pbn)
            # Determine legal cards from own_mask passed to test
            for cb_c in range(52):
                if (active_legal >> cb_c) & 1:
                    out[cb_card_to_ben(cb_c)] = [7] * nw
            return out

    stub_models_imp = SimpleNamespace(bidder_model=None, opponent_model=None, binfo_model=None, matchpoint=False, n_cards_bidding=24)
    stub_models_mp = SimpleNamespace(bidder_model=None, opponent_model=None, binfo_model=None, matchpoint=True, n_cards_bidding=24)
    auction = ["PAD_START", "PAD_START", "1S", "PASS", "2S", "PASS", "4S", "PASS", "PASS", "PASS"]

    # 1. Opening lead (ply 0, LHO=3, IMP & MP, exercises BV5B 3-seat bdraw + SIR + WRR + lqb + lvqb)
    active_legal = hands[3]
    for models_obj in (stub_models_imp, stub_models_mp):
        ev0 = eng._evaluate(
            seat_nesw=3,
            contract="4SS",
            is_decl_vuln=True,
            vuln=[True, False],
            auction=auction,
            own_mask=hands[3],
            dummy_mask=0,
            decl_mask=0,
            dummy_visible=False,
            tricks52=[],
            current_trick52=[],
            models=models_obj,
            sampler=None,
            dds=_StubDDS(),
            rng=np.random.default_rng(7),
        )
        assert ev0.fallback is None
        assert ev0.move_scores is not None and len(ev0.move_scores) == 13
        assert abs(float(ev0.weights.sum()) - 1.0) < 1e-9
        assert all(math.isfinite(v) for v in ev0.move_scores.values())
        assert len(eng.review_samples(ev0, 5)) == 5

    # 2. Midgame (ply 4 after 1 complete trick, exercises play_lik + SIR + WRR + capped qb)
    # Play one valid trick: W leads, N/E/S follow suit (or lowest card if void)
    t0_cb = []
    cur_h = list(hands)
    led_su = -1
    for pos_i in range(4):
        s = (3 + pos_i) & 3
        m = cur_h[s]
        if pos_i > 0:
            in_su = m & (0x1FFF << (led_su * 13))
            if in_su:
                m = in_su
        c = (m & -m).bit_length() - 1
        if pos_i == 0:
            led_su = c // 13
        cur_h[s] ^= 1 << c
        t0_cb.append(c)
    wi = trick_winner_idx(t0_cb, 3)
    nxt_seat = (3 + wi) & 3
    tricks52 = [[cb_card_to_ben(c) for c in t0_cb]]
    active_legal = cur_h[nxt_seat]

    for models_obj in (stub_models_imp, stub_models_mp):
        ev4 = eng._evaluate(
            seat_nesw=nxt_seat,
            contract="4SS",
            is_decl_vuln=True,
            vuln=[True, False],
            auction=auction,
            own_mask=cur_h[nxt_seat],
            dummy_mask=cur_h[0],
            decl_mask=cur_h[2] if nxt_seat in (0, 2) else 0,
            dummy_visible=True,
            tricks52=tricks52,
            current_trick52=[],
            models=models_obj,
            sampler=None,
            dds=_StubDDS(),
            rng=np.random.default_rng(11),
        )
        assert ev4.fallback is None
        assert ev4.move_scores is not None and len(ev4.move_scores) == 12
        assert abs(float(ev4.weights.sum()) - 1.0) < 1e-9
        assert all(math.isfinite(v) for v in ev4.move_scores.values())
        s32 = eng.fast_scores_nn(ev4, 32)
        assert s32.shape == (32,) and float(s32.max()) > 0.0

        # GET /samples: whole deals, the played cards back in the hands that played them, the likeliest first
        played52: list[list[int]] = [[], [], [], []]
        for pos_i, c in enumerate(tricks52[0]):
            played52[(3 + pos_i) & 3].append(c)
        deals = eng.sampled_deals(ev4, played52)
        assert len(deals) == len(ev4.worlds)
        assert [w for _, w in deals] == sorted((float(w) for w in ev4.weights), reverse=True)
        for deal, _ in deals:
            cards = [su + r for hand in deal for su, suit in zip("SHDC", hand.split(".")) for r in suit]
            assert len(cards) == 52 and len(set(cards)) == 52
            assert all(len(hand) == 13 + 3 for hand in deal)
            assert deal[nxt_seat] == _mask_to_pbn(hands[nxt_seat])
            assert deal[0] == _mask_to_pbn(hands[0])
    # A forced card: cardbot draws no worlds
    assert eng.sampled_deals(SimpleNamespace(fallback=object(), dd_solved=None), [[], [], [], []]) == []

    # 3. Verify _resolve_model_path_with_tag preserves '@sys' suffix cleanly
    from cardbot.engine import _resolve_model_path_with_tag
    full_spec, file_path = _resolve_model_path_with_tag("models/cardbot/cardbot_v4_auc.bin@21gf", str(repo_root))
    assert full_spec.endswith("cardbot_v4_auc.bin@21gf")
    assert file_path.endswith("cardbot_v4_auc.bin")

    eng._native.close()


def test_native_v4_fallback_to_onnx_v3() -> None:
    """When libcardbot cannot be loaded, BENCB.conf must fall back cleanly to ONNX v3 instead of crashing."""
    import configparser
    import os
    from cardbot.engine import CardbotConfig, CardbotEngine

    repo_root = SRC_DIR.parent
    conf = configparser.ConfigParser()
    assert conf.read(str(repo_root / "src" / "config" / "BENCB.conf"))
    cfg = CardbotConfig.from_configparser(conf, default_play_weight=0.5)
    assert cfg.fast_suit.endswith(".bin")

    old_env = os.environ.get("BEN_CARDBOT_LIB")
    try:
        os.environ["BEN_CARDBOT_LIB"] = "/nonexistent/path/to/libcardbot.so"
        eng = CardbotEngine(cfg, base_path=str(repo_root))
    finally:
        if old_env is None:
            os.environ.pop("BEN_CARDBOT_LIB", None)
        else:
            os.environ["BEN_CARDBOT_LIB"] = old_env

    assert eng._native is None, "Expected fallback to pure-Python ONNX v3 backend"
    assert eng.cfg.fast_suit.endswith("cardbot_v3_fast_suit.onnx")
    assert eng.cfg.play_weight == 0.5
    assert eng.cfg.suit_belief_temp == 2.0 and eng.cfg.nt_belief_temp == 1.0
    assert eng.cfg.use_ben_lead_suit_adjust is True


if __name__ == "__main__":
    test_card_and_suit_roundtrip()
    test_trick_winner()
    test_sampler_counts_marginals_and_weighted_draw()
    test_sampler_3seat_weighted_draw()
    test_encoder_shapes()
    test_cardbot_role()
    test_fast_scores_nn()
    test_fast_scores_nn_max_pool()
    test_fourth_hand_penalties()
    test_score_worlds_opening_lead()
    test_cardbot_play_reward_threshold_override()
    test_auction_ll_opponent_weight()
    test_mask_bidinfo_states()
    test_select_lead_card_in_suit()
    test_rich_encoder_shapes_and_auction()
    test_parse_ben_auction_v5()
    test_config_backward_compat_and_v4_defaults()
    test_native_v4_engine_end_to_end()
    test_native_v4_fallback_to_onnx_v3()
    print("All cardbot unit tests passed!")
