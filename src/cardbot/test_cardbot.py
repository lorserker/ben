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


if __name__ == "__main__":
    test_card_and_suit_roundtrip()
    test_trick_winner()
    test_sampler_counts_marginals_and_weighted_draw()
    test_encoder_shapes()
    print("All cardbot unit tests passed!")
