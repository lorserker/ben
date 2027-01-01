"""GET /samples in the play: util.rollout_worlds gives every sampled world as four original 13-card hands.

Row 0 of a player's rollout states is the hand as dealt and row trick_i what is left of it. Reading row 0 and
adding the cards played gave 16-card hands after three tricks; trick 1 could not show it. Run with pytest."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import deck52
from util import rollout_worlds

# 3N by North: by declarer-relative player, lefty (E), dummy (S), righty (W), declarer (N)
HANDS = ["T98.QT2.J986.QJ9", "J74.A986.KQ2.T75", "632.753.T54.A643", "AKQ5.KJ4.A73.K82"]
# The first three tricks, by the same player order
PLAYED = [["ST", "H2", "HT"], ["S4", "HA", "H6"], ["S2", "H3", "H5"], ["SQ", "H4", "HK"]]
DECLARER_NORTH = 0
RANKS = "AKQJT98765432"


def cards_of(hand: str) -> list[str]:
    return [suit + rank for suit, ranks in zip("SHDC", hand.split(".")) for rank in ranks]


def hand32(cards: list[str]) -> np.ndarray:
    """The 32-card form: 7 and lower share the last place of their suit."""
    out = np.zeros(32, dtype=np.int8)
    for card in cards:
        out["SHDC".index(card[0]) * 8 + min(RANKS.index(card[1]), 7)] += 1
    return out


def rollout_states(trick_i: int, n_samples: int = 2) -> list[np.ndarray]:
    """As Sample.init_rollout_states_iterative builds them: row k is the hand at the start of trick k."""
    states = [np.zeros((n_samples, 13, 298), dtype=np.int8) for _ in range(4)]
    for p in range(4):
        for k in range(trick_i + 1):
            states[p][:, k, :32] = hand32([c for c in cards_of(HANDS[p]) if c not in PLAYED[p][:k]])
    return states


def small_as_x(hand: str, played: list[str]) -> str:
    """The hand as /samples shows it: 7 and lower are x unless the card has been played."""
    suits = []
    for suit, ranks in zip("SHDC", hand.split(".")):
        shown = [r if RANKS.index(r) < 7 or suit + r in played else "x" for r in ranks]
        suits.append("".join(sorted(shown, key=lambda r: RANKS.index(r) if r != "x" else len(RANKS))))
    return ".".join(suits)


@pytest.mark.parametrize("trick_i", [0, 1, 2, 3])
def test_rollout_worlds_are_original_hands(trick_i: int) -> None:
    played = [cards[:trick_i] for cards in PLAYED]
    played52 = [[deck52.encode_card(c) for c in cards] for cards in played]
    worlds = rollout_worlds(rollout_states(trick_i), [0.75, 0.5], played52, DECLARER_NORTH, trick_i)

    # Players to N E S W with North declarer
    expected = [small_as_x(HANDS[p], played[p]) for p in (3, 0, 1, 2)]
    assert worlds == [(expected, 0.75), (expected, 0.5)]
    assert all(len(cards_of(hand)) == 13 for hands, _ in worlds for hand in hands)


def test_cards_on_the_table_are_shown() -> None:
    """Trick 2, led by declarer: H4 and the small heart after it are named, HA was never an x."""
    played = [cards[:1] for cards in PLAYED]
    played52 = [[deck52.encode_card(c) for c in cards] for cards in played]
    table = ["H4", "H2", "HA"]  # declarer, lefty, dummy
    worlds = rollout_worlds(rollout_states(1), [0.75, 0.5], played52, DECLARER_NORTH, 1,
                            [deck52.encode_card(c) for c in table], 3)

    shown = [played[0] + ["H2"], played[1] + ["HA"], played[2], played[3] + ["H4"]]
    expected = [small_as_x(HANDS[p], shown[p]) for p in (3, 0, 1, 2)]
    assert worlds == [(expected, 0.75), (expected, 0.5)]
