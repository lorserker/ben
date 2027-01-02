"""BEN must be deterministic: a claim check draws its layouts from the position, so the same question gets the
same layouts whatever was asked before. Run with pytest."""

from __future__ import annotations

import random
import sys
from pathlib import Path

import numpy as np

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import deck52
from claim import Claimer

# N E S W; 9 cards each, so there are far more layouts than the samples drawn
HANDS = ["AKQ5.KJ4.A7.", "T98.Q73.J54.", "J74.A98.KQ2.", "632.T52.T98."]
PLAYED = [c for c in range(52) if c not in {deck52.encode_card(s + r) for h in HANDS for s, x in zip("SHDC", h.split(".")) for r in x}]


class FakeDDS:
    def __init__(self) -> None:
        self.layouts: list[list[str]] = []

    def solve(self, strain_i, leader_i, current_trick, hands_pbn, solutions, purpose=None):
        self.layouts.append(list(hands_pbn))
        return {0: [9] * len(hands_pbn)}


def hand52(hand: str) -> np.ndarray:
    out = np.zeros(52, dtype=int)
    for suit, ranks in zip("SHDC", hand.split(".")):
        for rank in ranks:
            out[deck52.encode_card(suit + rank)] = 1
    return out


def layouts(method: str) -> list[list[str]]:
    dds = FakeDDS()
    claimer = Claimer(False, dds)
    hands = [hand52(h) for h in HANDS]
    if method == "claimcheck":
        claimer.claimcheck(0, 3, [hands[0], hands[2]], [PLAYED], [deck52.encode_card("SA")], [set()] * 4, [6, 6, 6, 6], [], 50, 9)
    elif method == "claimapi":
        by_player = [hands[1], hands[2], hands[3], hands[0]]  # lefty, dummy, righty, declarer
        claimer.claimapi(0, 3, by_player, 50, hands[1] + hands[3], [])
    else:
        claimer.claim(0, 3, [hands[1], hands[2], hands[3], hands[0]], 50)
    return dds.layouts


def test_claims_draw_the_same_layouts() -> None:
    for method in ("claimcheck", "claimapi", "claim"):
        random.seed(1)
        np.random.seed(1)
        first = layouts(method)
        random.seed(2)
        np.random.seed(2)
        assert max(len(x) for x in first) >= 50
        assert layouts(method) == first, method
