"""Exact dynamic-programming hidden-hand sampler for Bridge (pure NumPy).

Matches cardbot::HiddenDeal<13> (https://github.com/frigoow/cardbot-framework)
and bridge::BridgeSampler (https://github.com/frigoow/bridge-bot):
  - Ply 0 (3 hidden seats, no voids): vectorized uniform 3-seat deal.
  - Ply >= 1 (2 hidden seats, with exact voids): O(N * 14) 2-seat DP for exact
    deal counts, exact per-card marginals, exact enumeration when few worlds
    remain, and vectorized BeliefNet-weighted proposal sampling (bdraw).
"""

from __future__ import annotations

import numpy as np

from cardbot.encoder import K_CARDS


class HiddenSampler:
    """Exact hidden-hand sampler for one Bridge observation."""

    def __init__(
        self,
        *,
        observer: int,
        declarer: int,
        dummy_visible: bool,
        known_masks: dict[int, int],
        played_mask: int,
        hand_counts: list[int],
        void_suits: list[int],
    ) -> None:
        self.observer = observer
        self.known_masks = dict(known_masks)
        self.void_suits = list(void_suits)

        # Collect hidden seats in fixed relative order starting from (observer + 1) & 3
        self.hidden_seats: list[int] = []
        self.need: list[int] = []
        for off in (1, 2, 3):
            s = (observer + off) & 3
            if s not in self.known_masks:
                self.hidden_seats.append(s)
                self.need.append(hand_counts[s])
        self.n_hidden = len(self.hidden_seats)

        known_all = played_mask
        for m in self.known_masks.values():
            known_all |= m
        unseen_mask = ((1 << K_CARDS) - 1) & ~known_all

        self.cards: list[int] = []
        self.domains: list[int] = []
        mm = unseen_mask
        while mm:
            lsb = mm & -mm
            c = lsb.bit_length() - 1
            su = c // 13
            dom = 0
            for k, hs in enumerate(self.hidden_seats):
                if not ((void_suits[hs] >> su) & 1):
                    dom |= 1 << k
            self.cards.append(c)
            self.domains.append(dom)
            mm ^= lsb

        self.n_cards = len(self.cards)
        self._ways2: np.ndarray | None = None
        if self.n_hidden == 2:
            self._ways2 = self._build_ways2()

    def _build_ways2(self, weights: np.ndarray | None = None) -> np.ndarray:
        """2-seat DP: w[i, a] = ways to deal cards[i:] with a left for seat 0."""
        n = self.n_cards
        max_a = self.need[0]
        max_b = self.need[1]
        w = np.zeros((n + 1, max_a + 1), dtype=np.float64)
        w[n, 0] = 1.0
        for i in range(n - 1, -1, -1):
            rem = n - i
            a_lo = max(0, rem - max_b)
            a_hi = min(max_a, rem)
            if a_lo > a_hi:
                continue
            d = self.domains[i]
            nxt = w[i + 1]
            cur = w[i]
            w0 = float(weights[i, 0]) if weights is not None else 1.0
            w1 = float(weights[i, 1]) if weights is not None else 1.0
            if (d & 1) and w0 > 0.0:
                lo1 = max(1, a_lo)
                if lo1 <= a_hi:
                    cur[lo1 : a_hi + 1] += w0 * nxt[lo1 - 1 : a_hi]
            if (d & 2) and w1 > 0.0:
                cur[a_lo : a_hi + 1] += w1 * nxt[a_lo : a_hi + 1]
        return w

    def count(self) -> float:
        """Exact number of consistent hidden-hand deals (for 2 hidden seats; large estimate for 3)."""
        if self.n_hidden == 0:
            return 1.0
        if self.n_hidden == 1:
            return 1.0 if all(d & 1 for d in self.domains) else 0.0
        if self.n_hidden == 2:
            assert self._ways2 is not None
            return float(self._ways2[0, self.need[0]])
        # 3 hidden seats (opening lead, 39 cards): >> any enumeration cap
        if self.n_cards >= 20:
            return 1e15
        # Small 3-seat fallback count
        return float(self._count3())

    def _count3(self) -> float:
        n = self.n_cards
        na, nb, nc = self.need
        w = np.zeros((na + 1, nb + 1), dtype=np.float64)
        w[0, 0] = 1.0
        for i in range(n - 1, -1, -1):
            d = self.domains[i]
            nw = np.zeros_like(w)
            if d & 1:
                nw[1:, :] += w[:-1, :]
            if d & 2:
                nw[:, 1:] += w[:, :-1]
            if d & 4:
                nw += w
            w = nw
        return float(w[na, nb])

    def card_marginals(self) -> np.ndarray:
        """Exact per-card hidden-seat marginals [52, 3] in cardbot card order."""
        out = np.zeros((K_CARDS, 3), dtype=np.float64)
        if self.n_hidden == 0 or self.n_cards == 0:
            return out
        if self.n_hidden == 1:
            for c, d in zip(self.cards, self.domains):
                if d & 1:
                    out[c, 0] = 1.0
            return out
        if self.n_hidden == 2:
            assert self._ways2 is not None
            total = float(self._ways2[0, self.need[0]])
            if total <= 0.0:
                return out
            n = self.n_cards
            max_a = self.need[0]
            # Forward DP: f[i, a] = ways to deal cards[:i] with a remaining for seat 0
            f = np.zeros(max_a + 1, dtype=np.float64)
            f[max_a] = 1.0
            for i in range(n):
                c = self.cards[i]
                d = self.domains[i]
                nxt = self._ways2[i + 1]
                nf = np.zeros(max_a + 1, dtype=np.float64)
                p0 = 0.0
                p1 = 0.0
                if d & 1:
                    # seat 0 gets card i: state a -> a - 1 for a in 1..max_a
                    contrib = f[1:] * nxt[:-1]
                    p0 = float(contrib.sum())
                    nf[:-1] += f[1:]
                if d & 2:
                    # seat 1 gets card i: state a -> a
                    contrib = f * nxt
                    p1 = float(contrib.sum())
                    nf += f
                s = p0 + p1
                if s > 0.0:
                    out[c, 0] = p0 / s
                    out[c, 1] = p1 / s
                f = nf
            return out

        # 3 hidden seats without voids (ply 0): uniform exact marginals = need[k] / n_cards
        if all(d == 7 for d in self.domains):
            inv_n = 1.0 / float(self.n_cards)
            for c in self.cards:
                out[c, 0] = self.need[0] * inv_n
                out[c, 1] = self.need[1] * inv_n
                out[c, 2] = self.need[2] * inv_n
        return out

    def enumerate(self, cap: int) -> list[list[int]]:
        """Enumerate up to `cap` consistent 4-seat hand masks."""
        if cap <= 0 or self.n_hidden != 2:
            if self.n_hidden == 1 and cap > 0:
                h = [self.known_masks.get(s, 0) for s in range(4)]
                m = 0
                for c in self.cards:
                    m |= 1 << c
                h[self.hidden_seats[0]] = m
                return [h]
            return []
        assert self._ways2 is not None
        if self._ways2[0, self.need[0]] <= 0.0:
            return []
        base = [self.known_masks.get(s, 0) for s in range(4)]
        s0, s1 = self.hidden_seats[0], self.hidden_seats[1]
        n = self.n_cards
        cards = self.cards
        domains = self.domains
        w = self._ways2
        results: list[list[int]] = []

        def dfs(i: int, a: int, m0: int, m1: int) -> None:
            if len(results) >= cap:
                return
            if i == n:
                if a == 0:
                    h = base.copy()
                    h[s0] = m0
                    h[s1] = m1
                    results.append(h)
                return
            d = domains[i]
            bit = 1 << cards[i]
            if (d & 1) and a > 0 and w[i + 1, a - 1] > 0.0:
                dfs(i + 1, a - 1, m0 | bit, m1)
                if len(results) >= cap:
                    return
            if (d & 2) and w[i + 1, a] > 0.0:
                dfs(i + 1, a, m0, m1 | bit)

        dfs(0, self.need[0], 0, 0)
        return results

    def sample_batch(
        self,
        n_draw: int,
        rng: np.random.Generator,
        card_weights: np.ndarray | None = None,
    ) -> list[list[int]]:
        """Draw `n_draw` consistent 4-seat hand masks (vectorized in NumPy).

        card_weights: optional [52, 3] per-card weights for hidden_seats_[0..n_hidden-1].
        """
        if n_draw <= 0:
            return []
        base = [self.known_masks.get(s, 0) for s in range(4)]

        if self.n_hidden == 0:
            return [base]
        if self.n_hidden == 1:
            h = base.copy()
            m = 0
            for c in self.cards:
                m |= 1 << c
            h[self.hidden_seats[0]] = m
            return [h]

        if self.n_hidden == 2:
            if card_weights is not None:
                cw = np.asarray([card_weights[c, :2] for c in self.cards], dtype=np.float64)
                w = self._build_ways2(cw)
                if w[0, self.need[0]] <= 0.0:
                    cw = None
                    w = self._ways2
            else:
                cw = None
                w = self._ways2
            assert w is not None
            if w[0, self.need[0]] <= 0.0:
                return []

            a = np.full(n_draw, self.need[0], dtype=np.int32)
            m0 = np.zeros(n_draw, dtype=np.uint64)
            m1 = np.zeros(n_draw, dtype=np.uint64)
            u_all = rng.random((self.n_cards, n_draw))
            for i in range(self.n_cards):
                d = self.domains[i]
                bit = np.uint64(1 << self.cards[i])
                nxt = w[i + 1]
                w0 = float(cw[i, 0]) if cw is not None else 1.0
                w1 = float(cw[i, 1]) if cw is not None else 1.0

                if (d & 1) and (d & 2):
                    can0 = a > 0
                    a_dec = np.where(can0, a - 1, 0)
                    mass0 = np.where(can0, w0 * nxt[a_dec], 0.0)
                    mass1 = w1 * nxt[a]
                    tot = mass0 + mass1
                    take0 = (u_all[i] * tot) < mass0
                    m0 = np.where(take0, m0 | bit, m0)
                    m1 = np.where(take0, m1, m1 | bit)
                    a = np.where(take0, a - 1, a)
                elif d & 1:
                    m0 |= bit
                    a -= 1
                else:
                    m1 |= bit

            s0, s1 = self.hidden_seats[0], self.hidden_seats[1]
            m0_list = m0.tolist()
            m1_list = m1.tolist()
            out: list[list[int]] = []
            for k in range(n_draw):
                h = base.copy()
                h[s0] = int(m0_list[k])
                h[s1] = int(m1_list[k])
                out.append(h)
            return out

        # 3 hidden seats (opening lead: no voids yet, fast vectorized random deal)
        cards_arr = np.asarray(self.cards, dtype=np.int32)
        n0, n1, _n2 = self.need
        s0, s1, s2 = self.hidden_seats[0], self.hidden_seats[1], self.hidden_seats[2]
        # Vectorized random permutation of 39 cards across all n_draw worlds
        keys = rng.random((n_draw, self.n_cards))
        perms = np.argsort(keys, axis=1)
        bits = (np.uint64(1) << cards_arr.astype(np.uint64))[perms]
        m0_arr = np.bitwise_or.reduce(bits[:, :n0], axis=1) if n0 > 0 else np.zeros(n_draw, dtype=np.uint64)
        m1_arr = np.bitwise_or.reduce(bits[:, n0 : n0 + n1], axis=1) if n1 > 0 else np.zeros(n_draw, dtype=np.uint64)
        m2_arr = np.bitwise_or.reduce(bits[:, n0 + n1 :], axis=1) if (self.n_cards - n0 - n1) > 0 else np.zeros(n_draw, dtype=np.uint64)
        m0_l = m0_arr.tolist()
        m1_l = m1_arr.tolist()
        m2_l = m2_arr.tolist()
        out = []
        for k in range(n_draw):
            h = base.copy()
            h[s0] = int(m0_l[k])
            h[s1] = int(m1_l[k])
            h[s2] = int(m2_l[k])
            out.append(h)
        return out
