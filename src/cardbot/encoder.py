"""Canonical Bridge state & history encoders (v1.0 585/66 and v2.0 629/78 rich raw-auction) for cardbot ONNX models.

Matches bridge-bot's C++ BridgeSuitAucEncoder / BridgeNtAucEncoder (585/66) and
encodeBridgeRichState (629/78) bit-for-bit (https://github.com/frigoow/bridge-bot,
cpp/bridge/encoder.cpp):
  - Suits (internal): 0=C, 1=D, 2=H, 3=S; strain: 0..3=suit trump, 4=NT
  - Ranks (internal): 0=2, 1=3, ..., 12=A
  - Card (internal):  suit * 13 + rank (0..51)
  - Canonical suit:   trump -> 0, plain suits -> (suit - strain) % 4; NT -> identity
  - Seats (NESW):     0=N, 1=E, 2=S, 3=W (teams: seat & 1 -> NS=0, EW=1)
"""

from __future__ import annotations

import numpy as np

K_CARDS = 52
K_STATE_DIM = 585
K_RICH_STATE_DIM = 629
K_PLY_DIM = 66
K_RICH_PLY_DIM = 78
K_RICH_MAX_AUC = 32
K_ACTION_DIM = 76
K_NT = 4
# BEN bidinfo block (3 HCP + 3x4 suit lengths) inside both the 585 and 629 state vectors
K_BIDINFO = slice(570, 585)

_STRAIN_CH = {"C": 0, "D": 1, "H": 2, "S": 3, "N": 4}
_CALL_PASS = 0
_CALL_DOUBLE = 36
_CALL_REDOUBLE = 37


def parse_ben_auction(auction: list[str] | None) -> tuple[int, list[int]]:
    """Parse BEN's auction list (with leading PAD_START) into (dealer_nesw, calls).

    Call encoding matches bridge-bot C++: 0=Pass, 1..35=(level-1)*5+strain+1, 36=X, 37=XX.
    """
    if not auction:
        return 0, []
    dealer = 0
    started = False
    calls: list[int] = []
    for raw in auction:
        tok = str(raw).strip().upper()
        if tok == "PAD_START":
            if not started:
                dealer = (dealer + 1) & 3
            continue
        if tok == "PAD_END" or not tok:
            continue
        started = True
        if tok in ("PASS", "P"):
            calls.append(_CALL_PASS)
        elif tok in ("X", "DBL"):
            calls.append(_CALL_DOUBLE)
        elif tok in ("XX", "RDBL"):
            calls.append(_CALL_REDOUBLE)
        elif len(tok) >= 2 and "1" <= tok[0] <= "7" and tok[1] in _STRAIN_CH:
            lvl = int(tok[0])
            bs = _STRAIN_CH[tok[1]]
            calls.append((lvl - 1) * 5 + bs + 1)
    return dealer, calls


def ben_card_to_cb(card52: int) -> int:
    """Convert BEN 52-card code (0=AS..12=2S, 13=AH..51=2C) to cardbot code (0=2C..51=AS)."""
    ben_suit = card52 // 13
    ben_rank = card52 % 13
    cb_suit = 3 - ben_suit
    cb_rank = 12 - ben_rank
    return cb_suit * 13 + cb_rank


def cb_card_to_ben(cb_card: int) -> int:
    """Convert cardbot code (0=2C..51=AS) to BEN 52-card code (0=AS..51=2C)."""
    cb_suit = cb_card // 13
    cb_rank = cb_card % 13
    ben_suit = 3 - cb_suit
    ben_rank = 12 - cb_rank
    return ben_suit * 13 + ben_rank


def ben_strain_to_cb(strain_i: int) -> int:
    """Convert BEN strain_i (0=NT, 1=S, 2=H, 3=D, 4=C) to cardbot strain (0=C, 1=D, 2=H, 3=S, 4=NT)."""
    return K_NT if strain_i == 0 else (4 - strain_i)


def canon_suit(cb_suit: int, cb_strain: int) -> int:
    return cb_suit if cb_strain == K_NT else ((cb_suit - cb_strain) & 3)


def canon_card(cb_card: int, cb_strain: int) -> int:
    return canon_suit(cb_card // 13, cb_strain) * 13 + (cb_card % 13)


def uncanon_suit(cs: int, cb_strain: int) -> int:
    return cs if cb_strain == K_NT else ((cs + cb_strain) & 3)


def trick_winner_idx(trick_cards: list[int], cb_strain: int) -> int:
    """Index into trick_cards (cardbot card codes) of the winning card."""
    led_s = trick_cards[0] // 13
    best_i = 0
    best_c = trick_cards[0]
    for i in range(1, len(trick_cards)):
        c = trick_cards[i]
        cs, cr = c // 13, c % 13
        bs, br = best_c // 13, best_c % 13
        if cb_strain != K_NT and cs == cb_strain:
            if bs != cb_strain or cr > br:
                best_i, best_c = i, c
        elif cs == led_s and bs == led_s and cr > br:
            best_i, best_c = i, c
    return best_i


def encode_state(
    *,
    seat: int,
    declarer: int,
    cb_strain: int,
    level: int,
    doubled: int,
    decl_vul: bool,
    own_mask: int,
    dummy_mask: int,
    decl_mask: int,
    dummy_visible: bool,
    history_records: list[tuple[int, int, int, int]],
    cur_trick_seats: list[int],
    cur_trick_cards: list[int],
    void_suits: list[int],
    tricks_ns: int,
    tricks_ew: int,
    bidinfo_seat: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Encode a Bridge position into (state[585], history[max(1, n_plies), 66], n_plies).

    history_records: list of (nesw_seat, cb_card, pos_in_trick 0..3, led_cb_suit) for all plies played.
    void_suits: 4-element list of bitmasks (bit cb_suit = seat showed void in cb_suit).
    bidinfo_seat: optional 15-float array [p_hcp(3), p_shp(3x4 in BEN S,H,D,C order)] for `seat`.
    """
    state = np.zeros(K_STATE_DIM, dtype=np.float32)
    dummy = (declarer + 2) & 3
    decider = declarer if seat == dummy else seat
    n_plies = len(history_records)

    # [0..52): observer's own hand
    m = own_mask
    while m:
        lsb = m & -m
        c = lsb.bit_length() - 1
        state[canon_card(c, cb_strain)] = 1.0
        m ^= lsb

    # [52..104): known partner hand
    # [104..156): known LHO hand
    # [156..208): known RHO hand
    def _write_known(other_seat: int, hand_mask: int) -> None:
        if not hand_mask or other_seat == seat:
            return
        rel = (other_seat - seat) & 3
        offset = 52 if rel == 2 else (104 if rel == 1 else (156 if rel == 3 else 0))
        if offset:
            mm = hand_mask
            while mm:
                lsb = mm & -mm
                c = lsb.bit_length() - 1
                state[offset + canon_card(c, cb_strain)] = 1.0
                mm ^= lsb

    vis_dummy_mask = dummy_mask if (dummy_visible or seat == dummy) else 0
    vis_decl_mask = decl_mask if (decider == declarer) else 0
    if dummy_visible or seat == dummy:
        _write_known(dummy, vis_dummy_mask)
    if decider == declarer:
        _write_known(declarer, vis_decl_mask)

    # [208..416): played cards by relative seat (4 x 52)
    played_mask = 0
    for pr_seat, pr_card, _pos, _led in history_records:
        played_mask |= 1 << pr_card
        rel = (pr_seat - seat) & 3
        state[208 + rel * 52 + canon_card(pr_card, cb_strain)] = 1.0

    # [416..468): current trick cards
    tr_n = len(cur_trick_cards)
    for c in cur_trick_cards:
        state[416 + canon_card(c, cb_strain)] = 1.0

    # [468..520): current trick winning card
    # [532..536): leader rel-seat
    # [536..540): winner rel-seat
    # [540..544): cur_trick.n one-hot
    # [544..549): led canon suit one-hot (4 = leading)
    if tr_n > 0:
        wi = trick_winner_idx(cur_trick_cards, cb_strain)
        state[468 + canon_card(cur_trick_cards[wi], cb_strain)] = 1.0
        state[532 + ((cur_trick_seats[0] - seat) & 3)] = 1.0
        state[536 + ((cur_trick_seats[wi] - seat) & 3)] = 1.0
        state[544 + canon_suit(cur_trick_cards[0] // 13, cb_strain)] = 1.0
    else:
        state[548] = 1.0
    state[540 + min(tr_n, 3)] = 1.0

    # [520..532): void suits for relative seats 1, 2, 3 (3 x 4 canon suits)
    for off in (1, 2, 3):
        s = (seat + off) & 3
        vs = void_suits[s]
        if vs:
            for su in range(4):
                if (vs >> su) & 1:
                    state[520 + (off - 1) * 4 + canon_suit(su, cb_strain)] = 1.0

    # [549..556): contract info
    decl_team = declarer & 1
    my_team = seat & 1
    state[549] = 1.0 if cb_strain == K_NT else 0.0
    state[550] = 1.0 if dummy_visible else 0.0
    state[551] = float(level - 1) / 6.0
    state[552] = 0.0 if doubled == 0 else (0.5 if doubled == 1 else 1.0)
    state[553] = 1.0 if decl_vul else 0.0
    state[554] = 1.0 if (my_team == decl_team) else 0.0
    state[555] = 1.0 if (seat == dummy) else 0.0

    # [556..560): role relative to declarer (0=decl, 1=LHO, 2=dummy, 3=RHO)
    state[556 + ((seat - declarer) & 3)] = 1.0

    # [560..566): trick progress & contract target
    target = 6 + level
    our_tr = tricks_ns if my_team == 0 else tricks_ew
    opp_tr = tricks_ew if my_team == 0 else tricks_ns
    decl_tr = tricks_ns if decl_team == 0 else tricks_ew
    def_tr = tricks_ew if decl_team == 0 else tricks_ns
    rem_tr = 13 - (n_plies // 4)
    decl_need = max(0, target - decl_tr)
    def_need = max(0, (14 - target) - def_tr)

    state[560] = float(our_tr) / 13.0
    state[561] = float(opp_tr) / 13.0
    state[562] = float(rem_tr) / 13.0
    state[563] = float(decl_need) / 13.0
    state[564] = float(def_need) / 13.0
    state[565] = 1.0 if decl_tr >= target else 0.0

    # [566..570): unseen cards remaining per canonical suit / 13.0
    known = played_mask | own_mask | vis_dummy_mask | vis_decl_mask
    unseen = ((1 << 52) - 1) & ~known
    for su in range(4):
        suit_unseen = (unseen >> (su * 13)) & 0x1FFF
        state[566 + canon_suit(su, cb_strain)] = float(suit_unseen.bit_count()) / 13.0

    # [570..585): canonicalized BEN bidinfo (3 HCP + 3x4 suit lengths)
    if bidinfo_seat is not None:
        state[570:573] = bidinfo_seat[0:3]
        for rel in range(3):
            for bs in range(4):
                our_s = 3 - bs  # BEN [S,H,D,C] -> cardbot [C,D,H,S]
                cs = canon_suit(our_s, cb_strain)
                state[573 + rel * 4 + cs] = bidinfo_seat[3 + rel * 4 + bs]

    # Play history [max(1, n_plies), 66]
    if n_plies > 0:
        history = np.zeros((n_plies, K_PLY_DIM), dtype=np.float32)
        for i, (pr_seat, pr_card, pos, led_suit) in enumerate(history_records):
            history[i, canon_card(pr_card, cb_strain)] = 1.0
            history[i, 52 + ((pr_seat - seat) & 3)] = 1.0
            history[i, 56 + pos] = 1.0
            history[i, 60 + canon_suit(led_suit, cb_strain)] = 1.0
            history[i, 64] = float(i // 4) / 12.0
            if cb_strain != K_NT and (pr_card // 13) == cb_strain:
                history[i, 65] = 1.0
    else:
        history = np.zeros((1, K_PLY_DIM), dtype=np.float32)

    return state, history, n_plies


def encode_rich_state(
    *,
    seat: int,
    declarer: int,
    cb_strain: int,
    level: int,
    doubled: int,
    decl_vul: bool,
    own_mask: int,
    dummy_mask: int,
    decl_mask: int,
    dummy_visible: bool,
    history_records: list[tuple[int, int, int, int]],
    cur_trick_seats: list[int],
    cur_trick_cards: list[int],
    void_suits: list[int],
    tricks_ns: int,
    tricks_ew: int,
    bidinfo_seat: np.ndarray | None = None,
    auction: list[str] | None = None,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Encode a Bridge position into rich (state[629], history[max(1, total_len), 78], total_len).

    Matches bridge-bot's C++ encodeBridgeRichState bit-for-bit:
      - [0..585): base canonical state + bidinfo
      - [585..629): 44 canonical raw-auction summary features
      - history: chronological [auction calls (up to 32)..., play plies...] of width 78.
    """
    base_state, base_hist, n_play = encode_state(
        seat=seat,
        declarer=declarer,
        cb_strain=cb_strain,
        level=level,
        doubled=doubled,
        decl_vul=decl_vul,
        own_mask=own_mask,
        dummy_mask=dummy_mask,
        decl_mask=decl_mask,
        dummy_visible=dummy_visible,
        history_records=history_records,
        cur_trick_seats=cur_trick_seats,
        cur_trick_cards=cur_trick_cards,
        void_suits=void_suits,
        tricks_ns=tricks_ns,
        tricks_ew=tricks_ew,
        bidinfo_seat=bidinfo_seat,
    )
    state = np.zeros(K_RICH_STATE_DIM, dtype=np.float32)
    state[:K_STATE_DIM] = base_state

    dealer, calls = parse_ben_auction(auction)
    n_calls = len(calls)

    if n_calls > 0:
        opener_rel = -1
        n_nonpass = 0
        team_bid_mask = 0
        has_preempt = False
        has_slam_try = False
        max_lvl = [0, 0, 0, 0]
        first_lvl = [0, 0, 0, 0]
        has_x = [False, False, False, False]
        has_xx = [False, False, False, False]
        prev_lvl = 0

        for ci, call in enumerate(calls):
            if call == _CALL_PASS:
                continue
            caller = (dealer + ci) & 3
            r = (caller - seat) & 3
            n_nonpass += 1
            team_bid_mask |= 1 << (caller & 1)
            if call == _CALL_DOUBLE:
                has_x[r] = True
            elif call == _CALL_REDOUBLE:
                has_xx[r] = True
            elif 1 <= call <= 35:
                lvl = (call - 1) // 5 + 1
                bs = (call - 1) % 5
                cbs = 4 if bs == K_NT else canon_suit(bs, cb_strain)
                state[585 + r * 5 + cbs] = 1.0
                if opener_rel < 0:
                    opener_rel = r
                if first_lvl[r] == 0:
                    first_lvl[r] = lvl
                if lvl > max_lvl[r]:
                    max_lvl[r] = lvl
                if (prev_lvl == 0 and lvl >= 3) or (prev_lvl > 0 and lvl - prev_lvl >= 2 and lvl >= 3):
                    has_preempt = True
                if (lvl == 4 and bs == K_NT) or lvl >= 5:
                    has_slam_try = True
                prev_lvl = lvl

        for r in range(4):
            state[605 + r * 4 + 0] = 1.0 if r == opener_rel else 0.0
            state[605 + r * 4 + 1] = float(max_lvl[r]) / 7.0
            state[605 + r * 4 + 2] = 1.0 if has_x[r] else 0.0
            state[605 + r * 4 + 3] = 1.0 if has_xx[r] else 0.0
            state[625 + r] = float(first_lvl[r]) / 7.0
        state[621] = float(min(n_nonpass, 16)) / 16.0
        state[622] = 1.0 if team_bid_mask == 3 else 0.0
        state[623] = 1.0 if has_preempt else 0.0
        state[624] = 1.0 if has_slam_try else 0.0

    auc_start = max(0, n_calls - K_RICH_MAX_AUC)
    n_auc = n_calls - auc_start
    total_len = n_auc + n_play
    if total_len > 0:
        history = np.zeros((total_len, K_RICH_PLY_DIM), dtype=np.float32)
        for i in range(n_auc):
            ci = auc_start + i
            call = calls[ci]
            caller = (dealer + ci) & 3
            history[i, 52 + ((caller - seat) & 3)] = 1.0
            history[i, 66] = 1.0  # is_bid token
            if call == _CALL_PASS:
                history[i, 75] = 1.0
            elif call == _CALL_DOUBLE:
                history[i, 76] = 1.0
            elif call == _CALL_REDOUBLE:
                history[i, 77] = 1.0
            elif 1 <= call <= 35:
                lvl = (call - 1) // 5 + 1
                bs = (call - 1) % 5
                history[i, 67 + (lvl - 1)] = 1.0
                if bs == K_NT:
                    history[i, 74] = 1.0
                else:
                    history[i, 60 + canon_suit(bs, cb_strain)] = 1.0
                    if cb_strain != K_NT and bs == cb_strain:
                        history[i, 65] = 1.0
        if n_play > 0:
            history[n_auc:, :K_PLY_DIM] = base_hist
    else:
        history = np.zeros((1, K_RICH_PLY_DIM), dtype=np.float32)

    return state, history, total_len


def encode_actions(
    *,
    seat: int,
    cb_strain: int,
    own_mask: int,
    played_mask: int,
    cur_trick_seats: list[int],
    cur_trick_cards: list[int],
    legal_cb: list[int],
) -> np.ndarray:
    """Encode legal actions [K, 76] matching C++ encodeBridgeAction bit-for-bit."""
    k_cnt = len(legal_cb)
    out = np.zeros((k_cnt, K_ACTION_DIM), dtype=np.float32)
    if k_cnt == 0:
        return out

    has_cur = len(cur_trick_cards) > 0
    if has_cur:
        led = cur_trick_cards[0] // 13
        wi = trick_winner_idx(cur_trick_cards, cb_strain)
        wc = cur_trick_cards[wi]
        wc_suit, wc_rank = wc // 13, wc % 13
        partner_win = (cur_trick_seats[wi] & 1) == (seat & 1)
    else:
        led = -1
        wc_suit = wc_rank = -1
        partner_win = False

    # Precompute suit lengths and whether the top unplayed card of each suit matches
    suit_lens = [float(((own_mask >> (su * 13)) & 0x1FFF).bit_count()) / 13.0 for su in range(4)]
    top_unplayed = []
    for su in range(4):
        unplayed = 0x1FFF & ~((played_mask >> (su * 13)) & 0x1FFF)
        top_unplayed.append((unplayed.bit_length() - 1) if unplayed else -1)

    for k, card in enumerate(legal_cb):
        su = card // 13
        rk = card % 13
        cs = canon_suit(su, cb_strain)
        cc = cs * 13 + rk
        is_trump = cb_strain != K_NT and su == cb_strain

        out[k, cc] = 1.0
        out[k, 52 + cs] = 1.0
        out[k, 56 + rk] = 1.0
        if is_trump:
            out[k, 69] = 1.0

        if has_cur:
            follows = su == led
            is_ruff = (not follows) and is_trump
            beats = (su == wc_suit and rk > wc_rank) or (is_trump and wc_suit != cb_strain)
            pwin = partner_win
        else:
            follows = True
            is_ruff = False
            beats = False
            pwin = False

        is_master = rk == top_unplayed[su]
        out[k, 70] = 1.0 if beats else 0.0
        out[k, 71] = 1.0 if is_master else 0.0
        out[k, 72] = 1.0 if follows else 0.0
        out[k, 73] = 1.0 if is_ruff else 0.0
        out[k, 74] = 1.0 if pwin else 0.0
        out[k, 75] = suit_lens[su]

    return out
