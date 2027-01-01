"""Card-play engine (native C++ v4 or pure Python + ONNX v1-v3) for BEN.

Native C++ inference source & build steps (Apache-2.0): src/cardbot/cpp/
Generic framework headers (Apache-2.0): https://github.com/frigoow/cardbot-framework

Drop-in optional card-play backend using:
  - Distilled FastPolicy MLP (suit & NT ONNX, ~1.7 MB each)
  - Play-history GRU BeliefNet (suit & NT ONNX, ~7.4 MB each)
  - Exact DP hidden-hand sampler with BeliefNet proposal sampling (bdraw + dedup)
  - BEN's own bidder & bidinfo models (works with ONNX or TF2 bidding systems)
  - BEN's own DDSolver (dds3 or bridge-solver)
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, replace
from types import SimpleNamespace
from typing import Any

import numpy as np

import binary
import deck52
import scoring
from bidding import bidding
from objects import CandidateCard, Card, CardResp

from cardbot.encoder import (
    K_BIDINFO,
    K_CARDS,
    K_NT,
    K_RICH_STATE_DIM,
    ben_card_to_cb,
    ben_strain_to_cb,
    canon_card,
    cb_card_to_ben,
    encode_actions,
    encode_rich_state,
    encode_state,
    trick_winner_idx,
)
from cardbot.sampler import HiddenSampler

_RANKS_PBN = "23456789TJQKA"
_NESW = "NESW"

# Precompute cb_card (0=2C..51=AS) -> BEN 52-card code (0=AS..51=2C)
_CB_TO_BEN52 = np.array([cb_card_to_ben(c) for c in range(K_CARDS)], dtype=np.int32)
_LUT_CACHE: dict[int, np.ndarray] = {}


def _cb_to_ben_lut(n_cards: int) -> np.ndarray:
    lut = _LUT_CACHE.get(n_cards)
    if lut is None:
        cps = n_cards // 4
        lut = np.array([(int(c52) // 13) * cps + min(int(c52) % 13, cps - 1) for c52 in _CB_TO_BEN52], dtype=np.int32)
        _LUT_CACHE[n_cards] = lut
    return lut


@dataclass
class CardbotConfig:
    fast_suit: str = "models/onnx/cardbot_v3_fast_suit.onnx"
    fast_nt: str = "models/onnx/cardbot_v3_fast_nt.onnx"
    belief_suit: str = "models/onnx/cardbot_v3_belief_suit.onnx"
    belief_nt: str = "models/onnx/cardbot_v3_belief_nt.onnx"
    worlds: int = 200
    pool: int = 6
    # Optional opening-lead (ply == 0) overrides (0 = reuse pool; 0.0 = skip 3-seat BeliefNet bdraw).
    lead_pool: int = 0
    lead_belief_temp: float = 0.0
    # Aggregate 52-card FastPolicy pip probs onto BEN's 32-card 'x' slot ("sum" or "max").
    pip_pool: str = "sum"
    auc_weight: float = 0.45
    # Weight on the opponents' bids in the auction likelihood (None: same as auc_weight).
    # Lower it when the opponents play a system BEN's opponent model does not know.
    auc_weight_opponents: float | None = None
    # Mask BEN's bidinfo features: "off", "belief" (BeliefNet only) or "all" (BeliefNet and FastPolicy).
    # The v2.0 BeliefNet was trained with the block zeroed 15% of the time; v1.0 BeliefNet and FastPolicy were not.
    mask_bidinfo: str = "off"
    belief_weight: float = 0.25
    # Weight on how well each world fits the cards already played, scored by BEN's own card play
    # models (the caller's play_check): play_weight * log(max(score, play_floor)). 0 turns it off.
    play_weight: float = 0.5
    play_floor: float = 1e-3
    # Weight on how well each world's LHO hand fits the actual opening lead (via BEN's lead NN):
    # lead_weight * log(max(score, lead_floor)). 0 turns it off.
    lead_weight: float = 0.0
    lead_floor: float = 1e-3
    # Soft 4th-hand logical inference: downweight unplayed higher cards a hidden 4th-hand player
    # failed to play when following suit and losing the trick to opponents.
    fourth_hand_logic: bool = False
    suit_belief_temp: float = 2.0
    nt_belief_temp: float = 1.0
    policy_blend: float = 0.04
    overrule_z: float = -1.0
    overrule_margin: float = 0.05
    ort_threads: int = 1
    # Native C++ v4/v5 backend options (all default to off / backward-compatible for ONNX v1-v3).
    # Automatically uses the native C++ library (bin/cardbot/<plat>-<arch>/) when .bin models are configured.
    native_threads: int = 4
    stratified_resample: bool = False
    play_lik_weight: float = 0.0
    play_lik_temp: float = 0.55
    play_lik_floor: float = 1e-3
    play_lik_pre_mult: int = 2
    lead_lik_weight: float = 0.0
    lead_lik_temp: float = 0.0
    lead_carding_weight: float = 0.0
    posterior_temp: float = 1.0
    weighted_rr: bool = False
    q_blend: float = 0.0
    def_q_blend: float = -1.0
    nt_q_blend: float = -1.0
    nt_def_q_blend: float = -1.0
    lead_q_blend: float = -1.0
    q_blend_cap: float = 0.0
    q_taper_trick: int = 9
    lead_val_q_blend: float = 0.0
    lead_val_worlds: int = 64
    use_ben_lead_suit_adjust: bool = True
    ns_sys_id: int = 0
    ew_sys_id: int = 0
    # Optional native C++ BRB5/BRB6 auction reader (replaces BEN's Python bidder loop during play sampling).
    # Supports '@sys' view suffixes (e.g. "models/cardbot/cardbot_v4_auc.bin@gibbbo" or "@21gf").
    auc_model: str = ""
    auc_opp_model: str = ""
    auc_lik_temp: float = 2.0
    use_native_bidinfo: bool = True

    @classmethod
    def from_configparser(cls, conf: Any, *, default_play_weight: float = 0.5) -> CardbotConfig:
        """Build CardbotConfig from BEN's ConfigParser [cardbot] section with backward-compatible defaults."""
        return cls(
            fast_suit=conf.get("cardbot", "fast_suit", fallback="models/onnx/cardbot_v3_fast_suit.onnx"),
            fast_nt=conf.get("cardbot", "fast_nt", fallback="models/onnx/cardbot_v3_fast_nt.onnx"),
            belief_suit=conf.get("cardbot", "belief_suit", fallback="models/onnx/cardbot_v3_belief_suit.onnx"),
            belief_nt=conf.get("cardbot", "belief_nt", fallback="models/onnx/cardbot_v3_belief_nt.onnx"),
            worlds=conf.getint("cardbot", "worlds", fallback=200),
            pool=conf.getint("cardbot", "pool", fallback=6),
            lead_pool=conf.getint("cardbot", "lead_pool", fallback=0),
            lead_belief_temp=conf.getfloat("cardbot", "lead_belief_temp", fallback=0.0),
            pip_pool=conf.get("cardbot", "pip_pool", fallback="sum").strip(),
            auc_weight=conf.getfloat("cardbot", "auc_weight", fallback=0.45),
            auc_weight_opponents=(
                conf.getfloat("cardbot", "auc_weight_opponents")
                if conf.has_option("cardbot", "auc_weight_opponents")
                else None
            ),
            mask_bidinfo=conf.get("cardbot", "mask_bidinfo", fallback="off"),
            belief_weight=conf.getfloat("cardbot", "belief_weight", fallback=0.25),
            play_weight=conf.getfloat("cardbot", "play_weight", fallback=default_play_weight),
            play_floor=conf.getfloat("cardbot", "play_floor", fallback=1e-3),
            fourth_hand_logic=conf.getboolean("cardbot", "fourth_hand_logic", fallback=False),
            lead_weight=conf.getfloat("cardbot", "lead_weight", fallback=0.0),
            lead_floor=conf.getfloat("cardbot", "lead_floor", fallback=1e-3),
            suit_belief_temp=conf.getfloat("cardbot", "suit_belief_temp", fallback=2.0),
            nt_belief_temp=conf.getfloat("cardbot", "nt_belief_temp", fallback=1.0),
            policy_blend=conf.getfloat("cardbot", "policy_blend", fallback=0.04),
            overrule_z=conf.getfloat("cardbot", "overrule_z", fallback=-1.0),
            overrule_margin=conf.getfloat("cardbot", "overrule_margin", fallback=0.05),
            ort_threads=conf.getint("cardbot", "ort_threads", fallback=1),
            native_threads=conf.getint("cardbot", "native_threads", fallback=4),
            stratified_resample=conf.getboolean("cardbot", "stratified_resample", fallback=False),
            play_lik_weight=conf.getfloat("cardbot", "play_lik_weight", fallback=0.0),
            play_lik_temp=conf.getfloat("cardbot", "play_lik_temp", fallback=0.55),
            play_lik_floor=conf.getfloat("cardbot", "play_lik_floor", fallback=1e-3),
            play_lik_pre_mult=conf.getint("cardbot", "play_lik_pre_mult", fallback=2),
            lead_lik_weight=conf.getfloat("cardbot", "lead_lik_weight", fallback=0.0),
            lead_lik_temp=conf.getfloat("cardbot", "lead_lik_temp", fallback=0.0),
            lead_carding_weight=conf.getfloat("cardbot", "lead_carding_weight", fallback=0.0),
            posterior_temp=conf.getfloat("cardbot", "posterior_temp", fallback=1.0),
            weighted_rr=conf.getboolean("cardbot", "weighted_rr", fallback=False),
            q_blend=conf.getfloat("cardbot", "q_blend", fallback=0.0),
            def_q_blend=conf.getfloat("cardbot", "def_q_blend", fallback=-1.0),
            nt_q_blend=conf.getfloat("cardbot", "nt_q_blend", fallback=-1.0),
            nt_def_q_blend=conf.getfloat("cardbot", "nt_def_q_blend", fallback=-1.0),
            lead_q_blend=conf.getfloat("cardbot", "lead_q_blend", fallback=-1.0),
            q_blend_cap=conf.getfloat("cardbot", "q_blend_cap", fallback=0.0),
            q_taper_trick=conf.getint("cardbot", "q_taper_trick", fallback=9),
            lead_val_q_blend=conf.getfloat("cardbot", "lead_val_q_blend", fallback=0.0),
            lead_val_worlds=conf.getint("cardbot", "lead_val_worlds", fallback=64),
            use_ben_lead_suit_adjust=conf.getboolean("cardbot", "use_ben_lead_suit_adjust", fallback=True),
            ns_sys_id=conf.getint("cardbot", "ns_sys_id", fallback=0),
            ew_sys_id=conf.getint("cardbot", "ew_sys_id", fallback=0),
            auc_model=conf.get("cardbot", "auc_model", fallback="").strip(),
            auc_opp_model=conf.get("cardbot", "auc_opp_model", fallback="").strip(),
            auc_lik_temp=conf.getfloat("cardbot", "auc_lik_temp", fallback=2.0),
            use_native_bidinfo=conf.getboolean("cardbot", "use_native_bidinfo", fallback=True),
        )


def _mask_to_pbn(mask: int) -> str:
    """Format a 52-bit cardbot hand mask as PBN 'S.H.D.C' (high to low)."""
    suits = []
    for cb_suit in (3, 2, 1, 0):  # S, H, D, C
        bits = (mask >> (cb_suit * 13)) & 0x1FFF
        if not bits:
            suits.append("")
            continue
        chars = []
        for r in range(12, -1, -1):
            if (bits >> r) & 1:
                chars.append(_RANKS_PBN[r])
        suits.append("".join(chars))
    return ".".join(suits)


def _masks_to_ben_hands(masks: list[int], n_cards_bidding: int) -> np.ndarray:
    """Convert a list of 52-bit cardbot hand masks into BEN [N, n_cards_bidding] float32 hands."""
    n = len(masks)
    out = np.zeros((n, n_cards_bidding), dtype=np.float32)
    lut = _cb_to_ben_lut(n_cards_bidding)
    for i, m in enumerate(masks):
        mm = int(m)
        while mm:
            lsb = mm & -mm
            c = lsb.bit_length() - 1
            out[i, lut[c]] += 1.0
            mm ^= lsb
    return out


def _ben_hand52_to_mask(hand52: np.ndarray) -> int:
    """Convert BEN 52-element binary hand vector to a 52-bit cardbot mask."""
    flat = np.asarray(hand52).reshape(52)
    mask = 0
    for c52 in np.flatnonzero(flat > 0):
        mask |= 1 << ben_card_to_cb(int(c52))
    return mask


def _parse_contract_meta(contract: str) -> tuple[int, int, int, int, int]:
    """Return (level, ben_strain_i, cb_strain, doubled, declarer_nesw)."""
    level = int(contract[0])
    ben_strain_i = bidding.get_strain_i(contract)
    cb_strain = ben_strain_to_cb(ben_strain_i)
    doubled = 2 if "XX" in contract else (1 if "X" in contract else 0)
    declarer_nesw = _NESW.index(contract[-1])
    return level, ben_strain_i, cb_strain, doubled, declarer_nesw


def _reconstruct_play(
    *,
    declarer_nesw: int,
    cb_strain: int,
    tricks52: list[list[int]],
    current_trick52: list[int],
) -> tuple[list[tuple[int, int, int, int]], list[int], list[int], list[int], list[int], int, int, int]:
    """Reconstruct exact cardbot play history, voids, played masks, and trick counts from BEN tricks52."""
    history: list[tuple[int, int, int, int]] = []
    void_suits = [0, 0, 0, 0]
    played_by_seat = [0, 0, 0, 0]
    tricks_ns = 0
    tricks_ew = 0

    leader = (declarer_nesw + 1) & 3  # LHO always leads trick 0
    for tr52 in tricks52:
        cb_cards = [ben_card_to_cb(int(c)) for c in tr52]
        led_suit = cb_cards[0] // 13
        for pos, cb_c in enumerate(cb_cards):
            s = (leader + pos) & 3
            history.append((s, cb_c, pos, led_suit))
            played_by_seat[s] |= 1 << cb_c
            if pos > 0 and (cb_c // 13) != led_suit:
                void_suits[s] |= 1 << led_suit
        wi = trick_winner_idx(cb_cards, cb_strain)
        winner = (leader + wi) & 3
        if (winner & 1) == 0:
            tricks_ns += 1
        else:
            tricks_ew += 1
        leader = winner

    cur_seats: list[int] = []
    cur_cards: list[int] = []
    if current_trick52:
        cb_cur = [ben_card_to_cb(int(c)) for c in current_trick52]
        led_suit = cb_cur[0] // 13
        for pos, cb_c in enumerate(cb_cur):
            s = (leader + pos) & 3
            history.append((s, cb_c, pos, led_suit))
            played_by_seat[s] |= 1 << cb_c
            cur_seats.append(s)
            cur_cards.append(cb_c)
            if pos > 0 and (cb_c // 13) != led_suit:
                void_suits[s] |= 1 << led_suit

    return history, cur_seats, cur_cards, void_suits, played_by_seat, tricks_ns, tricks_ew, leader


def _resolve_model_path(path: str, base_path: str) -> str:
    if os.path.isabs(path) and os.path.exists(path):
        return path
    cand = os.path.join(base_path, path)
    if os.path.exists(cand):
        return cand
    if os.path.exists(path):
        return path
    return cand


def _resolve_model_path_with_tag(spec: str, base_path: str) -> tuple[str, str]:
    """Resolve a model path that may carry a trailing '@sys' tag (e.g. 'cardbot_v4_auc.bin@gibbbo').

    Returns (full_spec_with_tag, resolved_file_path_without_tag).
    """
    raw = spec.strip()
    at_idx = raw.rfind("@")
    sep_idx = max(raw.rfind("/"), raw.rfind("\\"))
    if at_idx > sep_idx and at_idx >= 0:
        file_part = raw[:at_idx]
        tag_part = raw[at_idx:]
    else:
        file_part = raw
        tag_part = ""
    resolved = _resolve_model_path(file_part, base_path)
    return f"{resolved}{tag_part}", resolved


class CardbotEngine:
    """Self-contained pure Python + ONNX card-play engine backed by BEN's bidder & DDS."""

    def __init__(self, cfg: CardbotConfig, base_path: str = ".") -> None:
        if cfg.mask_bidinfo not in ("off", "belief", "all"):
            raise ValueError(f"[cardbot] mask_bidinfo must be off, belief or all, got '{cfg.mask_bidinfo}'")
        if cfg.pip_pool not in ("sum", "max"):
            raise ValueError(f"[cardbot] pip_pool must be sum or max, got '{cfg.pip_pool}'")
        self.cfg = cfg
        self.base_path = base_path
        # Small LRU-style cache for bidinfo (keyed by (auction, vuln, seat, own_mask))
        self._bidinfo_cache: dict[tuple, np.ndarray] = {}
        self._native: Any = None
        self._has_native_auc: bool = False

        use_native = (
            cfg.fast_suit.lower().endswith(".bin")
            or cfg.fast_nt.lower().endswith(".bin")
            or cfg.belief_suit.lower().endswith(".bin")
            or cfg.belief_nt.lower().endswith(".bin")
        )
        if use_native:
            from cardbot.native import NativeCardbotBackend

            def _req(rel_path: str) -> str:
                full = _resolve_model_path(rel_path, base_path)
                if not os.path.exists(full):
                    raise FileNotFoundError(
                        f"Cardbot native model not found: {full}\n"
                        "Check the [cardbot] .bin paths in the config (e.g. models/cardbot/cardbot_v4_*.bin)."
                    )
                return full

            def _req_tagged(spec: str) -> str:
                full_spec, file_path = _resolve_model_path_with_tag(spec, base_path)
                if not os.path.exists(file_path):
                    raise FileNotFoundError(
                        f"Cardbot native auction model not found: {file_path}\n"
                        "Check [cardbot] auc_model / auc_opp_model in the config."
                    )
                return full_spec

            try:
                self._native = NativeCardbotBackend(
                    suit_q_path=_req(cfg.fast_suit),
                    nt_q_path=_req(cfg.fast_nt),
                    suit_belief_path=_req(cfg.belief_suit) if cfg.belief_suit else None,
                    nt_belief_path=_req(cfg.belief_nt) if cfg.belief_nt else None,
                    threads=max(1, int(cfg.native_threads)),
                    base_path=base_path,
                )
                if cfg.auc_model or cfg.auc_opp_model:
                    par_spec = _req_tagged(cfg.auc_model) if cfg.auc_model else None
                    opp_spec = _req_tagged(cfg.auc_opp_model) if cfg.auc_opp_model else None
                    self._native.load_auc(par_spec, opp_spec)
                    self._has_native_auc = True
                return
            except (FileNotFoundError, OSError, RuntimeError) as exc:
                v3_paths = (
                    "models/onnx/cardbot_v3_fast_suit.onnx",
                    "models/onnx/cardbot_v3_fast_nt.onnx",
                    "models/onnx/cardbot_v3_belief_suit.onnx",
                    "models/onnx/cardbot_v3_belief_nt.onnx",
                )
                if all(os.path.exists(_resolve_model_path(p, base_path)) for p in v3_paths):
                    sys.stderr.write(
                        f"Warning: cardbot v4 native backend unavailable ({exc}); falling back to ONNX v3.\n"
                    )
                    self._native = None
                    self._has_native_auc = False
                    cfg = replace(
                        cfg,
                        fast_suit=v3_paths[0],
                        fast_nt=v3_paths[1],
                        belief_suit=v3_paths[2],
                        belief_nt=v3_paths[3],
                        play_weight=cfg.play_weight if cfg.play_weight > 0.0 else 0.5,
                        play_lik_weight=0.0,
                        lead_lik_weight=0.0,
                        lead_carding_weight=0.0,
                        stratified_resample=False,
                        suit_belief_temp=2.0,
                        nt_belief_temp=1.0,
                        weighted_rr=False,
                        q_blend=0.0,
                        def_q_blend=0.0,
                        nt_q_blend=0.0,
                        nt_def_q_blend=0.0,
                        lead_q_blend=0.0,
                        lead_val_q_blend=0.0,
                        use_ben_lead_suit_adjust=True,
                        auc_model="",
                        auc_opp_model="",
                    )
                    self.cfg = cfg
                else:
                    raise

        import onnxruntime as ort

        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = max(1, int(cfg.ort_threads))
        sess_opts.inter_op_num_threads = 1

        def _load(rel_path: str) -> Any:
            full = _resolve_model_path(rel_path, base_path)
            if not os.path.exists(full):
                raise FileNotFoundError(
                    f"Cardbot ONNX model not found: {full}\n"
                    "The cardbot models ship in models/onnx/ as cardbot_v3_*.onnx (v3.0), cardbot_v2_*.onnx (v2.0) and cardbot_*.onnx (v1.0); check the [cardbot] paths in the config"
                )
            return ort.InferenceSession(full, sess_options=sess_opts, providers=["CPUExecutionProvider"])

        self.fast_suit = _load(cfg.fast_suit)
        self.fast_nt = _load(cfg.fast_nt)
        self.belief_suit = _load(cfg.belief_suit)
        self.belief_nt = _load(cfg.belief_nt)

        self._fast_suit_in = self.fast_suit.get_inputs()[0].name
        self._fast_nt_in = self.fast_nt.get_inputs()[0].name
        self._fast_suit_dim = int(self.fast_suit.get_inputs()[0].shape[1])
        self._fast_nt_dim = int(self.fast_nt.get_inputs()[0].shape[1])
        self._fast_suit_seq = len(self.fast_suit.get_inputs()) >= 3
        self._fast_nt_seq = len(self.fast_nt.get_inputs()) >= 3
        self._fast_suit_qgru = len(self.fast_suit.get_inputs()) >= 4
        self._fast_nt_qgru = len(self.fast_nt.get_inputs()) >= 4
        self._fast_suit_dual = len(self.fast_suit.get_outputs()) >= 2
        self._fast_nt_dual = len(self.fast_nt.get_outputs()) >= 2
        self._belief_suit_dim = int(self.belief_suit.get_inputs()[0].shape[1])
        self._belief_nt_dim = int(self.belief_nt.get_inputs()[0].shape[1])

    def _run_fast(
        self,
        state: np.ndarray,
        history: np.ndarray,
        n_plies: int,
        cb_strain: int,
        matchpoint: bool = False,
        actions: np.ndarray | None = None,
    ) -> np.ndarray:
        if cb_strain == K_NT:
            sess, in_name = self.fast_nt, self._fast_nt_in
            is_seq, is_qgru, is_dual = self._fast_nt_seq, self._fast_nt_qgru, self._fast_nt_dual
        else:
            sess, in_name = self.fast_suit, self._fast_suit_in
            is_seq, is_qgru, is_dual = self._fast_suit_seq, self._fast_suit_qgru, self._fast_suit_dual
        if is_qgru:
            assert actions is not None
            outs = sess.run(
                None,
                {
                    "state": state[None, :],
                    "history": history[None, :, :],
                    "has_hist": np.array([[1.0 if n_plies > 0 else 0.0]], dtype=np.float32),
                    "actions": actions[None, :, :],
                },
            )
        elif is_seq:
            outs = sess.run(
                None,
                {
                    "state": state[None, :],
                    "history": history[None, :, :],
                    "has_hist": np.array([[1.0 if n_plies > 0 else 0.0]], dtype=np.float32),
                },
            )
        else:
            outs = sess.run(None, {in_name: state[None, :]})
        if is_dual and matchpoint:
            return outs[1][0]
        return outs[0][0]

    def _run_belief_probs(
        self,
        state: np.ndarray,
        history: np.ndarray,
        n_plies: int,
        marg_canon: np.ndarray,
        cb_strain: int,
        temp_override: float | None = None,
    ) -> np.ndarray:
        """Return calibrated per-card hidden-seat probabilities [52, 3] in canonical card order."""
        sess = self.belief_nt if cb_strain == K_NT else self.belief_suit
        temp = (
            float(temp_override)
            if temp_override is not None
            else (self.cfg.nt_belief_temp if cb_strain == K_NT else self.cfg.suit_belief_temp)
        )
        has_hist = np.array([[1.0 if n_plies > 0 else 0.0]], dtype=np.float32)
        delta = sess.run(
            None,
            {
                "state": state[None, :],
                "history": history[None, :, :],
                "has_hist": has_hist,
                "marginals": marg_canon[None, :, :],
            },
        )[0][0]

        logits = np.log(np.maximum(marg_canon, 1e-6)) + delta
        scaled = logits / max(float(temp), 1e-4)
        mask = marg_canon > 0.0
        scaled_m = np.where(mask, scaled, -1e30)
        mx = scaled_m.max(axis=-1, keepdims=True)
        ex = np.where(mask, np.exp(np.clip(scaled_m - mx, -40.0, 0.0)), 0.0)
        ex_sum = ex.sum(axis=-1, keepdims=True)
        return np.where(ex_sum > 0.0, ex / np.maximum(ex_sum, 1e-30), 0.0)

    def _get_bidinfo(
        self,
        *,
        auction: list[str],
        vuln: list[bool],
        seat_nesw: int,
        initial_own_mask: int,
        models: Any,
    ) -> np.ndarray | None:
        """Compute (and cache) the 15-float BEN bidinfo vector [p_hcp(3), p_shp(12)] for `seat_nesw`."""
        if models.binfo_model is None or not auction:
            return None
        key = (id(models.binfo_model), tuple(auction), tuple(bool(v) for v in vuln), seat_nesw, initial_own_mask)
        cached = self._bidinfo_cache.get(key)
        if cached is not None:
            return cached
        n_steps = binary.calculate_step_bidding_info(auction)
        if n_steps <= 0:
            return None
        hand_b = _masks_to_ben_hands([initial_own_mask], models.n_cards_bidding)
        A = binary.get_auction_binary_sampling(n_steps, auction, seat_nesw, hand_b, vuln, models, models.n_cards_bidding)
        p_hcp, p_shp = models.binfo_model.pred_fun(A)
        hcp = np.asarray(p_hcp, dtype=np.float32).reshape(-1, n_steps, 3)[0, -1, :]
        shp = np.asarray(p_shp, dtype=np.float32).reshape(-1, n_steps, 12)[0, -1, :]
        out = np.concatenate([hcp, shp], axis=0).astype(np.float32)
        if len(self._bidinfo_cache) > 512:
            self._bidinfo_cache.clear()
        self._bidinfo_cache[key] = out
        return out

    def _get_bidinfo_batch(
        self,
        *,
        auction: list[str],
        vuln: list[bool],
        seat_nesw: int,
        init_masks: list[int],
        models: Any,
        sampler: Any = None,
    ) -> np.ndarray | None:
        """Compute batched [N, 15] BEN bidinfo vectors [p_hcp(3), p_shp(12)] for `seat_nesw`."""
        if models.binfo_model is None or not auction or not init_masks:
            return None
        n_steps = binary.calculate_step_bidding_info(auction)
        if n_steps <= 0:
            return None
        hands_b = _masks_to_ben_hands(init_masks, models.n_cards_bidding)

        def _eval_batch(hands_arr: np.ndarray) -> np.ndarray:
            A = binary.get_auction_binary_sampling(
                n_steps, auction, seat_nesw, hands_arr, vuln, models, models.n_cards_bidding
            )
            p_hcp, p_shp = models.binfo_model.pred_fun(A)
            n = hands_arr.shape[0]
            hcp = np.asarray(p_hcp, dtype=np.float32).reshape(n, n_steps, 3)[:, -1, :]
            shp = np.asarray(p_shp, dtype=np.float32).reshape(n, n_steps, 12)[:, -1, :]
            return np.ascontiguousarray(np.concatenate([hcp, shp], axis=1), dtype=np.float32)

        if sampler is not None and hasattr(sampler, "cached_rows"):
            ctx = ("cardbot_binfo", id(models.binfo_model), seat_nesw, tuple(auction), tuple(bool(v) for v in vuln))
            out = sampler.cached_rows(ctx, hands_b, _eval_batch)
            return np.ascontiguousarray(out, dtype=np.float32)
        return _eval_batch(hands_b)

    def _evaluate_native(
        self,
        *,
        seat_nesw: int,
        contract: str,
        is_decl_vuln: bool,
        vuln: list[bool],
        auction: list[str],
        own_mask: int,
        dummy_mask: int,
        decl_mask: int,
        dummy_visible: bool,
        tricks52: list[list[int]],
        current_trick52: list[int],
        models: Any,
        sampler: Any,
        dds: Any,
        rng: np.random.Generator,
        play_check: Any = None,
    ) -> SimpleNamespace:
        """Native C++ v4/v5 evaluation path (DualQV5Seq + BV5B v2 + optional BRB5/BRB6 auc + SIR + play_lik + WRR + Q-blend + lvqb)."""
        from cardbot.native import (
            CbFullSelectConfig,
            CbSampleConfig,
            CbScoreConfig,
            CbSelectConfig,
            NativeCardbotBackend,
        )

        level, ben_strain_i, cb_strain, doubled, declarer_nesw = _parse_contract_meta(contract)
        dummy_nesw = (declarer_nesw + 2) & 3

        if current_trick52:
            led_cb_suit = ben_card_to_cb(int(current_trick52[0])) // 13
            suit_bits = own_mask & (0x1FFF << (led_cb_suit * 13))
            legal_mask = suit_bits if suit_bits else own_mask
        else:
            legal_mask = own_mask

        legal_cb_quick: list[int] = []
        mm = legal_mask
        while mm:
            lsb = mm & -mm
            legal_cb_quick.append(lsb.bit_length() - 1)
            mm ^= lsb
        if len(legal_cb_quick) == 1:
            c52 = cb_card_to_ben(legal_cb_quick[0])
            return SimpleNamespace(fallback=self._fallback_resp(c52, 1.0, "Cardbot singleton", 1.0), dd_solved=None)

        history, _cur_seats, _cur_cards, _void_suits, played_by_seat, tricks_ns, tricks_ew, leader_nesw = _reconstruct_play(
            declarer_nesw=declarer_nesw,
            cb_strain=cb_strain,
            tricks52=tricks52,
            current_trick52=current_trick52,
        )
        n_plies = len(history)
        play_cards_cb = [rec[1] for rec in history]
        is_mp = bool(getattr(models, "matchpoint", False))

        # 1-shot C++ pipeline when native BRB5/BRB6 auction reader is loaded and BEN's Python
        # lead_weight/play_weight checks are not needed for this ply.
        use_fast_1shot = bool(self._has_native_auc) and (
            n_plies == 0 or (self.cfg.play_weight <= 0.0 and self.cfg.lead_weight <= 0.0)
        )

        initial_own_mask = own_mask | played_by_seat[seat_nesw]
        if use_fast_1shot and self.cfg.use_native_bidinfo:
            bidinfo_seat = None
        else:
            bidinfo_seat = self._get_bidinfo(
                auction=auction,
                vuln=vuln,
                seat_nesw=seat_nesw,
                initial_own_mask=initial_own_mask,
                models=models,
            )

        pos = NativeCardbotBackend.build_position(
            seat_nesw=seat_nesw,
            declarer_nesw=declarer_nesw,
            cb_strain=cb_strain,
            level=level,
            doubled=doubled,
            vuln=vuln,
            auction=auction,
            play_cards_cb=play_cards_cb,
            own_mask=own_mask,
            dummy_mask=dummy_mask if (dummy_visible or seat_nesw == dummy_nesw) else 0,
            decl_mask=decl_mask if (seat_nesw == declarer_nesw or seat_nesw == dummy_nesw) else 0,
            dummy_visible=dummy_visible,
            bidinfo_seat=bidinfo_seat,
            matchpoint=is_mp,
            ns_sys_id=self.cfg.ns_sys_id,
            ew_sys_id=self.cfg.ew_sys_id,
        )

        w_cnt = max(1, int(self.cfg.worlds))
        pool = max(1, int(self.cfg.pool))
        eff_pool = max(1, int(self.cfg.lead_pool)) if (n_plies == 0 and int(self.cfg.lead_pool) > 0) else pool
        do_native_pl = (n_plies >= 1) and (
            self.cfg.play_lik_weight > 0.0 or self.cfg.lead_lik_weight > 0.0 or self.cfg.lead_carding_weight > 0.0
        )
        mask_mode = 0 if self.cfg.mask_bidinfo == "off" else (1 if self.cfg.mask_bidinfo == "belief" else 2)
        seed_sample = int(rng.integers(1, (1 << 63) - 1))
        seed_select = int(rng.integers(1, (1 << 63) - 1))

        native_dummy_bi: np.ndarray | None = None
        if use_fast_1shot:
            w_opp = -1.0 if self.cfg.auc_weight_opponents is None else float(self.cfg.auc_weight_opponents)
            do_auc = bool(auction) and (self.cfg.auc_weight > 0.0 or w_opp > 0.0)
            n_draw = w_cnt * eff_pool if (do_auc or do_native_pl) else w_cnt
            lv_cap = max(1, int(self.cfg.lead_val_worlds)) if (n_plies == 0 and self.cfg.lead_val_q_blend > 0.0) else 0
            full_cfg = CbFullSelectConfig(
                n_draw=n_draw,
                late_enum_cap=0,
                mask_bidinfo=mask_mode,
                use_native_bidinfo=1 if self.cfg.use_native_bidinfo else 0,
                fourth_hand_logic=1 if self.cfg.fourth_hand_logic else 0,
                suit_belief_temp=float(self.cfg.suit_belief_temp),
                nt_belief_temp=float(self.cfg.nt_belief_temp),
                lead_belief_temp=float(self.cfg.lead_belief_temp),
                belief_weight=float(self.cfg.belief_weight),
                lead_carding_weight=float(self.cfg.lead_carding_weight),
                auc_lik_weight=float(self.cfg.auc_weight),
                auc_weight_opponents=w_opp,
                auc_lik_temp=float(self.cfg.auc_lik_temp),
                target_worlds=w_cnt,
                stratified_resample=1 if self.cfg.stratified_resample else 0,
                play_lik_pre_mult=max(1, int(self.cfg.play_lik_pre_mult)),
                play_lik_weight=float(self.cfg.play_lik_weight),
                play_lik_temp=float(self.cfg.play_lik_temp),
                play_lik_floor=float(self.cfg.play_lik_floor),
                lead_lik_weight=float(self.cfg.lead_lik_weight),
                lead_lik_temp=float(self.cfg.lead_lik_temp),
                posterior_temp=float(self.cfg.posterior_temp),
                threads=max(1, int(self.cfg.native_threads)),
                seed_sample=seed_sample,
                seed_select=seed_select,
            )
            sel_hands, wts, auc_top, native_dummy_bi, meta, _ess = self._native.sample_and_select(
                pos, full_cfg, max_dummy_bi=lv_cap
            )
            nl = int(meta.n_legal)
            legal_cb = [int(meta.legal_cb[i]) for i in range(nl)]
            root_q = np.array([float(meta.root_q[i]) for i in range(nl)], dtype=np.float64)
            fast_probs = np.array([float(meta.fast_probs[i]) for i in range(nl)], dtype=np.float64)
            prior_i = int(meta.prior_idx)
            hidden_seats = [int(meta.hidden_seats[k]) for k in range(int(meta.n_hidden))]
            enumerated = bool(meta.enumerated)
            nw = int(sel_hands.shape[0])
            if nw == 0:
                c52 = cb_card_to_ben(legal_cb[prior_i])
                return SimpleNamespace(
                    fallback=self._fallback_resp(c52, float(fast_probs[prior_i]), "Cardbot FastPolicy", 0.0),
                    dd_solved=None,
                )
            worlds = sel_hands.tolist()
        else:
            do_auc = bool(auction) and (models.bidder_model is not None)
            n_draw = w_cnt * eff_pool if (do_auc or do_native_pl) else w_cnt

            sample_cfg = CbSampleConfig(
                n_draw=n_draw,
                late_enum_cap=0,
                mask_bidinfo=mask_mode,
                fourth_hand_logic=1 if self.cfg.fourth_hand_logic else 0,
                suit_belief_temp=float(self.cfg.suit_belief_temp),
                nt_belief_temp=float(self.cfg.nt_belief_temp),
                lead_belief_temp=float(self.cfg.lead_belief_temp),
                belief_weight=float(self.cfg.belief_weight),
                lead_carding_weight=float(self.cfg.lead_carding_weight),
                seed=seed_sample,
            )
            cand_hands, base_ll, meta = self._native.sample_candidates(pos, sample_cfg)

            nl = int(meta.n_legal)
            legal_cb = [int(meta.legal_cb[i]) for i in range(nl)]
            root_q = np.array([float(meta.root_q[i]) for i in range(nl)], dtype=np.float64)
            fast_probs = np.array([float(meta.fast_probs[i]) for i in range(nl)], dtype=np.float64)
            prior_i = int(meta.prior_idx)
            hidden_seats = [int(meta.hidden_seats[k]) for k in range(int(meta.n_hidden))]
            enumerated = bool(meta.enumerated)
            nc = int(meta.n_cands)

            if nc == 0:
                c52 = cb_card_to_ben(legal_cb[prior_i])
                return SimpleNamespace(
                    fallback=self._fallback_resp(c52, float(fast_probs[prior_i]), "Cardbot FastPolicy", 0.0),
                    dd_solved=None,
                )

            cand_list = cand_hands.tolist()

            # 2. Auction log-likelihood via BEN's bidder model (supports every BEN bidding system)
            if do_auc:
                ll_partner, ll_opp = self._score_worlds_auction(
                    worlds=cand_list,
                    hidden_seats=hidden_seats,
                    played_by_seat=played_by_seat,
                    observer_nesw=seat_nesw,
                    auction=auction,
                    vuln=vuln,
                    models=models,
                    sampler=sampler,
                )
                auc_ll = ll_partner + ll_opp
                ll_tot = base_ll + self._weigh_auction_ll(self.cfg, ll_partner, ll_opp)
            else:
                auc_ll = np.zeros(nc, dtype=np.float64)
                ll_tot = base_ll.copy()

            # Optional BEN opening-lead NN check (when lead_weight > 0)
            lho_nesw = (declarer_nesw + 1) & 3
            if self.cfg.lead_weight > 0.0 and n_plies >= 1 and lho_nesw in hidden_seats and history[0][0] == lho_nesw:
                lead_scores = self._score_worlds_opening_lead(
                    worlds=cand_list,
                    lho_nesw=lho_nesw,
                    played_by_seat=played_by_seat,
                    opening_lead_cb=history[0][1],
                    cb_strain=cb_strain,
                    auction=auction,
                    vuln=vuln,
                    models=models,
                    sampler=sampler,
                )
                if lead_scores is not None:
                    ll_tot = ll_tot + self.cfg.lead_weight * np.log(np.maximum(lead_scores, self.cfg.lead_floor))

            # Optional BEN play_check (disabled when play_weight == 0 in favor of native C++ play_lik)
            if play_check is not None and self.cfg.play_weight > 0.0 and n_plies > 0:
                play_scores = np.asarray(play_check(cand_list), dtype=np.float64)
                ll_tot = ll_tot + self.cfg.play_weight * np.log(np.maximum(play_scores, self.cfg.play_floor))

            # 3. Native C++ Stage-1 pre-trim + cached per-world hidden_bidinfo + batched DualQV5Seq play_lik + Stage-2 :sir
            post_t = max(0.05, float(self.cfg.posterior_temp))
            pre_mult = max(1, int(self.cfg.play_lik_pre_mult))
            score_pl_now = (n_plies >= 2 and self.cfg.play_lik_weight > 0.0) or (
                n_plies >= 1 and self.cfg.lead_lik_weight > 0.0
            )
            scored_hseats: list[int] = []
            if score_pl_now and models.binfo_model is not None and auction and mask_mode < 2:
                for hs in hidden_seats:
                    if any(
                        (p >= 1 and self.cfg.play_lik_weight > 0.0 and history[p][0] == hs)
                        or (p == 0 and self.cfg.lead_lik_weight > 0.0 and history[0][0] == hs)
                        for p in range(n_plies)
                    ):
                        scored_hseats.append(hs)

            sub_hands = cand_hands
            sub_list = cand_list
            sub_auc = auc_ll
            ll_stage = ll_tot
            hbi: np.ndarray | None = None
            hbi_mask = 0

            if scored_hseats:
                pre_k = w_cnt * pre_mult
                if nc > pre_k:
                    stage1_cfg = CbSelectConfig(
                        target_worlds=pre_k,
                        stratified_resample=1 if self.cfg.stratified_resample else 0,
                        play_lik_pre_mult=1,
                        play_lik_weight=0.0,
                        play_lik_temp=float(self.cfg.play_lik_temp),
                        play_lik_floor=float(self.cfg.play_lik_floor),
                        lead_lik_weight=0.0,
                        lead_lik_temp=0.0,
                        posterior_temp=post_t,
                        threads=max(1, int(self.cfg.native_threads)),
                        seed=seed_select,
                    )
                    pre_idx, pre_wts, _ = self._native.select_worlds(pos, stage1_cfg, cand_hands, ll_tot)
                    sub_hands = np.ascontiguousarray(cand_hands[pre_idx], dtype=np.uint64)
                    sub_list = [cand_list[int(i)] for i in pre_idx]
                    sub_auc = auc_ll[pre_idx]
                    if self.cfg.stratified_resample:
                        ll_stage = np.log(np.maximum(pre_wts, 1e-300)) * post_t
                    else:
                        ll_stage = ll_tot[pre_idx]
                hbi_arr = np.zeros((len(sub_list), 4, 15), dtype=np.float32)
                for hs in scored_hseats:
                    init_masks = [w[hs] | played_by_seat[hs] for w in sub_list]
                    bi_hs = self._get_bidinfo_batch(
                        auction=auction,
                        vuln=vuln,
                        seat_nesw=hs,
                        init_masks=init_masks,
                        models=models,
                        sampler=sampler,
                    )
                    if bi_hs is not None and bi_hs.shape == (len(sub_list), 15):
                        hbi_arr[:, hs, :] = bi_hs
                        hbi_mask |= 1 << hs
                if hbi_mask:
                    hbi = hbi_arr

            select_cfg = CbSelectConfig(
                target_worlds=w_cnt,
                stratified_resample=1 if self.cfg.stratified_resample else 0,
                play_lik_pre_mult=pre_mult,
                play_lik_weight=float(self.cfg.play_lik_weight),
                play_lik_temp=float(self.cfg.play_lik_temp),
                play_lik_floor=float(self.cfg.play_lik_floor),
                lead_lik_weight=float(self.cfg.lead_lik_weight),
                lead_lik_temp=float(self.cfg.lead_lik_temp),
                posterior_temp=post_t,
                threads=max(1, int(self.cfg.native_threads)),
                seed=(seed_select + 1) if scored_hseats else seed_select,
            )
            sel_idx, wts, _ess = self._native.select_worlds(
                pos,
                select_cfg,
                sub_hands,
                ll_stage,
                hidden_bidinfo=hbi,
                hidden_bidinfo_mask=hbi_mask,
            )
            nw = int(sel_idx.shape[0])
            sel_hands = np.ascontiguousarray(sub_hands[sel_idx], dtype=np.uint64)
            worlds = [sub_list[int(i)] for i in sel_idx]
            auc_top = sub_auc[sel_idx]

        # 4. Double-dummy evaluation via BEN's existing DDSolver
        hands_pbn = [f"N:{_mask_to_pbn(h[0])} {_mask_to_pbn(h[1])} {_mask_to_pbn(h[2])} {_mask_to_pbn(h[3])}" for h in worlds]
        purpose = "lead" if n_plies == 0 else "play"
        dd_solved = dds.solve(ben_strain_i, leader_nesw, list(current_trick52), hands_pbn, 3, purpose=purpose)

        if not dd_solved:
            c52 = cb_card_to_ben(legal_cb[prior_i])
            return SimpleNamespace(
                fallback=self._fallback_resp(c52, float(fast_probs[prior_i]), "Cardbot FastPolicy", 0.0),
                dd_solved=None,
            )

        # 5. Native C++ move scoring (WRR + tapered/capped Q-blend + ply-0 1-ply V_Q5 lvqb)
        use_native_scorer = (
            self.cfg.weighted_rr
            or self.cfg.q_blend > 0.0
            or self.cfg.nt_q_blend > 0.0
            or self.cfg.lead_q_blend > 0.0
            or self.cfg.lead_val_q_blend > 0.0
        )
        move_scores_ben: dict[int, float] | None = None
        exp_tricks_ben: dict[int, float] | None = None
        p_make_ben: dict[int, float] | None = None

        if use_native_scorer:
            dd_mat = np.zeros((nl, nw), dtype=np.int32)
            for i, cb_c in enumerate(legal_cb):
                c52 = cb_card_to_ben(cb_c)
                vals = dd_solved.get(c52)
                if vals is not None and len(vals) == nw:
                    dd_mat[i] = vals

            dummy_bi = None
            if n_plies == 0 and self.cfg.lead_val_q_blend > 0.0:
                if native_dummy_bi is not None:
                    dummy_bi = native_dummy_bi
                else:
                    lv_nw = min(nw, max(1, int(self.cfg.lead_val_worlds)))
                    dum_masks = [int(worlds[w][dummy_nesw]) for w in range(lv_nw)]
                    dummy_bi = self._get_bidinfo_batch(
                        auction=auction,
                        vuln=vuln,
                        seat_nesw=dummy_nesw,
                        init_masks=dum_masks,
                        models=models,
                        sampler=sampler,
                    )

            score_cfg = CbScoreConfig(
                weighted_rr=1 if self.cfg.weighted_rr else 0,
                q_blend=float(self.cfg.q_blend),
                def_q_blend=float(self.cfg.def_q_blend),
                nt_q_blend=float(self.cfg.nt_q_blend),
                nt_def_q_blend=float(self.cfg.nt_def_q_blend),
                lead_q_blend=float(self.cfg.lead_q_blend),
                q_blend_cap=float(self.cfg.q_blend_cap),
                q_taper_trick=int(self.cfg.q_taper_trick),
                lead_val_q_blend=float(self.cfg.lead_val_q_blend),
                lead_val_worlds=int(self.cfg.lead_val_worlds),
                threads=max(1, int(self.cfg.native_threads)),
            )
            m_scores, m_exp_tr, m_p_make = self._native.score_moves(
                pos, score_cfg, legal_cb, root_q, fast_probs, sel_hands, wts, dd_mat, dummy_bi
            )
            move_scores_ben = {cb_card_to_ben(cb_c): float(sc) for cb_c, sc in zip(legal_cb, m_scores)}
            exp_tricks_ben = {cb_card_to_ben(cb_c): float(et) for cb_c, et in zip(legal_cb, m_exp_tr)}
            p_make_ben = {cb_card_to_ben(cb_c): float(pm) for cb_c, pm in zip(legal_cb, m_p_make)}

        quality = float(np.exp(np.clip(float(auc_top @ wts) / max(1, len(hidden_seats)), -40.0, 0.0))) if do_auc else 1.0
        return SimpleNamespace(
            fallback=None,
            dd_solved=dd_solved,
            weights=wts,
            worlds=worlds,
            auc_top=auc_top,
            legal_cb=legal_cb,
            fast_probs=fast_probs,
            prior_i=prior_i,
            enumerated=enumerated,
            n_plies=n_plies,
            level=level,
            declarer_nesw=declarer_nesw,
            tricks_ns=tricks_ns,
            tricks_ew=tricks_ew,
            matchpoint=is_mp,
            quality=quality,
            move_scores=move_scores_ben,
            exp_tricks_cb=exp_tricks_ben,
            p_make_cb=p_make_ben,
        )

    def _score_worlds_auction(
        self,
        *,
        worlds: list[list[int]],
        hidden_seats: list[int],
        played_by_seat: list[int],
        observer_nesw: int,
        auction: list[str],
        vuln: list[bool],
        models: Any,
        sampler: Any,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Exact Bayesian auction log-likelihood using BEN's bidder model, as (partner, opponents) sums over hidden seats."""
        nw = len(worlds)
        ll_partner = np.zeros(nw, dtype=np.float64)
        ll_opp = np.zeros(nw, dtype=np.float64)
        if nw == 0 or not auction or models.bidder_model is None:
            return ll_partner, ll_opp
        n_steps = binary.calculate_step_bidding(auction)
        if n_steps <= 0:
            return ll_partner, ll_opp

        pad_start = bidding.BID2ID["PAD_START"]
        pad_end = bidding.BID2ID["PAD_END"]

        for hs in hidden_seats:
            actual_bids, _ = bidding.get_bid_ids(auction, hs, n_steps)
            active_steps = [i for i in range(n_steps) if actual_bids[i] not in (pad_start, pad_end)]
            if not active_steps:
                continue
            init_masks = [w[hs] | played_by_seat[hs] for w in worlds]
            hand_b = _masks_to_ben_hands(init_masks, models.n_cards_bidding)
            partner = ((hs - observer_nesw) & 3) == 2
            model = models.bidder_model if partner else (models.opponent_model or models.bidder_model)

            def _eval_batch(hands_arr: np.ndarray, _hs=hs, _model=model, _bids=actual_bids, _steps=active_steps) -> np.ndarray:
                A = binary.get_auction_binary_sampling(
                    n_steps, auction, _hs, hands_arr, vuln, models, models.n_cards_bidding
                )
                X = A.astype(np.float16, copy=False)
                probs, _ = _model.pred_fun_seq(X)
                probs = np.asarray(probs, dtype=np.float64).reshape(hands_arr.shape[0], n_steps, -1)
                seat_ll = np.zeros(hands_arr.shape[0], dtype=np.float64)
                for step_i in _steps:
                    seat_ll += np.log(np.maximum(probs[:, step_i, int(_bids[step_i])], 1e-6))
                return seat_ll

            if sampler is not None and hasattr(sampler, "cached_rows"):
                ctx = ("cardbot_auc_ll", id(model), hs, tuple(auction), tuple(bool(v) for v in vuln))
                seat_ll = sampler.cached_rows(ctx, hand_b, _eval_batch)
            else:
                seat_ll = _eval_batch(hand_b)
            if partner:
                ll_partner += np.asarray(seat_ll, dtype=np.float64)
            else:
                ll_opp += np.asarray(seat_ll, dtype=np.float64)
        return ll_partner, ll_opp

    def _score_worlds_opening_lead(
        self,
        *,
        worlds: list[list[int]],
        lho_nesw: int,
        played_by_seat: list[int],
        opening_lead_cb: int,
        cb_strain: int,
        auction: list[str],
        vuln: list[bool],
        models: Any,
        sampler: Any,
    ) -> np.ndarray | None:
        """Score each world's initial LHO hand against the actual opening lead using BEN's lead NN."""
        if not worlds or not auction or sampler is None or not hasattr(sampler, "get_opening_lead_scores_nn"):
            return None
        if getattr(models, "binfo_model", None) is None:
            return None
        lead_model = getattr(models, "lead_nt_model", None) if cb_strain == K_NT else getattr(models, "lead_suit_model", None)
        if lead_model is None or binary.calculate_step_bidding_info(auction) <= 0:
            return None
        n_cards_play = int(getattr(models, "n_cards_play", 32))
        init_masks = [w[lho_nesw] | played_by_seat[lho_nesw] for w in worlds]
        lho_hands = _masks_to_ben_hands(init_masks, n_cards_play)
        lead52 = cb_card_to_ben(opening_lead_cb)
        lead_c = deck52.card52to32(lead52) if n_cards_play == 32 else lead52
        scores = sampler.get_opening_lead_scores_nn(auction, vuln, models, lho_hands, lead_c)
        return np.asarray(scores, dtype=np.float64)

    @staticmethod
    def _weigh_auction_ll(cfg: CardbotConfig, ll_partner: np.ndarray, ll_opp: np.ndarray) -> np.ndarray:
        """auc_weight on partner's bids, auc_weight_opponents (default: auc_weight) on the opponents' bids."""
        w_opp = cfg.auc_weight if cfg.auc_weight_opponents is None else cfg.auc_weight_opponents
        return cfg.auc_weight * ll_partner + w_opp * ll_opp

    @staticmethod
    def _mask_bidinfo_states(mode: str, fast_state: np.ndarray, belief_state: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Zero BEN's bidinfo block in the BeliefNet state ("belief") or in both states ("all"); copies, never in place."""
        if mode in ("belief", "all"):
            belief_state = belief_state.copy()
            belief_state[K_BIDINFO] = 0.0
        if mode == "all":
            fast_state = fast_state.copy()
            fast_state[K_BIDINFO] = 0.0
        return fast_state, belief_state

    @staticmethod
    def _fourth_hand_penalties(
        *,
        history: list[tuple[int, int, int, int]],
        cb_strain: int,
        declarer_nesw: int,
        hidden_seats: list[int],
        m_raw: np.ndarray,
    ) -> dict[tuple[int, int], float]:
        """Return {(card_cb, hidden_slot): eps} for unplayed higher cards 4th hand failed to play when losing."""
        if len(hidden_seats) < 2 or len(history) < 4:
            return {}
        slot_of = {s: k for k, s in enumerate(hidden_seats)}
        n_hid = len(hidden_seats)
        penalties: dict[tuple[int, int], float] = {}

        for t in range(len(history) // 4):
            tr = history[4 * t : 4 * t + 4]
            seat4, c4, _pos4, led_su = tr[3]
            slot4 = slot_of.get(seat4)
            if slot4 is None or (c4 // 13) != led_su:
                continue
            tr_cards = [x[1] for x in tr]
            wi = trick_winner_idx(tr_cards, cb_strain)
            win_seat, wc = tr[wi][0], tr_cards[wi]
            if (wc // 13) != led_su or (win_seat & 1) == (seat4 & 1):
                continue

            wc_rk = wc % 13
            seat4_is_def = (seat4 & 1) != (declarer_nesw & 1)
            if cb_strain == K_NT:
                if seat4_is_def and wc_rk >= 9:
                    eps = 0.06
                else:
                    continue
            else:
                is_trump_suit = led_su == cb_strain
                if seat4_is_def:
                    eps = 0.05 if is_trump_suit else 0.03
                elif (not is_trump_suit) and wc_rk >= 9:
                    eps = 0.05
                else:
                    continue

            for rk in range(wc_rk + 1, 13):
                hi = led_su * 13 + rk
                if m_raw[hi, slot4] > 0.0 and int((m_raw[hi, :n_hid] > 0.0).sum()) >= 2:
                    prev = penalties.get((hi, slot4))
                    if prev is None or eps < prev:
                        penalties[(hi, slot4)] = eps

        return penalties

    def _choose_card(self, *, contract: str, is_decl_vuln: bool, seat_nesw: int, sample_hands_for_review: int = 20, **kwargs: Any) -> CardResp:
        """Cardbot's own pick: its expected raw score per card blended with FastPolicy (no IMP/MP)."""
        ev = self._evaluate(contract=contract, is_decl_vuln=is_decl_vuln, seat_nesw=seat_nesw, **kwargs)
        if ev.fallback is not None:
            return ev.fallback
        return self._pick_from_eval(ev, contract=contract, is_decl_vuln=is_decl_vuln, seat_nesw=seat_nesw, sample_hands_for_review=sample_hands_for_review)

    def _fallback_resp(self, c52: int, insta: float, msg: str, quality: float) -> CardResp:
        return CardResp(
            card=Card.from_code(c52),
            candidates=[CandidateCard(card=Card.from_code(c52), insta_score=insta, msg=msg)],
            samples=[],
            shape=-1,
            hcp=-1,
            quality=quality,
            who="Cardbot",
            claim=-1,
        )

    def _evaluate(
        self,
        *,
        seat_nesw: int,
        contract: str,
        is_decl_vuln: bool,
        vuln: list[bool],
        auction: list[str],
        own_mask: int,
        dummy_mask: int,
        decl_mask: int,
        dummy_visible: bool,
        tricks52: list[list[int]],
        current_trick52: list[int],
        models: Any,
        sampler: Any,
        dds: Any,
        rng: np.random.Generator,
        play_check: Any = None,
    ) -> SimpleNamespace:
        """Sample, weight and double-dummy solve cardbot's worlds for the seat to play.

        play_check: optional callable(worlds) -> per-world score in [0, 1] for how well the cards
        the hidden hands have already played fit each world (BEN's card play models).

        Returns a namespace with dd_solved ({BEN card52: [tricks for the side to play, per world]}),
        weights (per world, summing to 1), fast_probs (FastPolicy, per legal card), and the
        state the own pick needs. fallback is a ready CardResp when there is nothing to solve
        (a singleton, no consistent world, or a failed solve); dd_solved is then None.
        """
        if self._native is not None:
            return self._evaluate_native(
                seat_nesw=seat_nesw,
                contract=contract,
                is_decl_vuln=is_decl_vuln,
                vuln=vuln,
                auction=auction,
                own_mask=own_mask,
                dummy_mask=dummy_mask,
                decl_mask=decl_mask,
                dummy_visible=dummy_visible,
                tricks52=tricks52,
                current_trick52=current_trick52,
                models=models,
                sampler=sampler,
                dds=dds,
                rng=rng,
                play_check=play_check,
            )
        level, ben_strain_i, cb_strain, doubled, declarer_nesw = _parse_contract_meta(contract)
        dummy_nesw = (declarer_nesw + 2) & 3

        # Legal cards in cardbot code order
        if current_trick52:
            led_cb_suit = ben_card_to_cb(int(current_trick52[0])) // 13
            suit_bits = own_mask & (0x1FFF << (led_cb_suit * 13))
            legal_mask = suit_bits if suit_bits else own_mask
        else:
            legal_mask = own_mask

        legal_cb: list[int] = []
        mm = legal_mask
        while mm:
            lsb = mm & -mm
            legal_cb.append(lsb.bit_length() - 1)
            mm ^= lsb

        if len(legal_cb) == 1:
            c52 = cb_card_to_ben(legal_cb[0])
            return SimpleNamespace(fallback=self._fallback_resp(c52, 1.0, "Cardbot singleton", 1.0), dd_solved=None)

        history, cur_seats, cur_cards, void_suits, played_by_seat, tricks_ns, tricks_ew, leader_nesw = _reconstruct_play(
            declarer_nesw=declarer_nesw,
            cb_strain=cb_strain,
            tricks52=tricks52,
            current_trick52=current_trick52,
        )
        n_plies = len(history)
        played_mask = played_by_seat[0] | played_by_seat[1] | played_by_seat[2] | played_by_seat[3]
        hand_counts = [13 - p.bit_count() for p in played_by_seat]

        # Known hands for this observer
        known_masks: dict[int, int] = {seat_nesw: own_mask}
        if dummy_visible or seat_nesw == dummy_nesw:
            known_masks[dummy_nesw] = dummy_mask
        if seat_nesw == declarer_nesw or seat_nesw == dummy_nesw:
            known_masks[declarer_nesw] = decl_mask

        initial_own_mask = own_mask | played_by_seat[seat_nesw]
        bidinfo_seat = self._get_bidinfo(
            auction=auction,
            vuln=vuln,
            seat_nesw=seat_nesw,
            initial_own_mask=initial_own_mask,
            models=models,
        )

        fast_dim = self._fast_nt_dim if cb_strain == K_NT else self._fast_suit_dim
        belief_dim = self._belief_nt_dim if cb_strain == K_NT else self._belief_suit_dim
        use_rich = (fast_dim == K_RICH_STATE_DIM) or (belief_dim == K_RICH_STATE_DIM)

        if use_rich:
            state_rich, hist_rich, hist_rich_len = encode_rich_state(
                seat=seat_nesw,
                declarer=declarer_nesw,
                cb_strain=cb_strain,
                level=level,
                doubled=doubled,
                decl_vul=is_decl_vuln,
                own_mask=own_mask,
                dummy_mask=dummy_mask,
                decl_mask=decl_mask,
                dummy_visible=dummy_visible,
                history_records=history,
                cur_trick_seats=cur_seats,
                cur_trick_cards=cur_cards,
                void_suits=void_suits,
                tricks_ns=tricks_ns,
                tricks_ew=tricks_ew,
                bidinfo_seat=bidinfo_seat,
                auction=auction,
            )
            state_base, hist_base, hist_base_len = (
                (state_rich[:585], hist_rich[hist_rich_len - n_plies :, :66] if n_plies > 0 else np.zeros((1, 66), dtype=np.float32), n_plies)
                if (fast_dim != K_RICH_STATE_DIM or belief_dim != K_RICH_STATE_DIM)
                else (state_rich, hist_rich, hist_rich_len)
            )
            fast_state = state_rich if fast_dim == K_RICH_STATE_DIM else state_base
            fast_hist = hist_rich if fast_dim == K_RICH_STATE_DIM else hist_base
            fast_hist_len = hist_rich_len if fast_dim == K_RICH_STATE_DIM else hist_base_len
            belief_state = state_rich if belief_dim == K_RICH_STATE_DIM else state_base
            belief_hist = hist_rich if belief_dim == K_RICH_STATE_DIM else hist_base
            belief_hist_len = hist_rich_len if belief_dim == K_RICH_STATE_DIM else hist_base_len
        else:
            fast_state, belief_hist, belief_hist_len = encode_state(
                seat=seat_nesw,
                declarer=declarer_nesw,
                cb_strain=cb_strain,
                level=level,
                doubled=doubled,
                decl_vul=is_decl_vuln,
                own_mask=own_mask,
                dummy_mask=dummy_mask,
                decl_mask=decl_mask,
                dummy_visible=dummy_visible,
                history_records=history,
                cur_trick_seats=cur_seats,
                cur_trick_cards=cur_cards,
                void_suits=void_suits,
                tricks_ns=tricks_ns,
                tricks_ew=tricks_ew,
                bidinfo_seat=bidinfo_seat,
            )
            fast_hist, fast_hist_len = belief_hist, belief_hist_len
            belief_state = fast_state

        if bidinfo_seat is not None and self.cfg.mask_bidinfo != "off":
            fast_state, belief_state = self._mask_bidinfo_states(self.cfg.mask_bidinfo, fast_state, belief_state)

        # 1. FastPolicy / DualSeqPolicy / DualQGRU root prior & tie-breaker probabilities
        is_mp = bool(getattr(models, "matchpoint", False))
        is_qgru = self._fast_nt_qgru if cb_strain == K_NT else self._fast_suit_qgru
        if is_qgru:
            fast_actions = encode_actions(
                seat=seat_nesw,
                cb_strain=cb_strain,
                own_mask=own_mask,
                played_mask=played_mask,
                cur_trick_seats=cur_seats,
                cur_trick_cards=cur_cards,
                legal_cb=legal_cb,
            )
            fast_logits = self._run_fast(
                fast_state, fast_hist, fast_hist_len, cb_strain, matchpoint=is_mp, actions=fast_actions
            )
            legal_logits = np.asarray(fast_logits, dtype=np.float64)
        else:
            fast_logits = self._run_fast(fast_state, fast_hist, fast_hist_len, cb_strain, matchpoint=is_mp)
            legal_logits = np.array([float(fast_logits[canon_card(c, cb_strain)]) for c in legal_cb], dtype=np.float64)
        mx_f = float(legal_logits.max())
        fp_exp = np.exp(np.clip(legal_logits - mx_f, -40.0, 0.0))
        fast_probs = fp_exp / max(float(fp_exp.sum()), 1e-12)
        prior_i = int(np.argmax(legal_logits))

        # 2. Build exact DP sampler & BeliefNet probabilities (for ply >= 1)
        hsamp = HiddenSampler(
            observer=seat_nesw,
            declarer=declarer_nesw,
            dummy_visible=dummy_visible,
            known_masks=known_masks,
            played_mask=played_mask,
            hand_counts=hand_counts,
            void_suits=void_suits,
        )

        w_cnt = max(1, int(self.cfg.worlds))
        pool = max(1, int(self.cfg.pool))
        eff_pool = max(1, int(self.cfg.lead_pool)) if (n_plies == 0 and int(self.cfg.lead_pool) > 0) else pool
        do_auc = bool(auction) and (models.bidder_model is not None)
        n_draw = w_cnt * eff_pool if do_auc else w_cnt

        total_worlds = hsamp.count()
        enumerated = False
        used_bdraw = False
        belief_probs_cb: np.ndarray | None = None
        m_raw: np.ndarray | None = None

        run_belief = n_plies > 0 or (self.cfg.lead_belief_temp > 0.0 and belief_hist_len > 0)
        if run_belief and hsamp.n_hidden >= 2:
            m_raw = hsamp.card_marginals()
            marg_canon = np.zeros((K_CARDS, 3), dtype=np.float32)
            for c in range(K_CARDS):
                marg_canon[canon_card(c, cb_strain)] = m_raw[c]
            probs_canon = self._run_belief_probs(
                belief_state,
                belief_hist,
                belief_hist_len,
                marg_canon,
                cb_strain,
                temp_override=(self.cfg.lead_belief_temp if n_plies == 0 else None),
            )
            belief_probs_cb = np.zeros((K_CARDS, 3), dtype=np.float64)
            for c in range(K_CARDS):
                belief_probs_cb[c] = probs_canon[canon_card(c, cb_strain)]

        fourth_penalties: dict[tuple[int, int], float] = {}
        if self.cfg.fourth_hand_logic and belief_probs_cb is not None and m_raw is not None and n_plies >= 4:
            fourth_penalties = self._fourth_hand_penalties(
                history=history,
                cb_strain=cb_strain,
                declarer_nesw=declarer_nesw,
                hidden_seats=hsamp.hidden_seats,
                m_raw=m_raw,
            )
            if fourth_penalties:
                belief_probs_cb = belief_probs_cb.copy()
                for (hi, slot4), eps in fourth_penalties.items():
                    belief_probs_cb[hi, slot4] *= eps
                    row_sum = float(belief_probs_cb[hi, : hsamp.n_hidden].sum())
                    if row_sum > 0.0:
                        belief_probs_cb[hi, : hsamp.n_hidden] /= row_sum

        if 0.0 < total_worlds <= float(n_draw):
            worlds = hsamp.enumerate(n_draw)
            enumerated = bool(worlds)
        else:
            if belief_probs_cb is not None:
                worlds = hsamp.sample_batch(n_draw, rng, card_weights=belief_probs_cb)
                used_bdraw = True
            else:
                worlds = hsamp.sample_batch(n_draw, rng, card_weights=None)

        if not worlds:
            # Extremely rare fallback (e.g. impossible void state): play FastPolicy argmax
            c52 = cb_card_to_ben(legal_cb[prior_i])
            return SimpleNamespace(fallback=self._fallback_resp(c52, float(fast_probs[prior_i]), "Cardbot FastPolicy", 0.0), dd_solved=None)

        # 3. Multiplicity-preserving deduplication for belief-weighted proposals
        log_mult: np.ndarray | None = None
        if used_bdraw and len(worlds) > 1:
            uniq_map: dict[tuple[int, int, int, int], int] = {}
            u_worlds: list[list[int]] = []
            counts: list[int] = []
            for h in worlds:
                key = (h[0], h[1], h[2], h[3])
                idx = uniq_map.get(key)
                if idx is None:
                    uniq_map[key] = len(u_worlds)
                    u_worlds.append(h)
                    counts.append(1)
                else:
                    counts[idx] += 1
            worlds = u_worlds
            log_mult = np.log(np.asarray(counts, dtype=np.float64))

        # 4. Score worlds: 0.45 * bidder_ll + log(count) [or + 0.25 * belief_ll when enumerated]
        if do_auc:
            ll_partner, ll_opp = self._score_worlds_auction(
                worlds=worlds,
                hidden_seats=hsamp.hidden_seats,
                played_by_seat=played_by_seat,
                observer_nesw=seat_nesw,
                auction=auction,
                vuln=vuln,
                models=models,
                sampler=sampler,
            )
            # Unweighted total kept for BEN's sample quality and review lines
            auc_ll = ll_partner + ll_opp
            ll_tot = self._weigh_auction_ll(self.cfg, ll_partner, ll_opp)
        else:
            auc_ll = np.zeros(len(worlds), dtype=np.float64)
            ll_tot = np.zeros(len(worlds), dtype=np.float64)

        if log_mult is not None:
            ll_tot = ll_tot + log_mult
        elif enumerated and belief_probs_cb is not None and m_raw is not None and self.cfg.belief_weight > 0.0:
            # Late-game exact enumeration: add belief_weight * sum log P(card -> hidden_slot)
            uncertain = (m_raw[:, : hsamp.n_hidden] > 0.0).sum(axis=1) >= 2
            logp = np.log(np.maximum(belief_probs_cb, 1e-4))
            bel_ll = np.zeros(len(worlds), dtype=np.float64)
            for wi, h in enumerate(worlds):
                acc = 0.0
                for k, hs in enumerate(hsamp.hidden_seats):
                    hm = h[hs]
                    while hm:
                        lsb = hm & -hm
                        c = lsb.bit_length() - 1
                        if uncertain[c]:
                            acc += float(logp[c, k])
                        hm ^= lsb
                bel_ll[wi] = acc
            ll_tot = ll_tot + self.cfg.belief_weight * bel_ll

        if fourth_penalties:
            extra_w = (1.0 - self.cfg.belief_weight) if enumerated else 0.75
            if extra_w > 0.0:
                pen_items = [
                    (hsamp.hidden_seats[slot4], hi, extra_w * float(np.log(eps)))
                    for (hi, slot4), eps in fourth_penalties.items()
                ]
                pen_ll = np.zeros(len(worlds), dtype=np.float64)
                for wi, h in enumerate(worlds):
                    acc = 0.0
                    for seat4, hi, lp in pen_items:
                        if (h[seat4] >> hi) & 1:
                            acc += lp
                    pen_ll[wi] = acc
                ll_tot = ll_tot + pen_ll

        # 4a-lead. LHO's opening lead. cardbot_play_check skips trick 0 (and validate_play_until_now
        # sets trick 0 scores to 1 assuming BEN's sampler validated the lead), so score LHO's initial
        # hand against the actual opening lead whenever LHO is hidden.
        lho_nesw = (declarer_nesw + 1) & 3
        if self.cfg.lead_weight > 0.0 and n_plies >= 1 and lho_nesw in hsamp.hidden_seats and history[0][0] == lho_nesw:
            lead_scores = self._score_worlds_opening_lead(
                worlds=worlds,
                lho_nesw=lho_nesw,
                played_by_seat=played_by_seat,
                opening_lead_cb=history[0][1],
                cb_strain=cb_strain,
                auction=auction,
                vuln=vuln,
                models=models,
                sampler=sampler,
            )
            if lead_scores is not None:
                ll_tot = ll_tot + self.cfg.lead_weight * np.log(np.maximum(lead_scores, self.cfg.lead_floor))

        # 4b. The cards already played. Neither the auction nor the BeliefNet rules out a world in
        # which a defender ducked the king holding the ace; BEN's card play models do.
        if play_check is not None and self.cfg.play_weight > 0.0 and n_plies > 0:
            play_scores = np.asarray(play_check(worlds), dtype=np.float64)
            ll_tot = ll_tot + self.cfg.play_weight * np.log(np.maximum(play_scores, self.cfg.play_floor))

        if len(worlds) > w_cnt:
            top_idx = np.argsort(ll_tot)[-w_cnt:][::-1]
            worlds = [worlds[int(i)] for i in top_idx]
            ll_top = ll_tot[top_idx]
            auc_top = auc_ll[top_idx]
        else:
            ll_top = ll_tot
            auc_top = auc_ll

        mx_ll = float(ll_top.max())
        wts = np.exp(np.clip(ll_top - mx_ll, -40.0, 0.0))
        wts = wts / max(float(wts.sum()), 1e-12)

        # 5. Double-dummy evaluation via BEN's existing DDSolver
        hands_pbn = [f"N:{_mask_to_pbn(h[0])} {_mask_to_pbn(h[1])} {_mask_to_pbn(h[2])} {_mask_to_pbn(h[3])}" for h in worlds]
        purpose = "lead" if n_plies == 0 else "play"
        dd_solved = dds.solve(ben_strain_i, leader_nesw, list(current_trick52), hands_pbn, 3, purpose=purpose)

        if not dd_solved:
            c52 = cb_card_to_ben(legal_cb[prior_i])
            return SimpleNamespace(fallback=self._fallback_resp(c52, float(fast_probs[prior_i]), "Cardbot FastPolicy", 0.0), dd_solved=None)

        quality = float(np.exp(np.clip(float(auc_top @ wts) / max(1, len(hsamp.hidden_seats)), -40.0, 0.0))) if do_auc else 1.0
        return SimpleNamespace(
            fallback=None,
            dd_solved=dd_solved,
            weights=wts,
            worlds=worlds,
            auc_top=auc_top,
            legal_cb=legal_cb,
            fast_probs=fast_probs,
            prior_i=prior_i,
            enumerated=enumerated,
            n_plies=n_plies,
            level=level,
            declarer_nesw=declarer_nesw,
            tricks_ns=tricks_ns,
            tricks_ew=tricks_ew,
            matchpoint=is_mp,
            quality=quality,
        )

    def review_samples(self, ev: SimpleNamespace, n: int) -> list[str]:
        """The first n worlds as BEN's review sample lines: hands N E S W - auction likelihood, weight."""
        n_rev = min(max(0, int(n)), len(ev.worlds))
        return [
            f"{_mask_to_pbn(ev.worlds[k][0])} {_mask_to_pbn(ev.worlds[k][1])} {_mask_to_pbn(ev.worlds[k][2])} {_mask_to_pbn(ev.worlds[k][3])} - {float(np.exp(np.clip(ev.auc_top[k], -40.0, 0.0))):.5f} {float(ev.weights[k]):.5f}"
            for k in range(n_rev)
        ]

    @staticmethod
    def sampled_deals(ev: SimpleNamespace, played52: list[list[int]]) -> list[tuple[list[str], float]]:
        """The worlds as original hands N E S W with their weights, the likeliest first: what each seat still
        holds plus the cards it has played (played52, BEN card numbers by seat N E S W). Empty when cardbot
        drew no worlds (a forced card, or no world that fits)."""
        if ev.fallback is not None:
            return []
        played = [sum(1 << ben_card_to_cb(int(c)) for c in cards) for cards in played52]
        order = np.argsort(-np.asarray(ev.weights, dtype=np.float64), kind="stable")
        return [([_mask_to_pbn(int(ev.worlds[k][s]) | played[s]) for s in range(4)], float(ev.weights[k])) for k in order]

    def fast_scores_nn(self, ev: SimpleNamespace, n_cards_play: int) -> np.ndarray:
        """Map cardbot's 52-card FastPolicy probabilities onto BEN's n_cards_play (32 or 52) index."""
        use_max = self is not None and self.cfg.pip_pool == "max"
        scores = np.zeros(n_cards_play, dtype=np.float32)
        for cb_c, p in zip(ev.legal_cb, ev.fast_probs):
            c52 = cb_card_to_ben(cb_c)
            idx = deck52.card52to32(c52) if n_cards_play == 32 else c52
            val = float(p)
            if use_max:
                if val > scores[idx]:
                    scores[idx] = val
            else:
                scores[idx] += val
        return scores

    def _pick_from_eval(self, ev: SimpleNamespace, *, contract: str, is_decl_vuln: bool, seat_nesw: int, sample_hands_for_review: int) -> CardResp:
        dd_solved = ev.dd_solved
        wts = ev.weights
        worlds = ev.worlds
        legal_cb = ev.legal_cb
        fast_probs = ev.fast_probs
        prior_i = ev.prior_i
        enumerated = ev.enumerated
        n_plies = ev.n_plies
        level = ev.level
        declarer_nesw = ev.declarer_nesw
        tricks_ns, tricks_ew = ev.tricks_ns, ev.tricks_ew
        nw = len(worlds)
        nm = len(legal_cb)
        decl_team = declarer_nesw & 1
        seat_is_decl = (seat_nesw & 1) == decl_team
        decl_so_far = tricks_ns if decl_team == 0 else tricks_ew
        rem_total = 13 - (n_plies // 4)
        target_decl = 6 + level
        score_by_decl_tr = np.array(
            [float(scoring.score(contract, is_decl_vuln, t)) for t in range(14)], dtype=np.float64
        )

        # val[i, w] = expected tricks (x100) at MP or signed duplicate score at IMPs (minus tiny rank tie-break)
        is_mp = bool(getattr(ev, "matchpoint", False))
        val = np.zeros((nm, nw), dtype=np.float64)
        side_tricks = np.zeros((nm, nw), dtype=np.float64)
        made_arr = np.zeros((nm, nw), dtype=np.float64)
        for i, cb_c in enumerate(legal_cb):
            c52 = cb_card_to_ben(cb_c)
            if c52 not in dd_solved or len(dd_solved[c52]) != nw:
                continue
            rem_tr = np.asarray(dd_solved[c52], dtype=np.int32)
            side_tricks[i] = rem_tr
            tot_decl = (decl_so_far + rem_tr) if seat_is_decl else (decl_so_far + (rem_total - rem_tr))
            tot_decl = np.clip(tot_decl, 0, 13)
            ds = score_by_decl_tr[tot_decl]
            if is_mp:
                val[i] = 100.0 * side_tricks[i] - 1e-6 * float(cb_c % 13)
            else:
                val[i] = (ds if seat_is_decl else -ds) - 1e-6 * float(cb_c % 13)
            made_arr[i] = (tot_decl >= target_decl).astype(np.float64) if seat_is_decl else (tot_decl < target_decl).astype(np.float64)

        # 6. Exact cardbot QBlend (pb = 0.04 centered on mean with slope 500) + paired-SE overrule guard
        mean = val @ wts  # [nm]
        wp = max(0.0, min(0.95, float(self.cfg.policy_blend)))
        if wp > 0.0:
            avg_mean = float(mean.mean())
            avg_fp = float(fast_probs.mean())
            q_aligned = avg_mean + 500.0 * (fast_probs - avg_fp)
            score = (1.0 - wp) * mean + wp * q_aligned
        else:
            score = mean.copy()

        best_i = int(np.argmax(score))
        chosen_i = prior_i
        if best_i != prior_i:
            if self.cfg.overrule_z < 0.0 or enumerated:
                chosen_i = best_i
            else:
                m_diff = float(score[best_i] - score[prior_i])
                dm = float(mean[best_i] - mean[prior_i])
                d = (val[best_i] - val[prior_i]) - dm
                var = float(np.sum(wts * d * d))
                ess = 1.0 / max(float(np.sum(wts * wts)), 1e-12)
                se = (1.0 - wp) * float(np.sqrt(max(var, 1e-12) / max(ess, 1.0)))
                if m_diff > self.cfg.overrule_margin and m_diff > self.cfg.overrule_z * se:
                    chosen_i = best_i

        # 7. Format BEN CardResp with candidates & review samples
        exp_tr = side_tricks @ wts
        exp_sc = mean
        p_make = made_arr @ wts
        ranked = sorted(range(nm), key=lambda i: (-score[i], i != chosen_i))
        if ranked[0] != chosen_i:
            ranked.remove(chosen_i)
            ranked.insert(0, chosen_i)

        candidates = [
            CandidateCard(
                card=Card.from_code(cb_card_to_ben(legal_cb[i])),
                insta_score=float(fast_probs[i]),
                expected_tricks_dd=float(exp_tr[i]),
                p_make_contract=float(p_make[i]),
                expected_score_dd=float(exp_sc[i]),
                msg="Cardbot",
            )
            for i in ranked
        ]

        return CardResp(
            card=Card.from_code(cb_card_to_ben(legal_cb[chosen_i])),
            candidates=candidates,
            samples=self.review_samples(ev, sample_hands_for_review),
            shape=-1,
            hcp=-1,
            quality=ev.quality,
            who="Cardbot",
            claim=-1,
        )

    def find_opening_lead(self, bot_lead: Any, auction: list[str], aceking: Any) -> CardResp:
        """Cardbot's own opening lead (raw-score expectation, no IMP/MP)."""
        return self._choose_card(
            **self._lead_args(bot_lead, auction),
            sample_hands_for_review=getattr(bot_lead.models, "sample_hands_for_review", 20),
        )

    def evaluate_lead(self, bot_lead: Any, auction: list[str]) -> SimpleNamespace:
        """Cardbot's solved worlds for BEN's BotLead to score as IMPs or matchpoints (see _evaluate)."""
        return self._evaluate(**self._lead_args(bot_lead, auction))

    def _lead_args(self, bot_lead: Any, auction: list[str]) -> dict:
        contract = bidding.get_contract(auction)
        declarer_nesw = _NESW.index(contract[-1])
        is_decl_vuln = bool(bot_lead.vuln[declarer_nesw % 2])
        own_mask = _ben_hand52_to_mask(bot_lead.hand52)
        rng = bot_lead.get_random_generator()
        return dict(
            seat_nesw=int(bot_lead.seat),
            contract=contract,
            is_decl_vuln=is_decl_vuln,
            vuln=list(bot_lead.vuln),
            auction=list(auction),
            own_mask=own_mask,
            dummy_mask=0,
            decl_mask=0,
            dummy_visible=False,
            tricks52=[],
            current_trick52=[],
            models=bot_lead.models,
            sampler=bot_lead.sampler,
            dds=bot_lead.dds,
            rng=rng,
        )

    def play_card(
        self,
        card_player: Any,
        trick_i: int,
        leader_i: int,
        current_trick52: list[int],
        tricks52: list[list[int]],
    ) -> CardResp:
        """Cardbot's own pick for BEN's CardPlayer (raw-score expectation, no IMP/MP)."""
        args = self._play_args(card_player, current_trick52, tricks52)
        return self._choose_card(**args, sample_hands_for_review=getattr(card_player, "sample_hands_for_review", 20))

    def evaluate_play(
        self,
        card_player: Any,
        current_trick52: list[int],
        tricks52: list[list[int]],
        play_check: Any = None,
    ) -> SimpleNamespace:
        """Cardbot's solved worlds for BEN's CardPlayer to score as IMPs or matchpoints (see _evaluate)."""
        return self._evaluate(**self._play_args(card_player, current_trick52, tricks52), play_check=play_check)

    def _play_args(self, card_player: Any, current_trick52: list[int], tricks52: list[list[int]]) -> dict:
        ctx = getattr(card_player, "_cardbot_ctx", None)
        if ctx is not None:
            auction, vuln, rng = ctx
        else:
            auction = []
            vuln = [card_player.is_decl_vuln, card_player.is_decl_vuln]
            rng = card_player.get_random_generator()

        contract = card_player.contract
        declarer_nesw = _NESW.index(contract[-1])
        # BEN player_i: 0=LHO, 1=Dummy, 2=RHO, 3=Declarer
        seat_nesw = (declarer_nesw + 1 + int(card_player.player_i)) & 3
        own_mask = _ben_hand52_to_mask(card_player.hand52)
        pub_mask = _ben_hand52_to_mask(card_player.public52)

        if int(card_player.player_i) == 1:
            # Acting for dummy: hand52 is dummy, public52 is declarer
            dummy_mask = own_mask
            decl_mask = pub_mask
        elif int(card_player.player_i) == 3:
            # Acting for declarer: hand52 is declarer, public52 is dummy
            decl_mask = own_mask
            dummy_mask = pub_mask
        else:
            # Defender: public52 is dummy, declarer hidden
            dummy_mask = pub_mask
            decl_mask = 0

        return dict(
            seat_nesw=seat_nesw,
            contract=contract,
            is_decl_vuln=bool(card_player.is_decl_vuln),
            vuln=list(vuln),
            auction=list(auction),
            own_mask=own_mask,
            dummy_mask=dummy_mask,
            decl_mask=decl_mask,
            dummy_visible=True,
            tricks52=tricks52,
            current_trick52=current_trick52,
            models=card_player.models,
            sampler=card_player.sampler,
            dds=card_player.dds,
            rng=rng,
        )
