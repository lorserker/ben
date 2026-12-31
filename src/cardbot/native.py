"""ctypes wrapper for the native C++ CardBot v4 card-play engine (libcardbot).

Follows BEN's bridge-solver convention (src/ddsolver/bsolver.py):
  - Prebuilt shared libraries live in bin/cardbot/<platform>-<arch>/
    (linux-x64/libcardbot.so, linux-arm64/libcardbot.so,
     macos-arm64/libcardbot.dylib, macos-x64/libcardbot.dylib,
     windows-x64/cardbot.dll).
  - BEN_CARDBOT_LIB=<path> overrides library discovery.
  - Python-version independent flat C ABI (zero pybind11 / ONNX Runtime dependency).

C++ source and build instructions (Apache-2.0): src/cardbot/cpp/
"""

from __future__ import annotations

import ctypes as C
import os
import platform
import subprocess
import sys
from typing import Any

import numpy as np

CB_ABI_VERSION = 1
CB_MAX_AUCTION_CALLS = 64
CB_MAX_PLIES = 52
CB_MAX_LEGAL = 13

_STRAIN_CH = {"C": 0, "D": 1, "H": 2, "S": 3, "N": 4}


def parse_ben_auction_v5(auction: list[str] | None) -> tuple[int, list[int]]:
    """Parse BEN's auction list (with leading PAD_START) into (dealer_nesw, calls).

    Uses bridge-bot scoring.h encoding:
      0 = Pass, 1 = X, 2 = XX, 3..37 = (level - 1) * 5 + cb_strain + 3.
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
        if tok in ("PASS", "P", "-"):
            calls.append(0)
        elif tok in ("X", "DBL", "DOUBLE"):
            calls.append(1)
        elif tok in ("XX", "RDBL", "REDOUBLE"):
            calls.append(2)
        elif len(tok) >= 2 and "1" <= tok[0] <= "7" and tok[1] in _STRAIN_CH:
            lvl = int(tok[0])
            bs = _STRAIN_CH[tok[1]]
            calls.append((lvl - 1) * 5 + bs + 3)
    return dealer, calls


class CbPosition(C.Structure):
    _fields_ = [
        ("seat", C.c_int32),
        ("declarer", C.c_int32),
        ("strain", C.c_int32),
        ("level", C.c_int32),
        ("doubled", C.c_int32),
        ("vul_ns", C.c_int32),
        ("vul_ew", C.c_int32),
        ("dealer", C.c_int32),
        ("n_calls", C.c_int32),
        ("calls", C.c_uint8 * CB_MAX_AUCTION_CALLS),
        ("ns_sys_id", C.c_int32),
        ("ew_sys_id", C.c_int32),
        ("n_plies", C.c_int32),
        ("play_cards", C.c_uint8 * CB_MAX_PLIES),
        ("own_mask", C.c_uint64),
        ("dummy_mask", C.c_uint64),
        ("decl_mask", C.c_uint64),
        ("dummy_visible", C.c_int32),
        ("has_bidinfo", C.c_int32),
        ("seat_bidinfo", C.c_float * 15),
        ("matchpoint", C.c_int32),
    ]


class CbSampleConfig(C.Structure):
    _fields_ = [
        ("n_draw", C.c_int32),
        ("late_enum_cap", C.c_int32),
        ("mask_bidinfo", C.c_int32),
        ("fourth_hand_logic", C.c_int32),
        ("suit_belief_temp", C.c_double),
        ("nt_belief_temp", C.c_double),
        ("lead_belief_temp", C.c_double),
        ("belief_weight", C.c_double),
        ("lead_carding_weight", C.c_double),
        ("seed", C.c_uint64),
    ]


class CbSampleOutput(C.Structure):
    _fields_ = [
        ("n_legal", C.c_int32),
        ("legal_cb", C.c_int32 * CB_MAX_LEGAL),
        ("root_q", C.c_double * CB_MAX_LEGAL),
        ("fast_probs", C.c_double * CB_MAX_LEGAL),
        ("prior_idx", C.c_int32),
        ("n_hidden", C.c_int32),
        ("hidden_seats", C.c_int32 * 3),
        ("enumerated", C.c_int32),
        ("used_bdraw", C.c_int32),
        ("n_cands", C.c_int32),
    ]


class CbSelectConfig(C.Structure):
    _fields_ = [
        ("target_worlds", C.c_int32),
        ("stratified_resample", C.c_int32),
        ("play_lik_pre_mult", C.c_int32),
        ("play_lik_weight", C.c_double),
        ("play_lik_temp", C.c_double),
        ("play_lik_floor", C.c_double),
        ("lead_lik_weight", C.c_double),
        ("lead_lik_temp", C.c_double),
        ("posterior_temp", C.c_double),
        ("threads", C.c_int32),
        ("seed", C.c_uint64),
    ]


class CbScoreConfig(C.Structure):
    _fields_ = [
        ("weighted_rr", C.c_int32),
        ("q_blend", C.c_double),
        ("def_q_blend", C.c_double),
        ("nt_q_blend", C.c_double),
        ("nt_def_q_blend", C.c_double),
        ("lead_q_blend", C.c_double),
        ("q_blend_cap", C.c_double),
        ("q_taper_trick", C.c_int32),
        ("lead_val_q_blend", C.c_double),
        ("lead_val_worlds", C.c_int32),
        ("threads", C.c_int32),
    ]


class CbFullSelectConfig(C.Structure):
    _fields_ = [
        ("n_draw", C.c_int32),
        ("late_enum_cap", C.c_int32),
        ("mask_bidinfo", C.c_int32),
        ("use_native_bidinfo", C.c_int32),
        ("fourth_hand_logic", C.c_int32),
        ("suit_belief_temp", C.c_double),
        ("nt_belief_temp", C.c_double),
        ("lead_belief_temp", C.c_double),
        ("belief_weight", C.c_double),
        ("lead_carding_weight", C.c_double),
        ("auc_lik_weight", C.c_double),
        ("auc_weight_opponents", C.c_double),
        ("auc_lik_temp", C.c_double),
        ("target_worlds", C.c_int32),
        ("stratified_resample", C.c_int32),
        ("play_lik_pre_mult", C.c_int32),
        ("play_lik_weight", C.c_double),
        ("play_lik_temp", C.c_double),
        ("play_lik_floor", C.c_double),
        ("lead_lik_weight", C.c_double),
        ("lead_lik_temp", C.c_double),
        ("posterior_temp", C.c_double),
        ("threads", C.c_int32),
        ("seed_sample", C.c_uint64),
        ("seed_select", C.c_uint64),
    ]


def _cpu_supports_avx2() -> bool:
    """Return False if running on an x86-64 CPU known to lack AVX2 (avoids SIGILL on prebuilt x64 libs)."""
    machine = platform.machine().lower()
    if machine not in ("x86_64", "amd64", "x64"):
        return True
    try:
        if sys.platform.startswith("linux"):
            with open("/proc/cpuinfo", "r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    if line.lower().startswith("flags"):
                        return "avx2" in line.lower().split()
        elif sys.platform == "darwin":
            out = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.leaf7_features"],
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=2,
            )
            return "avx2" in out.lower().split()
        elif sys.platform == "win32":
            # PF_AVX2_INSTRUCTIONS_AVAILABLE == 40 on Windows 10/11
            return bool(C.windll.kernel32.IsProcessorFeaturePresent(40))
    except Exception:
        return True
    return True


def _platform_dir() -> tuple[str, str]:
    machine = platform.machine().lower()
    arch = "arm64" if machine in ("arm64", "aarch64") else "x64"
    if sys.platform == "win32":
        return f"windows-{arch}", "cardbot.dll"
    if sys.platform == "darwin":
        return f"macos-{arch}", "libcardbot.dylib"
    return f"linux-{arch}", "libcardbot.so"


def find_library(base_path: str | None = None) -> str | None:
    """Locate bin/cardbot/<platform>-<arch>/<lib>, or return None if unavailable."""
    override = os.getenv("BEN_CARDBOT_LIB")
    if override:
        return override
    sub, name = _platform_dir()
    here = os.path.dirname(os.path.abspath(__file__))
    roots: list[str] = []
    if base_path:
        roots.append(os.path.join(base_path, "bin"))
    roots.extend([
        os.path.join(here, "..", "..", "bin"),
        os.path.join(here, "..", "bin"),
    ])
    if os.getenv("BEN_HOME"):
        roots.append(os.path.join(os.getenv("BEN_HOME", ""), "bin"))
    roots.append(os.path.join(os.getcwd(), "bin"))
    if getattr(sys, "frozen", False):
        roots.append(os.path.join(os.path.dirname(sys.executable), "bin"))
        if hasattr(sys, "_MEIPASS"):
            roots.append(os.path.join(sys._MEIPASS, "bin"))
    for root in roots:
        path = os.path.abspath(os.path.join(root, "cardbot", sub, name))
        if os.path.isfile(path):
            return path
    return None


def _bind_lib(path: str) -> C.CDLL:
    lib = C.CDLL(path)
    lib.cb_abi_version.restype = C.c_int32
    lib.cb_engine_create.argtypes = [
        C.c_char_p, C.c_char_p, C.c_char_p, C.c_char_p,
        C.c_int32, C.c_char_p, C.c_int32,
    ]
    lib.cb_engine_create.restype = C.c_void_p
    if hasattr(lib, "cb_engine_load_auc"):
        lib.cb_engine_load_auc.argtypes = [
            C.c_void_p, C.c_char_p, C.c_char_p, C.c_char_p, C.c_int32,
        ]
        lib.cb_engine_load_auc.restype = C.c_int32
    lib.cb_engine_destroy.argtypes = [C.c_void_p]
    lib.cb_engine_destroy.restype = None
    lib.cb_engine_info.argtypes = [
        C.c_void_p,
        C.POINTER(C.c_int32), C.POINTER(C.c_int32),
        C.POINTER(C.c_int32), C.POINTER(C.c_int32),
    ]
    lib.cb_engine_info.restype = None
    lib.cb_sample_candidates.argtypes = [
        C.c_void_p, C.POINTER(CbPosition), C.POINTER(CbSampleConfig), C.c_int32,
        C.POINTER(C.c_uint64), C.POINTER(C.c_double), C.POINTER(CbSampleOutput),
    ]
    lib.cb_sample_candidates.restype = C.c_int32
    lib.cb_select_worlds.argtypes = [
        C.c_void_p, C.POINTER(CbPosition), C.POINTER(CbSelectConfig), C.c_int32,
        C.POINTER(C.c_uint64), C.POINTER(C.c_double), C.POINTER(C.c_float), C.c_int32,
        C.POINTER(C.c_int32), C.POINTER(C.c_int32), C.POINTER(C.c_double), C.POINTER(C.c_double),
    ]
    lib.cb_select_worlds.restype = C.c_int32
    lib.cb_score_moves.argtypes = [
        C.c_void_p, C.POINTER(CbPosition), C.POINTER(CbScoreConfig),
        C.c_int32, C.POINTER(C.c_int32), C.POINTER(C.c_double), C.POINTER(C.c_double),
        C.c_int32, C.POINTER(C.c_uint64), C.POINTER(C.c_double), C.POINTER(C.c_int32),
        C.POINTER(C.c_float),
        C.POINTER(C.c_double), C.POINTER(C.c_double), C.POINTER(C.c_double),
    ]
    lib.cb_score_moves.restype = C.c_int32
    if hasattr(lib, "cb_sample_and_select"):
        lib.cb_sample_and_select.argtypes = [
            C.c_void_p, C.POINTER(CbPosition), C.POINTER(CbFullSelectConfig),
            C.c_int32,
            C.POINTER(C.c_uint64), C.POINTER(C.c_double), C.POINTER(C.c_double),
            C.c_int32, C.POINTER(C.c_float), C.POINTER(C.c_int32),
            C.POINTER(CbSampleOutput), C.POINTER(C.c_int32), C.POINTER(C.c_double),
        ]
        lib.cb_sample_and_select.restype = C.c_int32
    return lib


class NativeCardbotBackend:
    """Loaded native C++ CardBot v4/v5 engine handle."""

    def __init__(
        self,
        *,
        suit_q_path: str,
        nt_q_path: str,
        suit_belief_path: str | None,
        nt_belief_path: str | None,
        threads: int = 4,
        base_path: str | None = None,
    ) -> None:
        if not os.getenv("BEN_CARDBOT_LIB") and not _cpu_supports_avx2():
            raise OSError("CPU does not support AVX2 required by prebuilt x86-64 libcardbot")
        lib_path = find_library(base_path=base_path)
        if not lib_path:
            sub, name = _platform_dir()
            raise FileNotFoundError(
                f"Native cardbot library not found for {sub} ({name}). "
                f"Expected under bin/cardbot/{sub}/{name} (or set BEN_CARDBOT_LIB)."
            )
        if not os.path.isfile(lib_path):
            raise FileNotFoundError(f"Native cardbot library not found: {lib_path}")
        self.lib_path = lib_path
        self.lib = _bind_lib(lib_path)
        abi = int(self.lib.cb_abi_version())
        if abi != CB_ABI_VERSION:
            raise RuntimeError(
                f"Incompatible native cardbot library ABI {abi} (expected {CB_ABI_VERSION}): {lib_path}"
            )
        err_buf = C.create_string_buffer(512)
        handle = self.lib.cb_engine_create(
            suit_q_path.encode("utf-8"),
            nt_q_path.encode("utf-8"),
            suit_belief_path.encode("utf-8") if suit_belief_path else None,
            nt_belief_path.encode("utf-8") if nt_belief_path else None,
            max(1, int(threads)),
            err_buf,
            len(err_buf),
        )
        if not handle:
            raise RuntimeError(f"Failed to initialize native cardbot engine: {err_buf.value.decode(errors='replace')}")
        self._handle: int | None = int(handle)
        self.has_auc: bool = False

    def load_auc(self, par_bid_path: str | None, opp_bid_path: str | None = None) -> None:
        """Attach optional native C++ BRB5/BRB6 auction reader model(s) (supports '@sys' view suffix)."""
        if not hasattr(self.lib, "cb_engine_load_auc"):
            raise RuntimeError(f"Native cardbot library lacks cb_engine_load_auc: {self.lib_path}")
        err_buf = C.create_string_buffer(512)
        rc = int(self.lib.cb_engine_load_auc(
            C.c_void_p(self._handle),
            par_bid_path.encode("utf-8") if par_bid_path else None,
            opp_bid_path.encode("utf-8") if opp_bid_path else None,
            err_buf,
            len(err_buf),
        ))
        if rc != 0:
            raise RuntimeError(
                f"cb_engine_load_auc failed (rc={rc}): {err_buf.value.decode(errors='replace')}"
            )
        self.has_auc = bool(par_bid_path or opp_bid_path)

    def close(self) -> None:
        if self._handle:
            self.lib.cb_engine_destroy(C.c_void_p(self._handle))
            self._handle = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def info(self) -> tuple[int, int, int, int]:
        sq, nq, sb, nb = C.c_int32(0), C.c_int32(0), C.c_int32(0), C.c_int32(0)
        self.lib.cb_engine_info(C.c_void_p(self._handle), C.byref(sq), C.byref(nq), C.byref(sb), C.byref(nb))
        return int(sq.value), int(nq.value), int(sb.value), int(nb.value)

    @staticmethod
    def build_position(
        *,
        seat_nesw: int,
        declarer_nesw: int,
        cb_strain: int,
        level: int,
        doubled: int,
        vuln: list[bool],
        auction: list[str] | None,
        play_cards_cb: list[int],
        own_mask: int,
        dummy_mask: int,
        decl_mask: int,
        dummy_visible: bool,
        bidinfo_seat: np.ndarray | None,
        matchpoint: bool,
        ns_sys_id: int = 0,
        ew_sys_id: int = 0,
    ) -> CbPosition:
        pos = CbPosition()
        pos.seat = int(seat_nesw)
        pos.declarer = int(declarer_nesw)
        pos.strain = int(cb_strain)
        pos.level = int(level)
        pos.doubled = int(doubled)
        pos.vul_ns = 1 if (len(vuln) > 0 and vuln[0]) else 0
        pos.vul_ew = 1 if (len(vuln) > 1 and vuln[1]) else 0
        dealer, calls = parse_ben_auction_v5(auction)
        if len(calls) > CB_MAX_AUCTION_CALLS:
            # Keep the tail 64 calls; adjust dealer mod 4
            drop = len(calls) - CB_MAX_AUCTION_CALLS
            dealer = (dealer + drop) & 3
            calls = calls[drop:]
        pos.dealer = int(dealer)
        pos.n_calls = len(calls)
        for i, call in enumerate(calls):
            pos.calls[i] = int(call)
        pos.ns_sys_id = int(ns_sys_id)
        pos.ew_sys_id = int(ew_sys_id)
        n_plies = min(len(play_cards_cb), CB_MAX_PLIES)
        pos.n_plies = n_plies
        for i in range(n_plies):
            pos.play_cards[i] = int(play_cards_cb[i])
        pos.own_mask = int(own_mask)
        pos.dummy_mask = int(dummy_mask)
        pos.decl_mask = int(decl_mask)
        pos.dummy_visible = 1 if dummy_visible else 0
        if bidinfo_seat is not None:
            pos.has_bidinfo = 1
            for i in range(15):
                pos.seat_bidinfo[i] = float(bidinfo_seat[i])
        pos.matchpoint = 1 if matchpoint else 0
        return pos

    def sample_candidates(
        self,
        pos: CbPosition,
        cfg: CbSampleConfig,
    ) -> tuple[np.ndarray, np.ndarray, CbSampleOutput]:
        max_cands = max(1, int(cfg.n_draw), int(cfg.late_enum_cap))
        cand_hands = np.zeros((max_cands, 4), dtype=np.uint64)
        base_ll = np.zeros((max_cands,), dtype=np.float64)
        meta = CbSampleOutput()
        rc = int(self.lib.cb_sample_candidates(
            C.c_void_p(self._handle),
            C.byref(pos),
            C.byref(cfg),
            max_cands,
            cand_hands.ctypes.data_as(C.POINTER(C.c_uint64)),
            base_ll.ctypes.data_as(C.POINTER(C.c_double)),
            C.byref(meta),
        ))
        if rc != 0:
            raise RuntimeError(f"cb_sample_candidates failed with rc={rc}")
        nc = int(meta.n_cands)
        return np.ascontiguousarray(cand_hands[:nc]), np.ascontiguousarray(base_ll[:nc]), meta

    def select_worlds(
        self,
        pos: CbPosition,
        cfg: CbSelectConfig,
        cand_hands: np.ndarray,
        ll_in: np.ndarray,
        hidden_bidinfo: np.ndarray | None = None,
        hidden_bidinfo_mask: int = 0,
    ) -> tuple[np.ndarray, np.ndarray, float]:
        nc = int(cand_hands.shape[0])
        cand_c = np.ascontiguousarray(cand_hands, dtype=np.uint64)
        ll_c = np.ascontiguousarray(ll_in, dtype=np.float64)
        w_cap = max(1, int(cfg.target_worlds))
        out_nw = C.c_int32(0)
        out_idx = np.zeros((w_cap,), dtype=np.int32)
        out_wts = np.zeros((w_cap,), dtype=np.float64)
        out_ess = C.c_double(0.0)
        hbi_c = None
        hbi_ptr: Any = None
        if hidden_bidinfo is not None and hidden_bidinfo_mask != 0:
            hbi_c = np.ascontiguousarray(hidden_bidinfo, dtype=np.float32)
            hbi_ptr = hbi_c.ctypes.data_as(C.POINTER(C.c_float))
        rc = int(self.lib.cb_select_worlds(
            C.c_void_p(self._handle),
            C.byref(pos),
            C.byref(cfg),
            nc,
            cand_c.ctypes.data_as(C.POINTER(C.c_uint64)),
            ll_c.ctypes.data_as(C.POINTER(C.c_double)),
            hbi_ptr,
            int(hidden_bidinfo_mask),
            C.byref(out_nw),
            out_idx.ctypes.data_as(C.POINTER(C.c_int32)),
            out_wts.ctypes.data_as(C.POINTER(C.c_double)),
            C.byref(out_ess),
        ))
        if rc != 0:
            raise RuntimeError(f"cb_select_worlds failed with rc={rc}")
        nw = int(out_nw.value)
        return out_idx[:nw].copy(), out_wts[:nw].copy(), float(out_ess.value)

    def score_moves(
        self,
        pos: CbPosition,
        cfg: CbScoreConfig,
        legal_cb: list[int],
        root_q: np.ndarray,
        fast_probs: np.ndarray,
        sel_hands: np.ndarray | None,
        weights: np.ndarray,
        dd_tricks: np.ndarray,
        dummy_bidinfo: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        nl = len(legal_cb)
        nw = int(weights.shape[0])
        leg_c = np.ascontiguousarray(legal_cb, dtype=np.int32)
        rq_c = np.ascontiguousarray(root_q, dtype=np.float64)
        fp_c = np.ascontiguousarray(fast_probs, dtype=np.float64)
        w_c = np.ascontiguousarray(weights, dtype=np.float64)
        dd_c = np.ascontiguousarray(dd_tricks, dtype=np.int32)
        sh_c = np.ascontiguousarray(sel_hands, dtype=np.uint64) if sel_hands is not None else None
        sh_ptr: Any = sh_c.ctypes.data_as(C.POINTER(C.c_uint64)) if sh_c is not None else None
        dbi_c = np.ascontiguousarray(dummy_bidinfo, dtype=np.float32) if dummy_bidinfo is not None else None
        dbi_ptr: Any = dbi_c.ctypes.data_as(C.POINTER(C.c_float)) if dbi_c is not None else None

        out_scores = np.zeros((nl,), dtype=np.float64)
        out_exp_tr = np.zeros((nl,), dtype=np.float64)
        out_p_make = np.zeros((nl,), dtype=np.float64)
        rc = int(self.lib.cb_score_moves(
            C.c_void_p(self._handle),
            C.byref(pos),
            C.byref(cfg),
            nl,
            leg_c.ctypes.data_as(C.POINTER(C.c_int32)),
            rq_c.ctypes.data_as(C.POINTER(C.c_double)),
            fp_c.ctypes.data_as(C.POINTER(C.c_double)),
            nw,
            sh_ptr,
            w_c.ctypes.data_as(C.POINTER(C.c_double)),
            dd_c.ctypes.data_as(C.POINTER(C.c_int32)),
            dbi_ptr,
            out_scores.ctypes.data_as(C.POINTER(C.c_double)),
            out_exp_tr.ctypes.data_as(C.POINTER(C.c_double)),
            out_p_make.ctypes.data_as(C.POINTER(C.c_double)),
        ))
        if rc != 0:
            raise RuntimeError(f"cb_score_moves failed with rc={rc}")
        return out_scores, out_exp_tr, out_p_make

    def sample_and_select(
        self,
        pos: CbPosition,
        cfg: CbFullSelectConfig,
        max_dummy_bi: int = 0,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, CbSampleOutput, float]:
        """1-shot C++ pipeline: BV5B + DP sample + BRB5/BRB6 auction LL & cached_bi + SIR + play_lik."""
        if not hasattr(self.lib, "cb_sample_and_select"):
            raise RuntimeError(f"Native cardbot library lacks cb_sample_and_select: {self.lib_path}")
        w_cap = max(1, int(cfg.target_worlds))
        sel_hands = np.zeros((w_cap, 4), dtype=np.uint64)
        weights = np.zeros((w_cap,), dtype=np.float64)
        auc_ll = np.zeros((w_cap,), dtype=np.float64)
        dbi_cap = max(0, int(max_dummy_bi))
        dummy_bi_buf = np.zeros((dbi_cap, 15), dtype=np.float32) if dbi_cap > 0 else None
        dummy_bi_ptr: Any = dummy_bi_buf.ctypes.data_as(C.POINTER(C.c_float)) if dummy_bi_buf is not None else None
        has_dbi = C.c_int32(0)
        meta = CbSampleOutput()
        out_nw = C.c_int32(0)
        out_ess = C.c_double(0.0)
        rc = int(self.lib.cb_sample_and_select(
            C.c_void_p(self._handle),
            C.byref(pos),
            C.byref(cfg),
            w_cap,
            sel_hands.ctypes.data_as(C.POINTER(C.c_uint64)),
            weights.ctypes.data_as(C.POINTER(C.c_double)),
            auc_ll.ctypes.data_as(C.POINTER(C.c_double)),
            dbi_cap,
            dummy_bi_ptr,
            C.byref(has_dbi),
            C.byref(meta),
            C.byref(out_nw),
            C.byref(out_ess),
        ))
        if rc != 0:
            raise RuntimeError(f"cb_sample_and_select failed with rc={rc}")
        nw = int(out_nw.value)
        dummy_bi: np.ndarray | None = None
        if dummy_bi_buf is not None and int(has_dbi.value) != 0 and nw > 0:
            dummy_bi = np.ascontiguousarray(dummy_bi_buf[:min(nw, dbi_cap)], dtype=np.float32)
        return (
            np.ascontiguousarray(sel_hands[:nw]),
            np.ascontiguousarray(weights[:nw]),
            np.ascontiguousarray(auc_ll[:nw]),
            dummy_bi,
            meta,
            float(out_ess.value),
        )
