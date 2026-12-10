"""Slim card-play server: cardbot for the opening lead and every card, without TensorFlow.

Answers GET /lead, GET /play and GET / of the Seat Robot API with the same parameters and the same
answers as gameapi.py, but plays only: there is no /bid. Cardbot picks each card itself on raw
score blended with its FastPolicy (cardbot_own_pick in BEN), not on IMPs or matchpoints as BENCB
in gameapi.py does. The auction is read with BEN-21GF's bidder and bidding-info networks in ONNX
for every seat. Needs numpy, onnxruntime, flask, colorama and BEN's DD solver (dds3 or
bridge-solver); waitress serves it when installed (Dockerfile.cardbot).

    python cardbot_api.py [--config config/cardbot_api.conf] [--host 127.0.0.1] [--port 8085]
"""

import argparse
import configparser
import json
import os
import sys
import threading
import time
import zlib
from types import SimpleNamespace

import numpy as np
from flask import Flask, jsonify, request

import deck52
from api_parse import BadRequest, create_auction, parse_ctx_to_bids, parse_vuln, hand_problem, deal_problem
from bidding import bidding
from cardbot import CardbotConfig, CardbotEngine
from cardbot.encoder import ben_card_to_cb
from ddsolver.ddsolver import DDSolver
from nn.bid_info_onnx import BidInfo
from nn.bidder_onnx import Bidder

# Keep in step with gameapi.py
version = '0.9.0.7'

here = os.path.dirname(os.path.abspath(__file__))
# models/ and bin/ are beside src/ in the repository, beside this file in the image (/app)
base_path = here if os.path.isdir(os.path.join(here, "models")) else os.path.dirname(here)

parser = argparse.ArgumentParser(description="BEN cardbot: slim card-play server (no bidding)")
parser.add_argument("--config", default=os.path.join(here, "config", "cardbot_api.conf"), help="Configuration file")
parser.add_argument("--host", default="127.0.0.1", help="Address to listen on (0.0.0.0 in a container)")
parser.add_argument("--port", type=int, default=8085, help="Port")
parser.add_argument("--threads", type=int, default=4, help="HTTP threads (cards are still chosen one at a time)")
parser.add_argument("--verbose", action="store_true", help="Print each request's details")
args = parser.parse_args()

conf = configparser.ConfigParser()
if not conf.read(args.config):
    sys.exit(f"No configuration file {args.config}")


def model_path(section, key):
    return os.path.join(base_path, conf.get(section, key))


bidder = Bidder("bidder", model_path("bidding", "bidder"), alert_supported=False)
opponent = bidder
if conf.get("bidding", "opponent", fallback="") and os.path.normpath(conf.get("bidding", "opponent")) != os.path.normpath(conf.get("bidding", "bidder")):
    opponent = Bidder("opponent", model_path("bidding", "opponent"), alert_supported=False)

# What cardbot and the bidding encoder (binary.get_auction_binary_sampling) read from BEN's models
models = SimpleNamespace(
    name=conf.get("models", "name", fallback="Cardbot"),
    model_version=conf.getint("models", "model_version"),
    n_cards_bidding=conf.getint("models", "n_cards_bidding"),
    ns=conf.getint("models", "NS"),
    ew=conf.getint("models", "EW"),
    adjust_hcp=conf.getboolean("bidding", "adjust_hcp", fallback=False),
    bidder_model=bidder,
    opponent_model=opponent,
    binfo_model=BidInfo(model_path("bidding", "info")),
)

engine = CardbotEngine(CardbotConfig(
    fast_suit=conf.get("cardbot", "fast_suit"),
    fast_nt=conf.get("cardbot", "fast_nt"),
    belief_suit=conf.get("cardbot", "belief_suit"),
    belief_nt=conf.get("cardbot", "belief_nt"),
    worlds=conf.getint("cardbot", "worlds", fallback=200),
    pool=conf.getint("cardbot", "pool", fallback=6),
    lead_pool=conf.getint("cardbot", "lead_pool", fallback=0),
    lead_belief_temp=conf.getfloat("cardbot", "lead_belief_temp", fallback=0.0),
    pip_pool=conf.get("cardbot", "pip_pool", fallback="sum").strip(),
    auc_weight=conf.getfloat("cardbot", "auc_weight", fallback=0.45),
    auc_weight_opponents=(conf.getfloat("cardbot", "auc_weight_opponents")
                          if conf.has_option("cardbot", "auc_weight_opponents") else None),
    mask_bidinfo=conf.get("cardbot", "mask_bidinfo", fallback="off"),
    belief_weight=conf.getfloat("cardbot", "belief_weight", fallback=0.25),
    fourth_hand_logic=conf.getboolean("cardbot", "fourth_hand_logic", fallback=False),
    lead_weight=conf.getfloat("cardbot", "lead_weight", fallback=0.0),
    lead_floor=conf.getfloat("cardbot", "lead_floor", fallback=1e-3),
    suit_belief_temp=conf.getfloat("cardbot", "suit_belief_temp", fallback=2.0),
    nt_belief_temp=conf.getfloat("cardbot", "nt_belief_temp", fallback=1.0),
    policy_blend=conf.getfloat("cardbot", "policy_blend", fallback=0.04),
    overrule_z=conf.getfloat("cardbot", "overrule_z", fallback=-1.0),
    overrule_margin=conf.getfloat("cardbot", "overrule_margin", fallback=0.05),
    ort_threads=conf.getint("cardbot", "ort_threads", fallback=1),
), base_path=base_path)
sample_hands_for_review = conf.getint("cardbot", "sample_hands_for_review", fallback=20)

# DDS_MAX_THREADS in the environment overrides the conf, so a container on a small host can be sized
# without its own conf file: os.cpu_count() counts the host's cores even when docker --cpus caps them.
_dds_threads_env = os.environ.get("DDS_MAX_THREADS", "").strip()
try:
    dds_max_threads = int(_dds_threads_env) if _dds_threads_env else conf.getint("dds", "dds_max_threads", fallback=0)
except ValueError:
    sys.exit(f"DDS_MAX_THREADS must be a whole number, not {_dds_threads_env!r}")
dds = DDSolver(max_threads=dds_max_threads)
print(f"DDSolver max threads {dds_max_threads or 'one per core'}"
      + (" (DDS_MAX_THREADS)" if _dds_threads_env else ""), flush=True)

# One card at a time: the DD solver already uses every core for a single card
engine_lock = threading.Lock()

NESW = "NESW"
dealer_enum = {s: i for i, s in enumerate(NESW)}
app = Flask(__name__)


def build_info():
    """What a client records about the answering server (Seat Robot API, GET /)."""
    info = {"engine": "BEN", "version": version}
    try:
        # A baked image notes the commit it was built from next to the source tree
        with open(os.path.join(base_path, ".ben_sha")) as f:
            sha = f.read().strip()
        if sha:
            info["build"] = f"{sha[:8]} {models.name}"
    except OSError:
        pass
    return info


def model_name():
    return f"Cardbot {version} BEN-21GF"


def mask_of(cards52):
    mask = 0
    for c in cards52:
        mask |= 1 << ben_card_to_cb(int(c))
    return mask


def hand_cards52(hand_str):
    return [deck52.encode_card(suit + rank) for suit, holding in zip("SHDC", hand_str.split(".")) for rank in holding]


def rng_for(*parts):
    # The same request gets the same answer, as BEN's bots seed from the hand
    return np.random.default_rng(zlib.crc32("|".join(map(str, parts)).encode()))


def request_hand(name):
    hand = request.args.get(name)
    if hand is None:
        raise BadRequest(f"Missing '{name}' parameter")
    hand = hand.replace('_', '.').upper()
    if 'X' in hand:
        raise BadRequest(f"'{name}' must name every card: this server does not replace x")
    problem = hand_problem(hand)
    if problem:
        raise BadRequest(f"Not a hand: {problem}" if name == "hand" else f"Dummy is not a hand: {problem}")
    return hand


def request_seat_and_auction():
    for name in ("seat", "dealer"):
        if request.args.get(name) not in dealer_enum:
            raise BadRequest(f"'{name}' must be N, E, S or W")
    try:
        vuln = parse_vuln(request.args.get("vul"))
    except ValueError as e:
        raise BadRequest(str(e))
    auction = create_auction(parse_ctx_to_bids(request.args.get("ctx")), dealer_enum[request.args.get("dealer")])
    for call in auction:
        if call not in bidding.BID2ID:
            raise BadRequest(f"'{call}' in ctx is not a call")
    return dealer_enum[request.args.get("seat")], vuln, auction


def answer(card_resp, extra=None):
    result = card_resp.to_dict()
    if request.args.get("details", "").lower() not in ("true", "1", "yes"):
        for key in ("candidates", "samples", "shape", "hcp"):
            result.pop(key, None)
    result.update(extra or {})
    result["model"] = model_name()
    return json.dumps(result)


def choose(**kwargs):
    with engine_lock:
        return engine._choose_card(models=models, sampler=None, dds=dds,
                                   sample_hands_for_review=sample_hands_for_review, **kwargs)


@app.after_request
def cors(response):
    # The Seat Robot API: a browser calls us
    response.headers["Access-Control-Allow-Origin"] = "*"
    return response


@app.route('/')
def home():
    result = {"name": models.name}
    result.update(build_info())
    result["default_model"] = model_name()
    result["endpoints"] = ["/lead", "/play"]
    # Seat Robot API flags, stated rather than left out: this play-only server has none of these parts
    for flag in ("players", "manualAlerts", "dummyProgress", "match", "samples", "cc", "carding"):
        result[flag] = False
    return jsonify(result)


@app.route('/lead')
def lead():
    t_start = time.time()
    try:
        hand = request_hand("hand")
        seat_i, vuln, auction = request_seat_and_auction()
        contract = bidding.get_contract(auction)
        if contract is None:
            raise BadRequest("No contract found - auction context (ctx) is required")
        decl_i = bidding.get_decl_i(contract)
        if (decl_i + 1) % 4 != seat_i:
            raise BadRequest(f"Not this player to lead: the contract is {contract}, so {NESW[(decl_i + 1) % 4]} leads")
        card_resp = choose(seat_nesw=seat_i, contract=contract, is_decl_vuln=bool(vuln[decl_i % 2]), vuln=vuln,
                           auction=auction, own_mask=mask_of(hand_cards52(hand)), dummy_mask=0, decl_mask=0,
                           dummy_visible=False, tricks52=[], current_trick52=[], rng=rng_for(hand, auction, vuln))
        print(f"Lead {NESW[seat_i]} {contract}: {card_resp.card.symbol()} in {time.time() - t_start:0.2f} s", flush=True)
        return answer(card_resp)
    except BadRequest as e:
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        print(f"/lead failed: {e!r}", file=sys.stderr, flush=True)
        return jsonify({"error": f"An error occurred: {e}"}), 400


@app.route('/play')
def play():
    t_start = time.time()
    try:
        played = request.args.get("played") or ""
        cards = [played[i:i+2].upper() for i in range(0, len(played), 2)]
        # Board over (Seat Robot API): all 52 cards played, or a passed-out auction with nothing played
        if len(cards) > 51:
            return json.dumps({"message": "Game is over, no cards to play", "boardOver": True})
        calls = [c.upper() for c in parse_ctx_to_bids(request.args.get("ctx"))]
        if not cards and len(calls) >= 4 and all(c in ("--", "P", "PASS") for c in calls):
            return json.dumps({"message": "Board passed out, no cards to play", "boardOver": True})

        hand = request_hand("hand")
        dummy = request_hand("dummy")
        if hand == dummy:
            raise BadRequest("Hand and dummy are identical")
        problem = deal_problem(hand, dummy, cards)
        if problem:
            raise BadRequest(f"Not a possible deal: {problem}")
        seat_i, vuln, auction = request_seat_and_auction()
        contract = bidding.get_contract(auction)
        if contract is None:
            raise BadRequest("No contract found - auction context (ctx) is required")
        decl_i = bidding.get_decl_i(contract)
        dummy_i = (decl_i + 2) % 4
        if seat_i == dummy_i:
            raise BadRequest(f"Called as dummy or with wrong dealer / seat {contract}: "
                             "send declarer's seat and hand, with dummy's cards in dummy")
        try:
            cards52 = [deck52.encode_card(c) for c in cards]
        except (ValueError, IndexError):
            raise BadRequest(f"'played' is not a list of cards: {played}")

        # Replay the tricks: who played what, and whose turn it is
        strain_i = bidding.get_strain_i(contract)
        n_done = len(cards52) - len(cards52) % 4
        tricks52 = [cards52[i:i+4] for i in range(0, n_done, 4)]
        current_trick52 = cards52[n_done:]
        played_by = [[] for _ in range(4)]
        leader = (decl_i + 1) % 4
        for trick in tricks52:
            for k, c in enumerate(trick):
                played_by[(leader + k) % 4].append(c)
            leader = (leader + deck52.get_trick_winner_i(trick, (strain_i - 1) % 5)) % 4
        for k, c in enumerate(current_trick52):
            played_by[(leader + k) % 4].append(c)
        to_play = (leader + len(current_trick52)) % 4

        known = {seat_i: hand_cards52(hand), dummy_i: hand_cards52(dummy)}
        for s in range(4):
            for c in played_by[s]:
                if s in known and c not in known[s]:
                    raise BadRequest(f"{deck52.decode_card(c)} was played by {NESW[s]} but is not in that hand")
                holder = next((h for h, own in known.items() if h != s and c in own), None)
                if holder is not None:
                    raise BadRequest(f"{deck52.decode_card(c)} was played by {NESW[s]} but is in {NESW[holder]}'s hand")
        remaining = {s: [c for c in own if c not in played_by[s]] for s, own in known.items()}

        # Declarer plays dummy's cards too
        if to_play == seat_i:
            acting = seat_i
        elif seat_i == decl_i and to_play == dummy_i:
            acting = dummy_i
        else:
            raise BadRequest(f"Not this seat's turn: {NESW[to_play]} is to play")
        cardplayer = (seat_i - decl_i - 1) % 4      # 0 LHO, 2 RHO, 3 declarer, as gameapi.py answers

        # Before the opening lead nobody has seen dummy
        dummy_mask = mask_of(remaining[dummy_i]) if cards52 else 0
        decl_mask = mask_of(remaining[seat_i]) if seat_i == decl_i else 0
        own_mask = dummy_mask if acting == dummy_i else mask_of(remaining[seat_i])
        card_resp = choose(seat_nesw=acting, contract=contract, is_decl_vuln=bool(vuln[decl_i % 2]), vuln=vuln,
                           auction=auction, own_mask=own_mask, dummy_mask=dummy_mask, decl_mask=decl_mask,
                           dummy_visible=bool(cards52), tricks52=tricks52, current_trick52=current_trick52,
                           rng=rng_for(hand, dummy, auction, vuln, played))
        print(f"Play {NESW[acting]} {contract} trick {len(tricks52) + 1}: {card_resp.card.symbol()} in {time.time() - t_start:0.2f} s", flush=True)
        return answer(card_resp, {"player": cardplayer})
    except BadRequest as e:
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        print(f"/play failed: {e!r}", file=sys.stderr, flush=True)
        return jsonify({"error": f"An error occurred: {e}"}), 400


if __name__ == "__main__":
    print(f"BEN cardbot {version} ({models.name}) on {args.host}:{args.port}", flush=True)
    try:
        from waitress import serve
        serve(app, host=args.host, port=args.port, threads=args.threads)
    except ImportError:
        # Without waitress: Flask's own threaded server, fine for testing
        app.run(host=args.host, port=args.port, threaded=True)
