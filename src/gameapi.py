# PyInstaller: a frozen build has no python.exe and no suitc_worker.py on disk,
# so SuitC re-launches *this* exe as its worker (`--suitc-worker <libpath>`).
# Handle that argv first — before the heavy imports and before argparse, which
# would otherwise reject the worker argv with "required: --name, --seat".
import sys
from suitc.suitc_worker import freeze_support as _suitc_freeze_support
_suitc_freeze_support()

import faulthandler
faulthandler.enable()
from gevent import monkey
monkey.patch_all()
import os
import sys
import platform
os.environ['FOR_DISABLE_CONSOLE_CTRL_HANDLER'] = 'T'
# Just disables the warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ["GRPC_VERBOSITY"] = "ERROR"
os.environ["GLOG_minloglevel"] = "2"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["ABSL_MIN_LOG_LEVEL"] = "2"
import logging
import traceback
import util
# Intil fixed in Keras, this is needed to remove a wrong warning
import warnings
warnings.filterwarnings("ignore")

# Set logging level to suppress warnings
logging.getLogger().setLevel(logging.ERROR)

# Configure absl logging to suppress logs
import absl.logging
# Suppress Abseil logs
absl.logging.get_absl_handler().python_handler.stream = open(os.devnull, 'w')
absl.logging.set_verbosity(absl.logging.FATAL)
absl.logging.set_stderrthreshold(absl.logging.FATAL)

import tensorflow as tf
import psutil
import healthlog

from gevent.pywsgi import WSGIServer
import gevent
import signal
import datetime 
import time

from botbidder import BotBid
from botopeninglead import BotLead
from botcardplayer import CardPlayer
from bidding import bidding
from objects import Card, CardResp
import deck52
import binary

# Import PIMC exceptions for fallback handling
try:
    from pimc.PIMC import PIMCNoPlayoutError as PIMCNoPlayoutErrorDeclarer
except ImportError:
    PIMCNoPlayoutErrorDeclarer = None
try:
    from pimc.PIMCDef import PIMCNoPlayoutError as PIMCNoPlayoutErrorDefender
except ImportError:
    PIMCNoPlayoutErrorDefender = None

# Import ACE classes for alternative play engine
try:
    from ace.ACE import ACEDLL
except ImportError:
    ACEDLL = None
try:
    from ace.ACEDef import ACEDefDLL
except ImportError:
    ACEDefDLL = None

import re
from flask import Flask, Response, request, jsonify, abort, g
from flask_cors import CORS
from werkzeug.exceptions import HTTPException
import ipaddress
import json
import logging
from logging.handlers import TimedRotatingFileHandler
from threading import Lock
from nn.timing import ModelTimer
from nn.tf_guard import tf_lock

# Intil fixed in Keras, this is needed to remove a wrong warning
import warnings
warnings.filterwarnings("ignore")

# Set logging level to suppress warnings
logging.getLogger().setLevel(logging.CRITICAL)
# Just disables the warnings
import tensorflow as tf
from nn.opponents import Opponents
from cardbot.role import cardbot_role
from nn.tf_threads import configure_tf_threads
from systems import Systems, UnknownName, carding_description, apply_play_engine, play_engines, default_engine, ENGINES
import copy

from flask_limiter import Limiter
from flask_limiter.util import get_remote_address # Default key function (limits by IP)

import pprint
import argparse
import conf
from ddsolver.ddsrecorder import DDSRecorder
import numpy as np
from sample import Sample
from util import get_play_status, get_singleton, get_possible_cards, calculate_seed, rollout_worlds
from claim import Claimer

dealer_enum = {'N': 0, 'E': 1, 'S': 2, 'W': 3}
from colorama import Fore, Back, Style, init

version = '0.9.0.13'
init()

def handle_exception(e):
    sys.stderr.write(f"{str(e)}\n")
    traceback_str = traceback.format_exception(type(e), e, e.__traceback__)
    traceback_lines = "".join(traceback_str).splitlines()
    file_traceback = []
    for line in reversed(traceback_lines):
        if line.startswith("  File"):
            file_traceback.append(line.strip()) 
    if file_traceback:
        sys.stderr.write(f"{Fore.RED}")
        sys.stderr.write('\n'.join(file_traceback)+'\n')
        sys.stderr.write(f"{Fore.RESET}")

def get_execution_path():
    # Get the directory where the program is started from either PyInstaller executable or the script
    return os.getcwd()

def play_api(dealer_i, vuln_ns, vuln_ew, hands, models, sampler, contract, strain_i, decl_i, auction, play, cardplayer_i, claim, features, verbose, samples_only=False):
    """samples_only (GET /samples): stop where the card would be chosen and return
    ("samples", worlds, None) instead -- worlds a list of (hands N E S W as 4 strings, weight)."""
    
    level = int(contract[0])
    is_decl_vuln = [vuln_ns, vuln_ew, vuln_ns, vuln_ew][decl_i]

    lefty_hand_str = hands[(decl_i + 1) % 4]
    dummy_hand_str = hands[(decl_i + 2) % 4]
    righty_hand_str = hands[(decl_i + 3) % 4]
    decl_hand_str = hands[decl_i]

    pimc = [None, None, None, None]

    # Check if engines are enabled (ACE > PIMC priority)
    ace_use_declaring = getattr(models, 'ace_use_declaring', False)
    ace_use_defending = getattr(models, 'ace_use_defending', False)

    # We should only instantiate the play engine for the position we are playing
    if samples_only:
        pass
    elif ace_use_declaring and cardplayer_i == 3 and ACEDLL is not None:
        declarer = ACEDLL(models, dummy_hand_str, decl_hand_str, contract, is_decl_vuln, sampler, verbose)
        pimc[1] = declarer
        pimc[3] = declarer
        if verbose:
            print("ACE", dummy_hand_str, decl_hand_str, contract)
    elif models.pimc_use_declaring and cardplayer_i == 3:
        from pimc.PIMC import BGADLL
        declarer = BGADLL(models, dummy_hand_str, decl_hand_str, contract, is_decl_vuln, sampler, verbose)
        pimc[1] = declarer
        pimc[3] = declarer
        if verbose:
            print("PIMC", dummy_hand_str, decl_hand_str, contract)
    else:
        pimc[1] = None
        pimc[3] = None

    if samples_only:
        pass
    elif ace_use_defending and (cardplayer_i == 0) and ACEDefDLL is not None:
        pimc[0] = ACEDefDLL(models, dummy_hand_str, lefty_hand_str, contract, is_decl_vuln, 0, sampler, verbose)
        if verbose:
            print("ACE", dummy_hand_str, lefty_hand_str, righty_hand_str, contract)
    elif models.pimc_use_defending and (cardplayer_i == 0):
        from pimc.PIMCDef import BGADefDLL
        pimc[0] = BGADefDLL(models, dummy_hand_str, lefty_hand_str, contract, is_decl_vuln, 0, sampler, verbose)
        if verbose:
            print("PIMC", dummy_hand_str, lefty_hand_str, righty_hand_str, contract)
    else:
        pimc[0] = None

    if samples_only:
        pass
    elif ace_use_defending and (cardplayer_i == 2) and ACEDefDLL is not None:
        pimc[2] = ACEDefDLL(models, dummy_hand_str, righty_hand_str, contract, is_decl_vuln, 2, sampler, verbose)
        if verbose:
            print("ACE", dummy_hand_str, lefty_hand_str, righty_hand_str, contract)
    elif models.pimc_use_defending and (cardplayer_i == 2):
        from pimc.PIMCDef import BGADefDLL
        pimc[2] = BGADefDLL(models, dummy_hand_str, righty_hand_str, contract, is_decl_vuln, 2, sampler, verbose)
        if verbose:
            print("PIMC", dummy_hand_str, lefty_hand_str, righty_hand_str, contract)
    else:
        pimc[2] = None

    card_players = [
        CardPlayer(models, 0, lefty_hand_str, dummy_hand_str, contract, is_decl_vuln, sampler, pimc[0], dds, verbose),
        CardPlayer(models, 1, dummy_hand_str, decl_hand_str, contract, is_decl_vuln, sampler, pimc[1], dds, verbose),
        CardPlayer(models, 2, righty_hand_str, dummy_hand_str, contract, is_decl_vuln, sampler, pimc[2], dds, verbose),
        CardPlayer(models, 3, decl_hand_str, dummy_hand_str, contract, is_decl_vuln, sampler, pimc[3], dds, verbose)
    ]

    # Clear sample cache at start of new hand
    sampler.clear_sample_cache()

    player_cards_played = [[] for _ in range(4)]
    player_cards_played52 = [[] for _ in range(4)]
    shown_out_suits = [set() for _ in range(4)]
    discards = [set() for _ in range(4)]

    leader_i = 0

    tricks = []
    tricks52 = []
    trick_won_by = []

    opening_lead52 = Card.from_symbol(play[0]).code()
    opening_lead = deck52.card52to32(opening_lead52)

    current_trick = [opening_lead]
    current_trick52 = [opening_lead52]

    card_players[0].hand52[opening_lead52] -= 1
    card_i = 0
    deck = x = np.ones((52))
    for trick_i in range(13):
        if trick_i != 0 and verbose:
            print(f"trick {trick_i+1} lead:{leader_i}")

        for player_i in map(lambda x: x % 4, range(leader_i, leader_i + 4)):
            if verbose:
                print('player {}'.format(player_i))
            
            if trick_i == 0 and player_i == 0:
                # To get the state right we ask for the play when using Tf.2X
                if verbose:
                    print('skipping opening lead for ',player_i)
                deck[opening_lead52] -= 1
                for i, card_player in enumerate(card_players):
                    card_player.set_real_card_played(opening_lead52, player_i)
                    card_player.set_card_played(trick_i=trick_i, leader_i=leader_i, i=0, card=opening_lead)
                continue

            card_i += 1
            if card_i >= len(play):
                if claim:
                    claimer = Claimer(verbose, dds)
                    for i in range(52):
                        if deck[i] != 0: 
                            for j in range(4):
                                if card_players[j].hand52[i] != 0:
                                  deck[i] -= 1  
                    #We need to find the missing cards and distribute between the 2 hidden hands
                    canclaim = claimer.claimapi(
                        strain_i=strain_i,
                        player_i=player_i,
                        hands52=[card_player.hand52 for card_player in card_players],
                        n_samples=200,
                        hidden_cards=deck,
                        current_trick=current_trick52
                    )
                    claimedbydeclarer = (player_i == 3) or (player_i == 1)
                    if (claim <= canclaim):
                        # player_i is relative to declarer
                        if claimedbydeclarer:
                            msg = f"Contract: {contract} Accepted declarers claim of {claim} tricks"
                        else:
                            msg = f"Contract: {contract} Accepted opponents claim of {claim} tricks"
                    else:
                        if claimedbydeclarer:
                            msg = f"Declarer claimed {claim} tricks - rejected {canclaim}"
                        else:
                            msg = f"Opponents claimed {claim} tricks - rejected {canclaim}"
                    print(msg)
                    return None, player_i, msg

                assert (player_i == cardplayer_i or (player_i == 1 and cardplayer_i == 3)), f"Cardplay order is not correct {play} {player_i} {cardplayer_i} (or another player to play a card)"
                play_status = get_play_status(card_players[player_i].hand52,current_trick52, strain_i)
                if verbose:
                    print("play_status", play_status)

                if play_status == "Forced" and models.autoplaysingleton and not samples_only:
                    card = get_singleton(card_players[player_i].hand52,current_trick52)
                    card_resp = CardResp(
                        card=Card.from_code(card),
                        candidates=[],
                        samples=[],
                        shape=-1,
                        hcp=-1, 
                        quality=None,
                        who="Forced",
                        claim = -1
                    )
                    return card_resp, player_i, play_status
                # if play status = follow 
                # and all out cards are equal value (like JT9)
                # the play lowest if defending and highest if declaring
                # and a possible trick
                # Perhaps we should make it random
                if play_status == "Follow" and not samples_only:
                    high, low = get_possible_cards(card_players[player_i].hand52,current_trick52)
                    if high != -1:
                        if player_i == 3: 
                            card = high 
                        else: 
                            card = low
                        card_resp = CardResp(
                            card=Card.from_code(card),
                            candidates=[],
                            samples=[],
                            shape=-1,
                            hcp=-1,
                            quality=None,
                            who="Follow", 
                            claim = -1
                        )                        
                        return card_resp, player_i, play_status
                played_cards = [card for row in player_cards_played52 for card in row] + current_trick52
                # No obvious play, so we roll out
                rollout_states, bidding_scores, c_hcp, c_shp, quality, probability_of_occurence, lead_scores, play_scores, logical_play_scores, discard_scores, worlds = sampler.init_rollout_states(trick_i, player_i, card_players, played_cards, player_cards_played, shown_out_suits, discards, features["aceking"], current_trick, opening_lead52, auction, card_players[player_i].hand_str, card_players[player_i].public_hand_str, [vuln_ns, vuln_ew], models, card_players[player_i].get_random_generator())
                assert rollout_states[0].shape[0] > 0, "No samples for DDSolver"
                if samples_only:
                    if cardbot_role(models, player_i, trick_i) in ("own", "alone"):
                        # Cardbot plays this card, so BEN drew nothing (rollout_states is an empty placeholder): the
                        # worlds are cardbot's own. It draws none for a forced card; then BEN's sampler answers.
                        played52 = [[], [], [], []]
                        for p in range(4):
                            played52[(decl_i + p + 1) % 4] += player_cards_played52[p]
                        for i, c in enumerate(current_trick52):
                            played52[(decl_i + (leader_i + i) % 4 + 1) % 4].append(c)
                        ev = card_players[player_i].cardbot_evaluate(trick_i, leader_i, current_trick52, tricks52)
                        worlds = models.cardbot.sampled_deals(ev, played52)
                        if worlds:
                            return "samples", worlds, None
                        rollout_states, bidding_scores = sampler.init_rollout_states_iterative(trick_i, player_i, card_players, played_cards, player_cards_played, shown_out_suits, discards, features["aceking"], current_trick, opening_lead52, auction, card_players[player_i].hand_str, card_players[player_i].public_hand_str, [vuln_ns, vuln_ew], models, card_players[player_i].get_random_generator())[:2]
                        assert rollout_states[0].shape[0] > 0, "No samples for DDSolver"
                    return "samples", rollout_worlds(rollout_states, bidding_scores, player_cards_played52, decl_i, trick_i, current_trick52, leader_i), None
                
                card_players[player_i].check_pimc_constraints(trick_i, rollout_states, quality)

                card_resp =  card_players[player_i].play_card(trick_i, leader_i, current_trick52, tricks52, rollout_states, worlds, bidding_scores, quality, probability_of_occurence, shown_out_suits, play_status, lead_scores, play_scores, logical_play_scores, discard_scores, features)

                card_resp.hcp = c_hcp
                card_resp.shape = c_shp
                if verbose:
                    print(f"{Fore.LIGHTCYAN_EX}")
                    pprint.pprint(card_resp.to_dict(), width=200)
                    print(f"{Fore.RESET}")
            
                return card_resp, player_i, "Calculated"

            card52 = Card.from_symbol(play[card_i]).code()
            # print(play[card_i], card52, card_i, player_i, cardplayer_i)
            deck[card52] -= 1
            card32 = deck52.card52to32(card52)

            for card_player in card_players:
                card_player.set_real_card_played(card52, player_i)
                card_player.set_card_played(trick_i=trick_i, leader_i=leader_i, i=player_i, card=card32)

            current_trick.append(card32)

            current_trick52.append(card52)

            card_players[player_i].set_own_card_played52(card52)
            if player_i == 1:
                for i in [0, 2, 3]:
                    card_players[i].set_public_card_played52(card52)
            if player_i == 3:
                card_players[1].set_public_card_played52(card52)

            # update shown out state
            if card32 // 8 != current_trick[0] // 8:  # card is different suit than lead card
                shown_out_suits[player_i].add(current_trick[0] // 8)
                discards[player_i].add((trick_i,card32))

        # sanity checks after trick completed
        assert len(current_trick) == 4

        # for i in [cardplayer_i] + ([1] if cardplayer_i == 3 else []):
        #     if cardplayer_i == 1:
        #         break
        #     assert np.min(card_player.hand52) == 0, card_player.hand52
        #     assert np.min(card_player.public52) == 0
        #     assert np.sum(card_player.hand52) == 13 - trick_i - 1
        #     assert np.sum(card_player.public52) == 13 - trick_i - 1

        tricks.append(current_trick)
        tricks52.append(current_trick52)

        if models.pimc_use_declaring or models.pimc_use_defending or ace_use_declaring or ace_use_defending:
            for card_player in card_players:
                if isinstance(card_player, CardPlayer) and card_player.pimc:
                    card_player.pimc.reset_trick()

        # initializing for the next trick
        # initialize hands
        for i, card32 in enumerate(current_trick):
            card_players[(leader_i + i) % 4].x_play[:, trick_i + 1, 0:32] = card_players[(leader_i + i) % 4].x_play[:, trick_i, 0:32]
            card_players[(leader_i + i) % 4].x_play[:, trick_i + 1, 0 + card32] -= 1

        # initialize public hands
        for i in (0, 2, 3):
            card_players[i].x_play[:, trick_i + 1, 32:64] = card_players[1].x_play[:, trick_i + 1, 0:32]
        card_players[1].x_play[:, trick_i + 1, 32:64] = card_players[3].x_play[:, trick_i + 1, 0:32]

        for card_player in card_players:
            # initialize last trick
            for i, card32 in enumerate(current_trick):
                card_player.x_play[:, trick_i + 1, 64 + i * 32 + card32] = 1
                
            # initialize last trick leader
            card_player.x_play[:, trick_i + 1, 288 + leader_i] = 1

            # initialize level
            card_player.x_play[:, trick_i + 1, 292] = level

            # initialize strain
            card_player.x_play[:, trick_i + 1, 293 + strain_i] = 1

        # sanity checks for next trick
        # for i in [cardplayer_i] + ([1] if cardplayer_i == 3 else []):
        #     if cardplayer_i == 1:
        #         break
        #     assert np.min(card_player.x_play[:, trick_i + 1, 0:32]) == 0
        #     assert np.min(card_player.x_play[:, trick_i + 1, 32:64]) == 0
        #     assert np.sum(card_player.x_play[:, trick_i + 1, 0:32], axis=1) == 13 - trick_i - 1
        #     assert np.sum(card_player.x_play[:, trick_i + 1, 32:64], axis=1) == 13 - trick_i - 1

        trick_winner = (leader_i + deck52.get_trick_winner_i(current_trick52, (strain_i - 1) % 5)) % 4
        trick_won_by.append(trick_winner)


        if trick_winner % 2 == 0:
            card_players[0].n_tricks_taken += 1
            card_players[2].n_tricks_taken += 1
            if models.pimc_use_defending or ace_use_defending:
                if isinstance(card_players[0], CardPlayer) and card_players[0].pimc:
                    card_players[0].pimc.update_trick_needed()
                if isinstance(card_players[2], CardPlayer) and card_players[2].pimc:
                    card_players[2].pimc.update_trick_needed()
        else:
            card_players[1].n_tricks_taken += 1
            card_players[3].n_tricks_taken += 1
            if models.pimc_use_declaring or ace_use_declaring:
                if isinstance(card_players[3], CardPlayer) and card_players[3].pimc:
                    card_players[3].pimc.update_trick_needed()

        if verbose:
            print('trick52 {} cards={}. won by {}'.format(trick_i+1, list(map(deck52.decode_card, current_trick52)), trick_winner))

        # update cards shown
        for i, card32 in enumerate(current_trick):
            player_cards_played[(leader_i + i) % 4].append(card32)
        
        for i, card in enumerate(current_trick52):
            player_cards_played52[(leader_i + i) % 4].append(card)

        leader_i = trick_winner
        current_trick = []
        current_trick52 = []

# Custom function to convert string to boolean
def str_to_bool(value):
    if value.lower() in ['true', '1', 't', 'y', 'yes']:
        return True
    elif value.lower() in ['false', '0', 'f', 'n', 'no']:
        return False
    raise ValueError("Invalid boolean value")

# Query parameters arrive as strings, so `if request.args.get("details")` is true
# for details=false too. Only an explicit true value counts; absent means False.
def query_flag(name):
    value = request.args.get(name)
    return value is not None and value.strip().lower() in ['true', '1', 't', 'y', 'yes']


from api_parse import BadRequest, create_auction, parse_ctx_to_bids, parse_vuln, hand_problem, deal_problem, parse_matchtype


def require_args(*names):
    """The named query parameters; a missing one is the caller's error, named in the answer."""
    for name in names:
        if request.args.get(name) is None:
            raise BadRequest(f"Missing '{name}' parameter")
    return [request.args.get(name) for name in names]


def as_bool(value):
    """A flag that may arrive as a bool or as the text 'True'/'False'."""
    return value.strip().lower() == 'true' if isinstance(value, str) else bool(value)


def build_info():
    """What a client records about the answering server (Seat Robot API, GET /)."""
    info = {"engine": "BEN", "version": version}
    try:
        # A baked image notes the commit it was built from next to the source tree
        with open(os.path.join(os.path.dirname(config_path), ".ben_sha")) as f:
            sha = f.read().strip()
        if sha:
            info["build"] = f"{sha[:8]} {models.name}".strip()
    except OSError:
        pass
    return info



random = True
# For some strange reason parameters parsed to the handler must be an array
board_no = []
seed = None
board_no.append(0) 

# Get the path to the config file
config_path = get_execution_path()
    
parser = argparse.ArgumentParser(description="Game API")
parser.add_argument("--host", default="localhost", help="Hostname for appserver")
parser.add_argument("--config", default=f"{config_path}/config/default_api.conf", help="Filename for configuration")
parser.add_argument("--opponent", default="", help="Filename for configuration pf opponents")
parser.add_argument("--verbose", type=str_to_bool, default=False, help="Output samples and other information during play")
parser.add_argument("--port", type=int, default=8085, help="Port for appserver")
parser.add_argument("--record", type=str_to_bool, default=True, help="Recording of responses")
parser.add_argument("--seed", type=int, default=42, help="Seed for random")
parser.add_argument("--matchpoint", type=str_to_bool, default=None, help="Playing match point")
parser.add_argument("--nolimit", type=str_to_bool, default=False, help="Removed limit on number of requests to the API")
parser.add_argument("--allowed-hosts", type=str, default=None, help="Comma-separated list of allowed Host header values (e.g. 'localhost,ben,myhost.example.com'). Default: localhost,127.0.0.1. Use \"*\" to allow all hosts.")
parser.add_argument("--trusted-proxies", type=str, default="", help="Comma-separated addresses or networks of reverse proxies in front of this server (e.g. '127.0.0.1,::1' for a proxy or tunnel on the same machine). Only requests from these may name the visitor in CF-Connecting-IP or X-Forwarded-For, which the rate limits then use. Default: none, the headers are ignored.")
parser.add_argument("--ddsrecord", default=None, help="Record every DDS call to this file for later benchmarking with ddsreplay.py (.gz compresses; a directory gets one file per process). Records are not tagged with a board here - requests are served concurrently.")

args = parser.parse_args()

# Before any DDSolver is built, so nothing is missed.
DDSRecorder.configure(args.ddsrecord)

configfile = args.config
opponentfile = args.opponent
verbose = args.verbose
port = args.port
record = args.record
matchpoint = args.matchpoint
seed = args.seed
nolimit = args.nolimit

np.set_printoptions(precision=2, suppress=True, linewidth=200)

print(f"{Fore.CYAN}{datetime.datetime.now():%Y-%m-%d %H:%M:%S} gameapi.py - Version {version}{Fore.RESET}")
if util.is_pyinstaller_executable():
    print(f"Running inside a PyInstaller-built executable. {platform.python_version()}")
else:
    print(f"Running in a standard Python environment: {platform.python_version()}")

print(f"Python version: {sys.version}{Fore.RESET} {verbose}")

if sys.platform == 'win32':
    # Print the PythonNet version
    sys.stderr.write(f"PythonNet: {util.get_pythonnet_version()}\n") 
    sys.stderr.write(f"{util.check_dotnet_version()}\n") 

# Try to fetch Keras version or handle older TensorFlow versions
try:
    keras_version = tf.keras.__version__
except AttributeError:
    keras_version = "Not integrated with TensorFlow"
    configfile = configfile.replace("default.conf", "TF1.x/default_tf1x.conf")

# Write to stderr
sys.stderr.write(f"Loading TensorFlow {tf.__version__} - Keras version: {keras_version}\n")
# Stop with an explanation if this Python has a TensorFlow/Keras the models cannot load in
from version_check import check_tf_keras
check_tf_keras(tf.__version__, keras_version)
sys.stderr.write(f"NumPy Version : {np.__version__}\n")

configuration = conf.load(configfile)

try:
    if (configuration["models"]['tf_version'] == "2"):
        from nn.models_tf2 import Models
    else: 
        # Default to version 1. of Tensorflow
        from nn.models_tf2 import Models
except KeyError:
        # Default to version 1. of Tensorflow
        from nn.models_tf2 import Models

print("Config:", configfile)
configure_tf_threads(configuration)
if opponentfile != "":
    # Override with information from opponent file
    print("Opponent:", opponentfile)
    configuration.read(opponentfile)
    opponents = Opponents.from_conf(configuration, util.ben_home(config_path))
    sys.stderr.write(f"Expecting opponent: {opponents.name}\n")

# Loaded once, after the opponent file has been merged into the configuration
models = Models.from_conf(configuration, util.ben_home(config_path), verbose)

# Enable model timing for performance analysis
ModelTimer.enabled = True

if verbose:
    print("Loading sampler")
# Never used directly by a request: each takes sampler.for_request(), so it can change it
shared_sampler = Sample.from_conf(configuration, verbose)

if models.use_bba:
    print("Using BBA for bidding")
else:
    print("Model:   ", os.path.basename(models.bidder_model.model_path))
    print("Opponent:", os.path.basename(models.opponent_model.model_path))

if matchpoint is not None:
    models.matchpoint = matchpoint

if models.matchpoint:
    print("Matchpoint mode on")
else:
    print("Playing IMPS mode")

# The systems a request may ask for (ourSystem/theirSystem/ourCarding/theirCarding)
systems_file = os.path.join(config_path, "config", "systems.conf")
if os.path.isfile(systems_file):
    systems = Systems.load(systems_file, configuration, models, util.ben_home(config_path), verbose)
    print("Systems: ", ", ".join(systems.capabilities()["readsSystems"]))
else:
    systems = None
    print(f"No {systems_file}, so requests cannot choose a system")

# What GET / answers as `preferred` when the caller names the session (Seat Robot API section 4):
# optional, beside systems.conf. Without it: our defaults, and the opponents read with the system
# their name names (Systems.preferred).
preferred_conf = None
preferred_file = os.path.join(config_path, "config", "preferred.conf")
if systems and os.path.isfile(preferred_file):
    from configparser import ConfigParser
    preferred_conf = ConfigParser()
    preferred_conf.read(preferred_file)
    print("Preferred:", ", ".join(preferred_conf.sections()))

def request_models():
    """The shared models with this request's scoring, systems and carding applied
    to a copy, so one request cannot change what another one plays."""
    this_request = systems.for_request(models, request.args) if systems else copy.copy(models)
    apply_play_engine(this_request, request.args.get("playEngine"))
    requested_mp = parse_matchtype(request.args)
    if requested_mp is not None:
        this_request.matchpoint = requested_mp
    return this_request

if models.use_bba or models.use_bba_to_count_aces or models.consult_bba or models.use_bba_rollout:
    from bba.BBA import BBABotBid
    bot = BBABotBid(None, None, None, None, None, None, None, None)
    print(f"BBA enabled. Version {bot.version()}")    

if models.use_suitc:
    from suitc.SuitC import SuitCLib
    suitc = SuitCLib(verbose)
    print(f"SuitC enabled. Version {suitc.version()}")

if models.pimc_use_declaring or models.pimc_use_defending:
    from pimc.PIMC import BGADLL
    from pimc.PIMCDef import BGADefDLL
    if BGADLL.get_dll() is not None:
        pimc = BGADLL(None, None, None, None, None, None, None)
        pimcdef = BGADefDLL(None, None, None, None, None, None, None, None)
        print(f"PIMC enabled. Version {pimc.version()} DDS: {pimc.dds_backend()}")
        print(f"PIMCDef enabled. Version {pimcdef.version()}")
    else:
        print("PIMC/PIMCDef disabled (BGADLL not available for this platform)")
        models.pimc_use_declaring = False
        models.pimc_use_defending = False

# ACE (Ace.dll) is only supported on Windows - its DDS backend (libbcalcdds)
# has no Linux/macOS build. Disable it elsewhere so PIMC is used instead.
if sys.platform != 'win32' and (getattr(models, 'ace_use_declaring', False) or getattr(models, 'ace_use_defending', False)):
    print("ACE is only supported on Windows - disabling ACE on this platform (PIMC will be used instead).")
    models.ace_use_declaring = False
    models.ace_use_defending = False

if getattr(models, 'ace_use_declaring', False) or getattr(models, 'ace_use_defending', False):
    from ace.ACE import ACEDLL
    ace = ACEDLL(None, None, None, None, None, None, None)
    from ace.ACEDef import ACEDefDLL
    acedef = ACEDefDLL(None, None, None, None, None, None, None, None)
    print(f"ACE enabled. Version {ace.version()}")
    print(f"ACEDef enabled. Version {acedef.version()}")

from ddsolver.ddsolver import DDSolver
dds_max_threads = configuration.getint('dds', 'dds_max_threads', fallback=0)
dds = DDSolver(max_threads=dds_max_threads)
print(f"DDSolver enabled. Version {dds.version()} Max threads {dds_max_threads}")

log_file_path = os.path.join(config_path, 'logs')
if not os.path.exists(log_file_path):
    os.makedirs(log_file_path)
    print(f"Directory '{log_file_path}' created.")

print(f"Setting seed = {seed}")
np.random.seed(seed)
tf.random.set_seed(seed)

host = args.host
print(f'http://{host}:{port}/')

app = Flask(__name__)
CORS(app) 

# Behind a reverse proxy the web pages call the API as /gameapi/<port>/bid,
# on the page's own origin (see frontend/wsurl.js), and the proxy routes that
# path here unchanged. Drop the prefix so the routes below match.
class StripProxyPrefix:
    prefix = re.compile(r"^/gameapi/\d+(?=/|$)")

    def __init__(self, wsgi_app):
        self.wsgi_app = wsgi_app

    def __call__(self, environ, start_response):
        path = environ.get("PATH_INFO", "")
        stripped = self.prefix.sub("", path, count=1)
        if stripped != path:
            environ["PATH_INFO"] = stripped or "/"
        return self.wsgi_app(environ, start_response)

app.wsgi_app = StripProxyPrefix(app.wsgi_app)

def parse_trusted_proxies(text):
    """The networks named by --trusted-proxies: addresses or CIDR blocks, comma separated."""
    networks = []
    for item in (text or "").strip().strip('\'"').split(","):
        item = item.strip().strip('\'"')
        if not item:
            continue
        try:
            networks.append(ipaddress.ip_network(item, strict=False))
        except ValueError:
            sys.exit(f"--trusted-proxies: '{item}' is not an IP address or network")
    return networks

TRUSTED_PROXIES = parse_trusted_proxies(args.trusted_proxies)
if TRUSTED_PROXIES:
    print(f"Visitor address taken from CF-Connecting-IP / X-Forwarded-For when the request comes from: {', '.join(map(str, TRUSTED_PROXIES))}")

def is_trusted_proxy(address):
    try:
        addr = ipaddress.ip_address(address)
    except ValueError:
        return False
    return any(addr in network for network in TRUSTED_PROXIES)

def client_address():
    """The visitor's address. Behind a reverse proxy the socket peer is the
    proxy, a loopback or private address, which would exempt every visitor
    from rate limiting and put them all in one bucket; the proxy names the
    visitor in a header.

    The headers are believed only when the request comes from a proxy named
    by --trusted-proxies: anyone who reaches the port directly could otherwise
    send X-Forwarded-For: 127.0.0.1 and skip the limits. With no trusted proxy
    set (the default) the headers are ignored."""
    peer = request.remote_addr or ""
    if not is_trusted_proxy(peer):
        return peer
    cf = request.headers.get("CF-Connecting-IP", "").strip()
    if cf:
        return cf
    # Each proxy appends the address it received the request from, so the
    # entries a client wrote itself come first. Walk back from the right past
    # our own proxies; the first address that is not one is the visitor.
    hops = [h.strip() for h in request.headers.get("X-Forwarded-For", "").split(",") if h.strip()]
    for hop in reversed(hops):
        if not is_trusted_proxy(hop):
            return hop
    return hops[0] if hops else peer

# --- Configure Flask-Limiter ---
def is_internal_request():
    """Exempt internal requests from rate limiting (localhost and private networks)"""
    remote_addr = client_address()
    if remote_addr == 'localhost':
        return True
    try:
        addr = ipaddress.ip_address(remote_addr)
    except ValueError:
        return False
    # is_private covers 10/8, 192.168/16 and all of 172.16/12 - so any Docker
    # network, not just the default bridge; is_loopback covers 127.0.0.1 and ::1.
    return addr.is_loopback or addr.is_private

limiter = Limiter(
    app=app,
    key_func=client_address,  # Limits based on the visitor's IP address
    default_limits=["20000 per day", "5000 per hour", "100 per minute"],
    # Only /play and /bids name the exemption themselves, so without this /bid
    # and /lead keep counting against the daily cap even on loopback - which a
    # long robot match reaches. --nolimit switches the limiter off entirely.
    default_limits_exempt_when=is_internal_request,
    enabled=not nolimit
    # storage_uri="memory://" # Default, suitable for single-process test server.
                               # For production with multiple workers, use Redis or Memcached:
                               # "redis://localhost:6379"
)
# Initialize the lock
model_lock_bid = Lock()
model_lock_play = Lock()
# Set up logging
class PrefixedTimedRotatingFileHandler(TimedRotatingFileHandler):
    def __init__(self, prefix, when='midnight', interval=1, backupCount=0):
        self.prefix = prefix
        filename = self.get_filename()
        super().__init__(filename, when, interval, backupCount)

    def get_filename(self):
        date_str = datetime.datetime.now().strftime('%Y-%m-%d')
        return f"{self.prefix}-{host}-{port}-{date_str}.log"

    def doRollover(self):
        self.stream.close()
        self.baseFilename = self.get_filename()
        self.mode = 'a'
        self.stream = self._open()
        self.rolloverAt = self.computeRollover(int(time.time()))


def get_random_generator(hand):
    hash_integer  = calculate_seed(hand)         
    return np.random.default_rng(hash_integer)

def replace_x(input_str, rng, dummy, cards, n_cards):
    # The highest spot card the 'x' stands for: 7 with 32 cards (A-8 shown), 9 with 24 (A-T)
    top_spot = 15 - (n_cards // 4)
    # Function to replace 'x' in a section with unique digits
    def replace_in_section(suit, section, dummy, cards):
        # Spots already placed: played to a trick, in dummy, or named in this hand
        digits_used = set(char for char in section + dummy if char.isdigit())
        for card in cards:
            if card[0] == "SHDC"[suit] and card[1].isdigit():
                digits_used.add(card[1])
        free = [str(d) for d in range(2, top_spot + 1) if str(d) not in digits_used]
        result = []
        for char in section:
            if char == 'X':
                if not free:
                    raise ValueError(f"No spot card left for the x in {'SHDC'[suit]} {section}")
                # A random spot not already used in this suit
                digit = free.pop(int(rng.integers(0, len(free))))
                result.append(digit)
            else:
                result.append(char)
        
        return ''.join(result)

    # Split the input into sections by '.'
    sections = input_str.split('.')
    dummy_sections = dummy.split('.')
    # Replace 'x' in each section using the corresponding dummy section and pass the index
    replaced_sections = [
        replace_in_section(index, section, dummy_section, cards) 
        for index, (section, dummy_section) in enumerate(zip(sections, dummy_sections))
    ]    
    # Join the sections back with '.'
    return '.'.join(replaced_sections)

# Set up logging
log_handler = PrefixedTimedRotatingFileHandler(prefix='logs/gameapi', when="midnight", interval=1)
log_handler.setLevel(logging.INFO)
formatter = logging.Formatter('%(asctime)s %(levelname)s %(message)s')
log_handler.setFormatter(formatter)

logger = logging.getLogger(__name__)
logger.addHandler(log_handler)
logger.setLevel(logging.INFO)
logger.propagate = False  # Prevent log messages from going to the root logger

# Request timing, memory and hang reports in logs/gameapi-<host>-<port>-health-<date>.log
healthlog.start(f"logs/gameapi-{host}-{port}")

# Allowed hosts validation.
# Requests with a Host header not in this set are rejected with HTTP 444 (silent drop).
# When running in Docker, the container name (e.g. 'ben') is used as the hostname,
# so it must be included here. Use --allowed-hosts to customize, or '*' to allow all.
DEFAULT_ALLOWED_HOSTS = {'localhost', '127.0.0.1'}

# Windows cmd does not remove single quotes, so --allowed-hosts '*' arrives as "'*'".
# Strip stray quotes so the bash-style examples work on every shell.
allowed_hosts_arg = (args.allowed_hosts or '').strip().strip('\'"')
if allowed_hosts_arg == '*':
    ALLOWED_HOSTS = None  # None means allow all
elif allowed_hosts_arg:
    ALLOWED_HOSTS = set(h.strip().strip('\'"') for h in allowed_hosts_arg.split(','))
    ALLOWED_HOSTS.discard('')
else:
    ALLOWED_HOSTS = DEFAULT_ALLOWED_HOSTS

class SilentAbort(HTTPException):
    code = 444  # Non-standard code to terminate without response
    description = "No Response"

def log_request_info():
    # Get the host from the request headers
    host = request.headers.get("Host", "").split(':')[0]  # Ignore port number if present
    # Check if the host is allowed (ALLOWED_HOSTS=None means all hosts allowed)
    if ALLOWED_HOSTS is not None and host not in ALLOWED_HOSTS:
        logger.warning(f"Rejected request from host '{host}' - not in ALLOWED_HOSTS. "
                       f"Use --allowed-hosts to add it, or --allowed-hosts '*' to allow all.")
        raise SilentAbort()  # Terminates connection with HTTP 444
    # --- Get the Referer header ---
    # Use .get() with a default value in case the header is not present
    referrer = request.headers.get("Referer", "None") # Use "None" or "" or None as default

    # Log method, URL, and Referer
    # You can format this however you like
    logger.info(f"Request: {request.method} {request.url} Referer: {referrer}")

    # Log POST body (unchanged from your original)
    if request.method == "POST":
        # Consider potential security implications and size of logging raw body data
        try:
            # Decoding might fail if data isn't valid UTF-8, handle potential errors
            # Also consider limiting the size logged
            body_data = request.get_data(as_text=True)
            max_log_len = 500 # Limit logged body size
            logged_body = body_data[:max_log_len] + ('...' if len(body_data) > max_log_len else '')
            logger.info(f"Body: {logged_body}")
        except Exception as e:
            logger.warning(f"Could not decode or log request body: {e}")
            # Fallback to logging raw bytes info if needed
            raw_body = request.get_data()
            logger.info(f"Body (raw bytes, size): {len(raw_body)}")

def log_memory_usage():
    # Get system memory info
    virtual_memory = psutil.virtual_memory()
    available_memory = virtual_memory.available / (1024 ** 2)  # Convert bytes to MB
    print(f"Available memory before request: {available_memory:.2f} MB")

@app.before_request
def log_request_and_memory_info():
    log_request_info()  # Call the request logging function
    #log_memory_usage()  # Call the memory usage logging function

@app.after_request
def log_response_info(response):
    if response.status == 444:  # SilentAbort code, ignore status
        return response
    logger.info(f"Response body: {response.status} {response.get_data()}")
    # Get system memory info
    virtual_memory = psutil.virtual_memory()
    available_memory = virtual_memory.available / (1024 ** 2)  # Convert bytes to MB
    print(f"Available memory after request: {available_memory:.2f} MB")
    return response

# Graceful stop for containers. As PID 1 in a container Python ignores SIGTERM, so
# `docker stop` waited and then killed the process, losing any request in progress.
# Now SIGTERM closes the listening socket, the requests in progress finish (at most
# BEN_STOP_GRACE_SECONDS), and the process exits. Idea from grand-slam-bridge (PR #199).
STOP_GRACE_SECONDS = float(os.getenv('BEN_STOP_GRACE_SECONDS', '25'))
requests_in_flight = 0
stopping = False

@app.before_request
def count_request_in():
    global requests_in_flight
    g.counted_in_flight = True
    requests_in_flight += 1
    g.health_id = healthlog.request_started(request.method, request.url)

@app.after_request
def keep_status_for_health_log(response):
    g.health_status = response.status_code
    return response

@app.teardown_request
def count_request_out(exc=None):
    global requests_in_flight
    if g.pop('counted_in_flight', False):
        requests_in_flight -= 1
    if 'health_id' in g:
        status = g.pop('health_status', None) or ('error' if exc else None)
        line = healthlog.request_finished(g.pop('health_id'), status)
        if line:
            logger.info(line)

@app.after_request
def close_connection_when_stopping(response):
    # A kept-alive connection would otherwise bring the client back to this process
    if stopping:
        response.headers['Connection'] = 'close'
    return response

def stop_taking_requests(http_server):
    global stopping
    if not stopping:
        stopping = True
        print(f"Stop signal: no new connections, waiting for {requests_in_flight} request(s) in progress", flush=True)
        http_server.close()  # serve_forever() returns

def wait_for_requests_in_flight():
    deadline = time.time() + STOP_GRACE_SECONDS
    idle_since = None
    # A request accepted just before the signal may not be counted yet, so require 0.5 s idle
    while time.time() < deadline:
        if requests_in_flight > 0:
            idle_since = None
        elif idle_since is None:
            idle_since = time.time()
        elif time.time() - idle_since >= 0.5:
            break
        gevent.sleep(0.05)
    print(f"Stopped with {requests_in_flight} request(s) in progress", flush=True)


@app.route('/')
def home():
    # Seat Robot API: the names this server accepts in ourSystem/theirSystem/ourCarding/theirCarding
    result = {"name": models.name}
    result.update(build_info())
    result["default_model"] = model_name()
    if systems:
        result.update(systems.capabilities())
    # BEN's own: the card-play engines a request may choose with playEngine
    result["playEngines"] = {name: ENGINES[name] for name in play_engines(models)}
    result.setdefault("defaults", {})["playEngine"] = default_engine(models)
    # GET /cc and GET /carding: what BEN plays, for the caller to compare with its own files
    result["cc"] = True
    result["carding"] = True
    # The session a caller asks about (GET /?eventType=daily|match&event=..&partner=..&opponents=..):
    # the cards we would like for it. Not on a plain GET /.
    event_type = (request.args.get("eventType") or "").strip()
    if event_type and systems:
        result["preferred"] = systems.preferred(event_type, request.args.get("opponents"), preferred_conf)
    # GET /samples: the worlds the sampler deals for a seat
    result["samples"] = True
    # GET /explain: what each call of an auction means in each side's system, without a hand
    result["explain"] = True
    # Seat Robot API parts BEN does not implement, stated rather than left out (a flag left out is read as
    # false but flagged): who sits where, explanations without the alert marker, dummy progress, match start/end,
    # how BEN read each earlier call of the auction
    result["players"] = False
    result["manualAlerts"] = False
    result["dummyProgress"] = False
    result["match"] = False
    result["readings"] = False
    return jsonify(result)


def model_name(args=None):
    """The Seat Robot API's `model`: which engine, build and system answered, e.g.
    "BENCB 0.9.0.13 BEN-21GF". The engine is the request's playEngine, else the server's default;
    the system the request's ourSystem, else the server's default (the configuration's name when
    the server has no systems.conf)."""
    args = args if args is not None else {}
    engine = (args.get("playEngine") or "").strip().upper() or default_engine(models)
    asked = (args.get("ourSystem") or "").strip()
    if systems:
        system = systems.display_name(asked) if asked else systems.defaults.get("ourSystem") or models.name
    else:
        system = asked.upper() or models.name
    return f"{engine} {version} {system}"


@app.after_request
def add_model_to_answer(response):
    # Every /bid, /lead and /play answer names the model (Seat Robot API, optional `model`)
    if request.path in ("/bid", "/lead", "/play") and response.status_code == 200:
        try:
            body = json.loads(response.get_data(as_text=True))
        except ValueError:
            return response
        if isinstance(body, dict) and "model" not in body and "error" not in body:
            body["model"] = model_name(request.args)
            response.set_data(json.dumps(body))
    return response


@app.route('/cc')
def convention_card():
    """Seat Robot API, GET /cc?system=<name>: the BBA card (.bbsa) of a system BEN plays."""
    name = request.args.get("system")
    if systems:
        path = systems.convention_card(name)
    else:
        # No systems.conf: BEN plays only its configuration's card
        path = os.path.join(util.ben_home(config_path), models.bba_our_cc) if models.bba_our_cc and not name else None
    if not path or not os.path.isfile(path):
        plays = [s for s in systems.capabilities()["playsSystems"]] if systems else []
        return jsonify(error=f"No convention card for system '{name}'" + (f". This server plays: {', '.join(plays)}" if plays else "")), 404
    with open(path, encoding="utf-8", errors="replace") as f:
        return Response(f.read(), mimetype="text/plain")


@app.route('/carding')
def carding_card():
    """Seat Robot API, GET /carding?carding=<name>: BEN's leads and signals as JSON."""
    name = request.args.get("carding")
    if systems:
        body = systems.carding(name, models)
    else:
        body = carding_description(models.name, models.lead_from_pips_nt, models.lead_from_pips_suit) if not name else None
    if body is None:
        cardings = systems.capabilities()["cardings"] if systems else []
        return jsonify(error=f"Unknown carding '{name}'" + (f". This server knows: {', '.join(cardings)}" if cardings else "")), 404
    return jsonify(body)

@app.errorhandler(UnknownName)
def unknown_name_handler(e):
    return jsonify(error=str(e)), 400

@app.errorhandler(BadRequest)
def bad_request_handler(e):
    return jsonify(error=str(e)), 400

@app.route('/bid')
def bid():
    try:
        t_start = time.time()
        sampler = shared_sampler.for_request()
        if request.args.get("dealno") or request.args.get("board"):
            dealno = request.args.get("dealno") or request.args.get("board")
            dealno = "{}-{}".format(dealno, datetime.datetime.now().strftime("%Y-%m-%d"))    
        else:
            dealno = "-{}".format(datetime.datetime.now().strftime("%Y-%m-%d"))  
        # This request's scoring, systems and carding, on a copy of the shared models
        models = request_models()
        mp = models.matchpoint
        details = query_flag("details")
        # First we extract our hand
        require_args("hand", "seat", "dealer")
        hand = request.args.get("hand").replace('_','.').upper()
        if 'X' in hand:
            if '8' in hand or '9' in hand:
                hand = replace_x(hand,get_random_generator(hand), "...", [], models.n_cards_play)
            else:
                hand = replace_x(hand,get_random_generator(hand), "...", [], models.n_cards_bidding)
        problem = hand_problem(hand)
        if problem:
            raise BadRequest(f"Not a hand: {problem}")
        seat = request.args.get("seat")
        # Vulnerability (absolute format: None, NS, EW, All/Both)
        v = request.args.get("vul")
        vuln = parse_vuln(v)
        # And finally the bidding, where we deduct dealer and our position
        dealer = request.args.get("dealer")
        dealer_i = dealer_enum[dealer]
        position_i = dealer_enum[seat]
        ctx = request.args.get("ctx")
        bids = parse_ctx_to_bids(ctx)
        auction = create_auction(bids, dealer_i)
        if bidding.auction_over(auction):
            result = {"message":"Bidding is over"}
            print(result)
            return json.dumps(result)

        if verbose:
            print("Hand: ",hand)
            print("Vuln: ",vuln)
            print("Dealer: ",dealer)
            print("Seat: ",seat)
            print("Auction: ",auction)
        if models.use_bba:
            from bba.BBA import BBABotBid
            hint_bot = BBABotBid(models.bba_our_cc, models.bba_their_cc, position_i, hand, vuln, dealer_i, mp, verbose)
            explanations = None
        else:

            hint_bot = BotBid(vuln, hand, models, sampler, position_i, dealer_i, dds, False, verbose)
            explanations, bba_controlled, preempted = hint_bot.explain_auction(auction)
            hint_bot.bba_is_controlling = bba_controlled
        with model_lock_bid:
            bid = hint_bot.bid(auction)

        result = bid.to_dict()
        if not details:
            if "candidates" in result: del result["candidates"]
            if "samples" in result: del result["samples"]
            if "shape" in result: del result["shape"]
            if "hcp" in result: del result["hcp"]
        else:
            result["explanations"] = explanations

        # Add explanation for the recommended bid
        try:
            auction_with_bid = auction + [bid.bid]
            if models.use_bba:
                explanation, alert = hint_bot.explain_last_bid(auction_with_bid)
            else:
                explanation, alert = hint_bot.bbabot.explain_last_bid(auction_with_bid)
            result["explanation"] = explanation
            # A JSON boolean: the text "False" is truthy to a JavaScript client
            result["alert"] = as_bool(alert)
            # Also add explanation to the top candidate
            if "candidates" in result and len(result["candidates"]) > 0:
                result["candidates"][0]["explanation"] = explanation
                result["candidates"][0]["alert"] = as_bool(alert)
        except Exception as e:
            if verbose:
                print(f"Could not get explanation for bid: {e}")

        if record: 
            calculations = {"hand":hand, "vuln":vuln, "dealer":dealer, "seat":seat, "auction":auction, "bid":bid.to_dict()}
            logger.info(f"Calculations bid: {json.dumps(calculations)}")
        print(f'Request took {(time.time() - t_start):0.2f} seconds')
        return json.dumps(result)
    except BadRequest as e:
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        handle_exception(e)
        error_message = "An error occurred: {}".format(str(e))
        return jsonify({"error": error_message}), 400  # HTTP status code 500 for internal server error

@app.route('/lead')
def lead():
    try:
        t_start = time.time()
        sampler = shared_sampler.for_request()
        if request.args.get("dealno") or request.args.get("board"):
            dealno = request.args.get("dealno") or request.args.get("board")
            dealno = "{}-{}".format(dealno, datetime.datetime.now().strftime("%Y-%m-%d"))    
        else:
            dealno = "-{}".format(datetime.datetime.now().strftime("%Y-%m-%d"))   
        # This request's scoring, systems and carding, on a copy of the shared models
        models = request_models()
        mp = models.matchpoint
        # First we extract our hand and seat
        require_args("hand", "seat", "dealer")
        hand = request.args.get("hand").replace('_','.').upper()
        details = query_flag("details")
        if 'X' in hand:
            if '8' in hand or '9' in hand:
                hand = replace_x(hand,get_random_generator(hand), "...", [], models.n_cards_play)
            else:
                hand = replace_x(hand,get_random_generator(hand), "...", [], models.n_cards_bidding)
            print(hand)
        problem = hand_problem(hand)
        if problem:
            raise BadRequest(f"Not a hand: {problem}")
        seat = request.args.get("seat")
        # Vulnerability (absolute format: None, NS, EW, All/Both)
        v = request.args.get("vul")
        vuln = parse_vuln(v)
        # And finally the dealer and bidding
        dealer = request.args.get("dealer")
        dealer_i = dealer_enum[dealer]
        position = dealer_enum[seat]
        ctx = request.args.get("ctx")
        bids = parse_ctx_to_bids(ctx)
        auction = create_auction(bids, dealer_i)
        contract = bidding.get_contract(auction)
        if contract is None:
            result = {"error": "No contract found - auction context (ctx) is required"}
            return json.dumps(result), 400
        decl_i = bidding.get_decl_i(contract)
        if "NESW"[(decl_i + 1) % 4] != seat:
            raise BadRequest(f"Not this player to lead: the contract is {contract}, so {'NESW'[(decl_i + 1) % 4]} leads")

        # Allow verbose to be enabled per-request via query parameter
        request_verbose = request.args.get("verbose", "").lower() in ("true", "1", "yes")
        effective_verbose = verbose or request_verbose

        # Find ace and kings
        aceking = {}
        if models.use_bba_to_count_aces:
            from bba.BBA import BBABotBid
            bba_bot = BBABotBid(models.bba_our_cc, models.bba_their_cc, position, hand, vuln, dealer_i, models.matchpoint, effective_verbose)
            aceking = bba_bot.find_aces(auction)
            if verbose:
                bba_bot.get_sample(auction)

        hint_bot = BotLead(vuln, hand, models, sampler, position, dealer_i, dds, effective_verbose)
        with model_lock_play:
            card_resp = hint_bot.find_opening_lead(auction, aceking)
        user = request.args.get("user")
        #card_resp.who = user
        print("Leading:", card_resp.card.symbol())
        result = card_resp.to_dict()
        if not details:
            if "candidates" in result: del result["candidates"]
            if "samples" in result: del result["samples"]
            if "shape" in result: del result["shape"]
            if "hcp" in result: del result["hcp"]
        if record: 
            calculations = {"hand":hand, "vuln":vuln, "dealer":dealer, "seat":seat, "auction":auction,  "lead":result}
            logger.info(f"Calculations lead: {json.dumps(calculations)}")
        print(f'Request took {(time.time() - t_start):0.2f} seconds')
        return json.dumps(result)
    except BadRequest as e:
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        handle_exception(e)
        error_message = "An error occurred: {}".format(str(e))
        return jsonify({"error": error_message}), 400  # HTTP status code 500 for internal server error


@app.route('/play')
@limiter.limit("10000/hour;100/minute", exempt_when=is_internal_request)
def play():
    try:
        t_start = time.time()
        sampler = shared_sampler.for_request()
        if request.args.get("dealno") or request.args.get("board"):
            dealno = request.args.get("dealno") or request.args.get("board")
            dealno = "{}-{}".format(dealno, datetime.datetime.now().strftime("%Y-%m-%d"))    
        else:
            dealno = "-{}".format(datetime.datetime.now().strftime("%Y-%m-%d"))        
        # This request's scoring, systems and carding, on a copy of the shared models
        models = request_models()
        mp = models.matchpoint
        # First we extract the hands and seat
        require_args("hand", "seat", "dealer")
        hand_str = request.args.get("hand").replace('_','.')
        played = request.args.get("played") or ""
        details = query_flag("details")
        cards = [played[i:i+2] for i in range(0, len(played), 2)]
        #print(played)
        #print(cards, len(cards))
        # Board over (Seat Robot API): all 52 cards played, or a passed-out
        # auction with nothing played. There is no card to choose, and a
        # passed-out board has no dummy.
        if len(cards) > 51:
            result = {"message": "Game is over, no cards to play", "boardOver": True}
            print(result)
            return json.dumps(result)
        calls = [c.upper() for c in parse_ctx_to_bids(request.args.get("ctx"))]
        if not cards and len(calls) >= 4 and all(c in ("--", "P", "PASS") for c in calls):
            result = {"message": "Board passed out, no cards to play", "boardOver": True}
            print(result)
            return json.dumps(result)
        require_args("dummy")
        dummy_str = request.args.get("dummy").replace('_','.')
        if 'X' in hand_str:
            if '8' in hand_str or '9' in hand_str:
                hand_str = replace_x(hand_str,get_random_generator(hand_str), dummy_str, cards, models.n_cards_play)
            else:
                hand_str = replace_x(hand_str,get_random_generator(hand_str), dummy_str, cards, models.n_cards_bidding)
            print(hand_str)
        # A request the caller got wrong is refused, never answered as if it were fine
        if hand_str == dummy_str:
            raise BadRequest("Hand and dummy are identical")

        if "" == dummy_str:
            raise BadRequest("No dummy provided")

        # Length 16 is not enough: "AKQJT9876543...Z" passes it
        problem = hand_problem(dummy_str.upper())
        if problem:
            raise BadRequest(f"Dummy is not a hand: {problem}")

        problem = hand_problem(hand_str.upper())
        if problem:
            raise BadRequest(f"Not a hand: {problem}")

        problem = deal_problem(hand_str, dummy_str, cards)
        if problem:
            result = {"error": f"Not a possible deal: {problem}"}
            print(result)
            return json.dumps(result), 400

        seat = request.args.get("seat")
        # Vulnerability (absolute format: None, NS, EW, All/Both)
        v = request.args.get("vul")
        vuln = parse_vuln(v)
        # And finally the bidding, where we deduct dealer and our position
        dealer = request.args.get("dealer")
        dealer_i = dealer_enum[dealer]
        position_i = dealer_enum[seat]
        ctx = request.args.get("ctx")
        bids = parse_ctx_to_bids(ctx)
        # Validate number of cards played according to position
        auction = create_auction(bids, dealer_i)
        contract = bidding.get_contract(auction)
        if contract is None:
            result = {"error": "No contract found - auction context (ctx) is required"}
            return json.dumps(result), 400
        decl_i = bidding.get_decl_i(contract)
        strain_i = bidding.get_strain_i(contract)
        user = request.args.get("user")
        play_pbn_format = request.args.get("format")
        if request.args.get("format"):
            play_pbn_format = request.args.get("format").lower() == "true"
        else:
            play_pbn_format = False

        if play_pbn_format:
            cards = extract_from_pbn(cards, strain_i)

        # Hand is following N,E,S,W
        hands = ['...', '...', '...', '...']
        hands[position_i] = hand_str
        if ((decl_i + 2) % 4) == position_i:
            # We are dummy
            hands[decl_i] = dummy_str
        else:        
            hands[(decl_i + 2) % 4] = dummy_str

        # Are we declaring
        if decl_i == position_i:
            cardplayer = 3
        if decl_i == (position_i + 2) % 4:
            cardplayer = 1
        if (decl_i + 1) % 4 == position_i:
            cardplayer = 0
        if (decl_i + 3) % 4 == position_i:
            cardplayer = 2
        if cardplayer == 1:
            raise BadRequest(f"Called as dummy or with wrong dealer / seat {contract}: "
                             "send declarer's seat and hand, with dummy's cards in dummy")

        # Allow verbose to be enabled per-request via query parameter
        request_verbose = request.args.get("verbose", "").lower() in ("true", "1", "yes")
        effective_verbose = verbose or request_verbose

        # Find ace and kings, when defending
        # Find ace and kings
        features = {}
        aceking = {}
        if models.use_bba_to_count_aces:
            from bba.BBA import BBABotBid
            bba_bot = BBABotBid(models.bba_our_cc, models.bba_their_cc, position_i, "KJ53.KJ7.AT92.K5", vuln, dealer_i, models.matchpoint, effective_verbose)
            aceking = bba_bot.find_aces(auction)
            features["aceking"] = aceking
            #bba_bot.get_sample(auction)
            bba_bot = BBABotBid(models.bba_our_cc, models.bba_their_cc, position_i, "KJ53.KJ7.AT92.K5", vuln, dealer_i, models.matchpoint, effective_verbose)
            explanation, _, preempted = bba_bot.explain_auction(auction)
            features["Explanation"] = explanation
            features["preempted"] = preempted
        else:
            features["aceking"] = aceking

        # Play
        with model_lock_play:
            card_resp, player_i, msg =  play_api(dealer_i, vuln[0], vuln[1], hands, models, sampler, contract, strain_i, decl_i, auction, cards, cardplayer, False, features, effective_verbose)
        print("Playing:", card_resp.card.symbol(), msg)
        result = card_resp.to_dict()
        if not details:
            if "candidates" in result: del result["candidates"]
            if "samples" in result: del result["samples"]
            if "shape" in result: del result["shape"]
            if "hcp" in result: del result["hcp"]
        result["player"] = cardplayer
        result["matchpoint"] = mp
        result["MP_or_IMP"] = models.use_real_imp_or_mp
        if record: 
            calculations = {"hand":hand_str, "dummy":dummy_str, "vuln":vuln, "dealer":dealer, "seat":seat, "auction":auction, "play":result}
            logger.info(f"Calculations play: {json.dumps(calculations)}")
        print(f'Request took {(time.time() - t_start):0.2f} seconds')
        return json.dumps(result)
    except BadRequest as e:
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        print(e)
        handle_exception(e)
        error_message = "An error occurred: {}".format(str(e))
        return jsonify({"error": error_message}), 400  # HTTP status code 500 for internal server error

MAX_SAMPLES_PER_REQUEST = 500


@app.route('/samples')
@limiter.limit("10000/hour;100/minute", exempt_when=is_internal_request)
def samples():
    """The worlds BEN's sampler deals for one seat (Seat Robot API GET /samples): the parameters of
    /bid, /lead or /play and `count`. An open auction is a bid, a finished one with no card played
    the opening lead, else play. Small cards BEN does not tell apart are x."""
    try:
        models = request_models()
        require_args("hand", "seat", "dealer", "count")
        try:
            count = int(request.args.get("count"))
        except ValueError:
            raise BadRequest(f"'count' must be a whole number from 1 to {MAX_SAMPLES_PER_REQUEST}")
        if count < 1 or count > MAX_SAMPLES_PER_REQUEST:
            raise BadRequest(f"'count' must be a whole number from 1 to {MAX_SAMPLES_PER_REQUEST} (got {count})")
        hand_str = request.args.get("hand").replace('_', '.').upper()
        problem = hand_problem(hand_str)
        if problem:
            raise BadRequest(f"Not a hand: {problem}")
        seat = request.args.get("seat")
        dealer = request.args.get("dealer")
        if seat not in dealer_enum or dealer not in dealer_enum:
            raise BadRequest("'seat' and 'dealer' must be N, E, S or W")
        position_i = dealer_enum[seat]
        dealer_i = dealer_enum[dealer]
        vuln = parse_vuln(request.args.get("vul"))
        auction = create_auction(parse_ctx_to_bids(request.args.get("ctx")), dealer_i)
        played = request.args.get("played") or ""
        cards = [played[i:i+2] for i in range(0, len(played), 2)]
        this_sampler = shared_sampler.for_request()

        if not bidding.auction_over(auction) or not cards:
            if cards:
                raise BadRequest("Cards are played but the auction in 'ctx' is not finished")
            position = "bid" if not bidding.auction_over(auction) else "lead"
            if position == "lead" and bidding.get_contract(auction) is None:
                raise BadRequest("The auction is passed out: there is nothing left to sample for")
            this_sampler._sample_hands_auction = count     # sample_hands_auction is a read-only property
            this_sampler.sample_boards_for_auction = max(shared_sampler.sample_boards_for_auction, count)
            bot = BotBid(vuln, hand_str, models, this_sampler, position_i, dealer_i, dds, False, verbose)
            with model_lock_bid:
                hands_np, scores, _, _, _ = bot.sample_hands_for_auction(auction, position_i)
            worlds = []
            for k in range(hands_np.shape[0]):
                hands = [util.hand_to_str(hands_np[k, s, :], models.n_cards_bidding) for s in range(4)]
                hands[position_i] = hand_str        # our own cards as they are, not in 32-card form
                worlds.append((hands, float(scores[k])))
        else:
            position = "play"
            require_args("dummy")
            dummy_str = request.args.get("dummy").replace('_', '.').upper()
            problem = hand_problem(dummy_str) or deal_problem(hand_str, dummy_str, cards)
            if problem:
                raise BadRequest(f"Not a possible deal: {problem}")
            contract = bidding.get_contract(auction)
            if contract is None:
                raise BadRequest("No contract found - auction context (ctx) is required")
            decl_i = bidding.get_decl_i(contract)
            strain_i = bidding.get_strain_i(contract)
            hands = ['...', '...', '...', '...']
            hands[position_i] = hand_str
            if (decl_i + 2) % 4 == position_i:
                hands[decl_i] = dummy_str
            else:
                hands[(decl_i + 2) % 4] = dummy_str
            cardplayer = {0: 3, 2: 1, 1: 0, 3: 2}[(position_i - decl_i) % 4]
            if cardplayer == 1:
                raise BadRequest("Asked as dummy: send declarer's seat and hand, with dummy's cards in dummy")
            features = {"aceking": {}}
            this_sampler.sample_hands_play = count
            this_sampler.sample_boards_for_play = max(shared_sampler.sample_boards_for_play, count)
            try:
                with model_lock_play:
                    kind, worlds, _ = play_api(dealer_i, vuln[0], vuln[1], hands, models, this_sampler, contract, strain_i,
                                               decl_i, auction, cards, cardplayer, False, features, verbose, samples_only=True)
            except AssertionError as e:
                raise BadRequest(f"Not this seat's turn to play, or the play does not fit the hands: {e}")
            if kind != "samples":
                raise BadRequest("The play is over: there is nothing left to sample for")
            known = {position_i: hand_str, (decl_i + 2) % 4 if (decl_i + 2) % 4 != position_i else decl_i: dummy_str}
            for hands_k, _ in worlds:
                for s, h in known.items():
                    hands_k[s] = h

        answer = {
            "position": position,
            "seat": seat,
            "requested": count,
            "count": len(worlds),
            "samples": [{"deal": "N:" + " ".join(h), "weight": round(w, 4)} for h, w in worlds[:count]],
            "model": model_name(request.args),
        }
        answer["count"] = len(answer["samples"])
        return json.dumps(answer)
    except BadRequest as e:
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        handle_exception(e)
        return jsonify({"error": "An error occurred: {}".format(str(e))}), 400


def get_binary_contract(position, vuln, hand_str, dummy_str, n_cards=32):
    X = np.zeros(2 + 2 * n_cards, dtype=np.float16)

    v_we = vuln[0] if position % 2 == 0 else vuln[1]
    v_them = vuln[1] if position % 2 == 0 else vuln[0]
    vuln = np.array([[v_we, v_them]], dtype=np.float16)
    
    hand = binary.parse_hand_f(n_cards)(hand_str).reshape(n_cards)
    dummy = binary.parse_hand_f(n_cards)(dummy_str).reshape(n_cards)
    ftrs = np.concatenate((
        vuln,
        [hand],
        [dummy],
    ), axis=1)
    X = ftrs
    return X


@app.route('/cuebidscores', methods=['POST'])
def cuebidscores():
    t_start = time.time()
    data = request.get_json()
    # Create a filename with the current date
    date_str = time.strftime("%Y-%m-%d")  # Format: YYYY-MM-DD
    filename = f'logs/cuebidscores_{date_str}.log'
    
    # Ensure the logs directory exists
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    
    # Write or append data to the file
    with open(filename, 'a') as file:
        file.write(json.dumps(data) + '\n')
    
    # log request to log file
    print(data)
    result = {}
    if record: 
        logger.info(f"cuebidscores: {data}")
    print(f'Request took {(time.time() - t_start):0.2f} seconds')       
    return json.dumps(result),200


@app.route('/cuebid', methods=['POST'])
def cuebid():
    t_start = time.time()
    sampler = shared_sampler.for_request()
    # Override defaults as cuebids must finish 8 boards within 9 mins
    sampler.no_samples_when_no_search = True
    sampler.sample_boards_for_auction = 5000
    data = request.get_json()
    # log request to log file

    if not data:
        return jsonify({"error": "Invalid or missing JSON"}), 400
    #{"dealer":"N","auction":["1H","Pass"],"vuln":"EW","hand":"95.T982.A5.AKJ85","sysNS":"GAVIN_ADVANCED","sysEW":"DEFAULT","conventions":[]}}}
    dealer = data["dealer"]
    auction_input= data["auction"]
    vuln_input = data["vuln"]
    hand = data["hand"]
    turn = data["turn"]
    #{ "bid": "3H", "partnerBidAlert": "4-5!S", "partnerBidAlertArtificial": false, "alert": "3-5!H 1+!C\\nSlam Try\\nForcing one", "artificial": false}
    dealer_i = dealer_enum[dealer]
    position_i = (dealer_i + len(auction_input)) % 4
    auction = ['PAD_START'] * dealer_i + [bid.upper() for bid in auction_input]
    auction = [bid.upper().replace('--', "PASS").replace('DB', 'X').replace('RD', 'XX').replace("NT","N") for bid in auction]

    vuln_ns = vuln_input == 'NS' or vuln_input == 'ALL'
    vuln_ew = vuln_input == 'EW' or vuln_input == 'ALL'

    vuln = [vuln_ns, vuln_ew]

    if models.use_bba:
        from bba.BBA import BBABotBid
        hint_bot = BBABotBid(models.bba_our_cc, models.bba_their_cc, position_i, hand, vuln, dealer_i, models.matchpoint, verbose)
    else:
        hint_bot = BotBid(vuln, hand, models, sampler, position_i, dealer_i, dds, False, verbose)
        explanations, bba_controlled, preempted = hint_bot.explain_auction(auction)
        hint_bot.bba_is_controlling = bba_controlled
    with model_lock_bid:
        bid = hint_bot.bid(auction)
    auction_with_bid = auction + [bid.bid]
    if models.use_bba:
        explanation, alert = hint_bot.explain_last_bid(auction_with_bid)
    elif hint_bot.bbabot is not None:
        explanation, alert = hint_bot.bbabot.explain_last_bid(auction_with_bid)
    else:   # no convention cards to explain with
        explanation, alert = "", False
    result = {"bid": bid.bid.replace("PASS","Pass"), "alert": explanation, "artificial": as_bool(alert)}
    if record: 
        calculations = {"hand":hand, "vuln":vuln, "dealer":dealer, "turn":turn, "auction":auction, "bid":bid.to_dict()}
        logger.info(f"Calculations cuebid: {json.dumps(calculations)}")

    print(f'Request took {(time.time() - t_start):0.2f} seconds')       
    return json.dumps(result),200

def explain_card(parameter):
    """The BBA card (.bbsa path) that explains the calls of the side playing the system named in
    the request's ourSystem or theirSystem; the server's own card when the name is left out.
    A name this server does not know, or a system it has no card for, is a 400."""
    default = models.bba_our_cc if parameter == "ourSystem" else models.bba_their_cc
    name = (request.args.get(parameter) or "").strip()
    if not systems:
        if name:
            raise BadRequest(f"Unknown {parameter} '{name}': this server plays only its own system")
        return default
    system = systems.systems.get(systems.resolve(name or systems.defaults.get(parameter, "")))
    if system is None:
        if not name:
            return default
        raise UnknownName(f"Unknown {parameter} '{name}'. This server knows: {', '.join(s.name for s in systems.systems.values() if s.cc)}")
    if not system.cc:
        raise BadRequest(f"{parameter} '{system.name}' has no convention card, so BEN cannot explain it")
    return system.cc


@app.route('/explain')
def explain():
    """Seat Robot API, GET /explain (draft): what each call of an auction means, without a hand.
    The side of `seat` plays ourSystem, the other side theirSystem; each side's calls are
    explained in that side's system. One entry per call, in order:
    {"calls": [{"explanation": "...", "alert": false}, ...]}. The explanation is the same text
    /bid sends, in the draft robot standard (`<ranges> :: <readable text>`, see explanation.py)."""
    t_start = time.time()
    from bba.BBA import BBABotBid
    seat = (request.args.get("seat") or "").strip().upper()
    dealer = (request.args.get("dealer") or "").strip().upper()
    if seat not in dealer_enum:
        raise BadRequest(f"Missing or invalid seat '{request.args.get('seat') or ''}': one of N, E, S, W")
    if dealer not in dealer_enum:
        raise BadRequest(f"Missing or invalid dealer '{request.args.get('dealer') or ''}': one of N, E, S, W")
    position_i = dealer_enum[seat]
    dealer_i = dealer_enum[dealer]
    vuln = parse_vuln(request.args.get("vul"))
    our_cc = explain_card("ourSystem")
    their_cc = explain_card("theirSystem")

    ctx = request.args.get("ctx") or ""
    auction = create_auction(parse_ctx_to_bids(ctx), dealer_i)
    so_far = auction[:dealer_i]
    for call in auction[dealer_i:]:
        if call not in bidding.BID2ID or bidding.BID2ID[call] < 2:
            raise BadRequest(f"Illegal auction '{ctx}': unknown call '{call}'")
        if bidding.auction_over(so_far) or not bidding.can_bid(call, so_far):
            raise BadRequest(f"Illegal auction '{ctx}': {call} is not allowed after {' '.join(so_far[dealer_i:]) or 'the start'}")
        so_far.append(call)

    if verbose:
        print("explain", seat, dealer, ctx, "our", our_cc, "their", their_cc)
    # Without a hand: EPBot explains from the auction alone, but it needs some hand for the seat
    bot = BBABotBid(our_cc, their_cc, position_i, "KJ53.KJ7.AT92.K5", vuln, dealer_i, models.matchpoint, verbose)
    calls = [{"explanation": text, "alert": as_bool(alert)} for text, alert in bot.explain_calls(auction)]

    print(f'Request took {(time.time() - t_start):0.2f} seconds')
    return jsonify({"calls": calls})
@app.route('/explain_auction')
def explain_auction():
    t_start = time.time()
    from bba.BBA import BBABotBid
    # First we extract the hands and seat
    seat = request.args.get("seat")
    # Vulnerability (absolute format: None, NS, EW, All/Both)
    v = request.args.get("vul")
    vuln = parse_vuln(v)
    # This request's scoring, systems and carding, on a copy of the shared models
    models = request_models()
    mp = models.matchpoint
    # And finally we deduct our position
    position_i = dealer_enum[seat]
    dealer = request.args.get("dealer")
    dealer_i = dealer_enum[dealer]
    if verbose:
        print("models.bba_our_cc", models.bba_our_cc, "models.bba_their_cc", models.bba_their_cc)
    bot = BBABotBid(models.bba_our_cc, models.bba_their_cc, position_i, "KJ53.KJ7.AT92.K5", vuln, dealer_i, mp, verbose)
    ctx = request.args.get("ctx")
    bids = parse_ctx_to_bids(ctx)

    auction = create_auction(bids, dealer_i)

    explanation, bba_controlled, preempted = bot.explain_auction(auction)
    
    # Create the HTML list
    html_list = '<ul>\n'  # Start the unordered list
    for item in explanation:
        key, value = item  # Unpack the tuple
        html_list += f'  <li>{key} {value}</li>\n'  # Add formatted tuple as list item
    html_list += '</ul>'  # Close the unordered list


    result = {"explanation": html_list, "bba_controlled": bba_controlled} # explaination
    print(f'Request took {(time.time() - t_start):0.2f} seconds')       

    return json.dumps(result)
@app.route('/bids')
@limiter.limit("10000/hour;100/minute", exempt_when=is_internal_request)
def bids():
    t_start = time.time()
    base_path = os.getenv('BEN_HOME') or '..'
    file_us = request.args.get("file_us")
    file_them = request.args.get("file_them")
    if not file_us:
        file_us = models.bba_our_cc
    else:
        file_us = os.path.join(base_path,"BBA/CC/" + file_us)
    if not file_them:
        file_them = models.bba_their_cc
    else:
        file_them = os.path.join(base_path,"BBA/CC/" + file_them)
        
    from bba.BBA import BBABotBid
    if verbose:
        print("file_us", file_us, "file_them", file_them)
    dealer_i = 0
    position_i = 0
    mp = False
    vuln = [False, False]
    bot = BBABotBid(file_us, file_them, position_i, "KJ53.KJ7.AT92.K5", vuln, dealer_i, mp, verbose)
    ctx = request.args.get("ctx").replace('*','').replace("XX","Rd").replace("X","Db").replace('-','').upper().replace("P","--")
    # Split the string into chunks of every second character
    bids = [ctx[i:i+2] for i in range(0, len(ctx), 2)]

    auction = create_auction(bids, dealer_i)
    print("auction", auction, ctx)

    result = bot.list_bids(auction)
    
    print(f'Request took {(time.time() - t_start):0.2f} seconds')       

    return json.dumps(result)

@app.route('/contract')
def contract():
    try:
        t_start = time.time()
        # First we extract the hands and seat
        hand_str = request.args.get("hand").replace('_','.')
        dummy_str = request.args.get("dummy").replace('_','.')
        if 'X' in hand_str:
            hand_str = replace_x(hand_str,get_random_generator(hand_str), dummy_str, [], models.n_cards_bidding)
        if 'X' in dummy_str:
            dummy_str = replace_x(dummy_str,get_random_generator(dummy_str), hand_str, [], models.n_cards_bidding)
        seat = request.args.get("seat")
        # Vulnerability (absolute format: None, NS, EW, All/Both)
        v = request.args.get("vul")
        vuln = parse_vuln(v)
        # And finally we deduct our position
        position_i = dealer_enum[seat]
        X = get_binary_contract(position_i, vuln, hand_str, dummy_str, models.n_cards_bidding)
        result = {}
        with model_lock_bid:
            if verbose:
                print(position_i, vuln, hand_str, dummy_str)
                print(X)
            contract_id = models.contract_model.pred_fun(X)
            if hasattr(contract_id, 'numpy'):
                contract_id = contract_id.numpy()
            for i in range(len(contract_id[0])):
                if contract_id[0][i] > 0.05:
                    y = np.zeros(5)
                    suit = bidding.ID2BID[i][1]
                    strain_i = 'NSHDC'.index(suit)
                    y[strain_i] = 1
                    Xt = [np.concatenate((X[0], y), axis=0)]
                    tricks = models.trick_model.pred_fun(Xt)
                    if hasattr(tricks, 'numpy'):
                        tricks = tricks.numpy()
                    for j in range(14):
                        if tricks[0][j] > 0.05:
                            if bidding.ID2BID[i] in result:
                                # Append new data to the existing entry
                                result[bidding.ID2BID[i]]["Tricks"].append(j)
                                result[bidding.ID2BID[i]]["Percentage"].append(round(float(tricks[0][j]), 2))
                            else:
                                # Create a new entry
                                result[bidding.ID2BID[i]] = {
                                    "score": round(float(contract_id[0][i]), 2),
                                    "Tricks": [j],
                                    "Percentage": [round(float(tricks[0][j]), 2)]
                                }                    

            print(f'Request took {(time.time() - t_start):0.2f} seconds')       
        return json.dumps(result)    
    except Exception as e:
        print(e)
        handle_exception(e)
        error_message = "An error occurred: {}".format(str(e))
        return jsonify({"error": error_message}), 400  # HTTP status code 500 for internal server error

@app.route('/claim')
def claim():
    try:
        t_start = time.time()
        sampler = shared_sampler.for_request()
        claim = int(request.args.get("tricks"))
        # First we extract the hands and seat
        hand_str = request.args.get("hand").replace('_','.')
        dummy_str = request.args.get("dummy").replace('_','.')
        played = request.args.get("played")
        details = query_flag("details")
        cards = [played[i:i+2] for i in range(0, len(played), 2)]
        #print(played)
        #print(cards, len(cards))
        if len(cards) > 51:
            result = {"message": "Game is over, no claim"}
            print(result)
            return json.dumps(result)
        if hand_str == dummy_str:
            result = {"message":"Hand and dummy are identical"}
            print(result)
            return json.dumps(result)

        if "" == dummy_str:
            result = {"message":"No dummy provided"}
            print(result)
            return json.dumps(result)

        problem = deal_problem(hand_str, dummy_str, cards)
        if problem:
            result = {"error": f"Not a possible deal: {problem}"}
            print(result)
            return json.dumps(result), 400

        seat = request.args.get("seat")
        # Vulnerability (absolute format: None, NS, EW, All/Both)
        v = request.args.get("vul")
        vuln = parse_vuln(v)
        # And finally the bidding, where we deduct dealer and our position
        dealer = request.args.get("dealer")
        dealer_i = dealer_enum[dealer]
        position_i = dealer_enum[seat]
        ctx = request.args.get("ctx")
        bids = parse_ctx_to_bids(ctx)
        # Validate number of cards played according to position
        auction = create_auction(bids, dealer_i)
        contract = bidding.get_contract(auction)
        if contract is None:
            result = {"error": "No contract found - auction context (ctx) is required"}
            return json.dumps(result), 400
        decl_i = bidding.get_decl_i(contract)
        strain_i = bidding.get_strain_i(contract)
        user = request.args.get("user")
        play_pbn_format = request.args.get("format")
        if request.args.get("format"):
            play_pbn_format = request.args.get("format").lower() == "true"
        else:
            play_pbn_format = False

        if play_pbn_format:
            cards = extract_from_pbn(cards, strain_i)

        # Hand is following N,E,S,W
        hands = ['...', '...', '...', '...']
        hands[position_i] = hand_str
        if ((decl_i + 2) % 4) == position_i:
            # We are dummy
            hands[decl_i] = dummy_str
        else:        
            hands[(decl_i + 2) % 4] = dummy_str

        # Are we declaring
        if decl_i == position_i:
            cardplayer = 3
        if decl_i == (position_i + 2) % 4:
            cardplayer = 1
        if (decl_i + 1) % 4 == position_i:
            cardplayer = 0
        if (decl_i + 3) % 4 == position_i:
            cardplayer = 2
        if cardplayer == 1:
            result = {"message": f"Called as dummy or with wrong dealer / seat {contract}"}
            print(result)
            return json.dumps(result)

        #print(hands)
        if not claim:
            claim = 13 - len(cards) // 4
        result = {"tricks": claim}
        # Find ace and kings, when defending
        aceking = {}

        with model_lock_play:
            card_resp, player_i, msg =  play_api(dealer_i, vuln[0], vuln[1], hands, models, sampler, contract, strain_i, decl_i, auction, cards, cardplayer, claim, aceking, verbose)
        result["result"] = msg
        if record: 
            calculations = {"hand":hand_str, "dummy":dummy_str, "vuln":vuln, "dealer":dealer, "seat":seat, "auction":auction, "play":result, "claim":claim}
            logger.info(f"Calculations play: {json.dumps(calculations)}")
        print(f'Request took {(time.time() - t_start):0.2f} seconds')
        return json.dumps(result)
    except BadRequest as e:
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        print(e)
        handle_exception(e)
        error_message = "An error occurred: {}".format(str(e))
        return jsonify({"error": error_message}), 400 

def extract_from_pbn(cards, strain_i):
    tricks = []
    current_trick = []
            # Use a loop to group every 4 cards as a trick
    for i in range(0, len(cards), 4):
        ct = cards[i:i+4]
        for card in cards[i:i+4]:
            current_trick.append(deck52.encode_card(card))
        if len(ct) == 4:
            tricks.append(current_trick)
            current_trick = []

    if len(tricks) > 0:
        ordered_tricks = [tricks[0]]
        for i in range(1, len(tricks)):
            previous_ordered_trick = ordered_tricks[-1]
            winner_index_in_ordered = deck52.get_trick_winner_i(previous_ordered_trick,  (strain_i - 1) % 5)
                    # Map winner's position back to the original trick's positions
            original_trick = tricks[i - 1]
            winner_card = previous_ordered_trick[winner_index_in_ordered]
            winner_index_in_original = original_trick.index(winner_card)
                    
                    # Rotate the next trick to start with the winner's position in the original order
            next_trick = tricks[i]
            reordered_trick = next_trick[winner_index_in_original:] + next_trick[:winner_index_in_original]
            ordered_tricks.append(reordered_trick)

        pbn_cards = []
        for trick in ordered_tricks:
            for card in trick:
                card = deck52.decode_card(card)
                pbn_cards.append(card)
                
        cards = pbn_cards
        for card in current_trick:
            cards.append(deck52.decode_card(card))
    return cards # HTTP status code 500 for internal server error

# Optional: Custom error handler for rate limit exceeded (HTTP 429)
@app.errorhandler(429)
def ratelimit_handler(e):
    # The `e.description` will contain the limit that was hit.
    return jsonify(error="Rate limit exceeded. Please try again later.", limit=e.description), 429

@app.route('/autoplay')
def autoplay():
    """
    Auto-play a complete board with all 4 hands played by BEN.

    Parameters:
        deal (str): PBN deal string (required) - e.g. "862.62.AQT52.A96 AQJT9.Q875.97.K7 7543.AT943.8.JT8 K.KJ.KJ643.Q5432"
        board (int): Board number 1-16 for dealer/vulnerability (default: 1)
        dealer (str): Optional dealer override (N/E/S/W)
        vul (str): Optional vulnerability override (None/NS/EW/Both)
        bidding_only (str): If "True", return after bidding without card play (default: "False")

    Returns:
        JSON with auction, play, contract, tricks, and score
        If bidding_only=True: JSON with auction, contract, declarer, opening_leader (no play)
    """
    try:
        t_start = time.time()
        sampler = shared_sampler.for_request()
        ModelTimer.reset()  # Reset timing stats for this request

        # Get parameters
        board_number = request.args.get("board", 1, type=int)
        deal_str = request.args.get("deal")
        dealer_param = request.args.get("dealer")
        vuln_param = request.args.get("vul")
        bidding_only = request.args.get("bidding_only", "False")
        fixed_auction_param = request.args.get("auction")  # Optional: comma-separated bids to use instead of generating

        if deal_str is None:
            return jsonify({"error": "'deal' parameter required"}), 400

        # URL encoding may have converted spaces to + signs
        deal_str = deal_str.replace('+', ' ')

        # Set random seed based on deal hash (same as game.py)
        # This ensures reproducible card play that matches game.py
        hash_integer = calculate_seed(deal_str)
        print(f"[Autoplay] Setting seed based on deal hash: {hash_integer}")
        np.random.seed(hash_integer)
        with tf_lock:
            tf.random.set_seed(hash_integer)

        # This request's scoring, systems and carding, on a copy of the shared models
        models = request_models()
        mp = models.matchpoint

        # Get dealer and vulnerability from parameters or board number
        if dealer_param:
            dealer = dealer_param.upper()
        else:
            auction_str = deck52.board_dealer_vuln(board_number)
            parts = auction_str.split()
            dealer = parts[0]

        if vuln_param:
            vuln_str = vuln_param
            # Same check as the other endpoints: an unknown value is refused, not played as "none"
            vuln_ns, vuln_ew = parse_vuln(vuln_param)
        else:
            auction_str = deck52.board_dealer_vuln(board_number)
            parts = auction_str.split()
            vuln_str = parts[1] if len(parts) > 1 else 'None'
            vuln_ns = vuln_str in ['N-S', 'Both']
            vuln_ew = vuln_str in ['E-W', 'Both']

        dealer_i = dealer_enum[dealer]
        hands = deal_str.split()
        vuln = [vuln_ns, vuln_ew]  # Set vuln early so it's available for both bidding and fixed auction paths

        if verbose:
            print(f"[Autoplay] Board: {board_number}, Deal hash: {hash_integer}")
            print(f"[Autoplay] Deal: {deal_str}")
            print(f"[Autoplay] Dealer: {dealer}, Vuln: {vuln_str}")

        # Initialize bid explanations list
        bid_explanations = []

        # Check if a fixed auction was provided (for declare_only/defend_only modes)
        if fixed_auction_param:
            # Parse the fixed auction - expect comma-separated bids or JSON array
            # Format: "Pass,1C,1S,Pass,2C,Pass,Pass,Pass" or similar
            if fixed_auction_param.startswith('['):
                import json
                fixed_bids = json.loads(fixed_auction_param)
            else:
                fixed_bids = [b.strip() for b in fixed_auction_param.split(',')]

            # Normalize bid names
            normalized_bids = []
            for bid in fixed_bids:
                bid_upper = bid.upper().strip()
                if bid_upper in ['PASS', 'P', '--']:
                    normalized_bids.append('PASS')
                elif bid_upper in ['X', 'DBL', 'DOUBLE']:
                    normalized_bids.append('X')
                elif bid_upper in ['XX', 'RDBL', 'REDOUBLE']:
                    normalized_bids.append('XX')
                else:
                    # Convert NT variations
                    bid_normalized = bid_upper.replace('NT', 'N')
                    normalized_bids.append(bid_normalized)

            # Build full auction with PAD_START tokens
            auction = ['PAD_START'] * dealer_i + normalized_bids
            print(f"[Autoplay] Using fixed auction: {normalized_bids}")

            # For fixed auctions, we don't have explanations from the original generation
            # Create empty explanation entries
            current_bidder = dealer_i
            for bid in normalized_bids:
                bid_explanations.append({
                    "bid": bid,
                    "player": ['N','E','S','W'][current_bidder],
                    "explanation": "",
                    "alert": False
                })
                current_bidder = (current_bidder + 1) % 4

        else:
            # Run bidding for all 4 positions
            # Start with PAD_START tokens for positions before dealer
            auction = ['PAD_START'] * dealer_i
            current_bidder = dealer_i
            pass_count = 0

            while True:
                hand = hands[current_bidder]
                vuln = [vuln_ns, vuln_ew]

                if models.use_bba:
                    from bba.BBA import BBABotBid
                    hint_bot = BBABotBid(models.bba_our_cc, models.bba_their_cc, current_bidder, hand, vuln, dealer_i, models.matchpoint, False)
                else:
                    hint_bot = BotBid(vuln, hand, models, sampler, current_bidder, dealer_i, dds, False, False)
                    # Initialize bbabot by calling explain_auction (needed for explain_last_bid)
                    try:
                        hint_bot.explain_auction(auction)
                    except Exception as e:
                        print(f"[Autoplay] Failed to initialize bbabot: {e}")

                with model_lock_bid:
                    bid_resp = hint_bot.bid(auction)

                bid = bid_resp.bid
                auction.append(bid)

                # Get explanation for this bid
                explanation = ""
                alert = False
                try:
                    if models.use_bba:
                        explanation, alert = hint_bot.explain_last_bid(auction)
                    else:
                        # Re-initialize bbabot with updated auction and get explanation
                        hint_bot.explain_auction(auction)
                        explanation, alert = hint_bot.bbabot.explain_last_bid(auction)
                    if verbose:
                        print(f"[Autoplay] {['N','E','S','W'][current_bidder]} bids {bid}: explanation='{explanation}', alert={alert}")
                except Exception as e:
                    print(f"[Autoplay] Could not get explanation for {['N','E','S','W'][current_bidder]}'s {bid}: {e}")

                bid_explanations.append({
                    "bid": bid,
                    "player": ['N','E','S','W'][current_bidder],
                    "explanation": explanation or "",
                    "alert": alert
                })

                # Check for auction end
                if bid == 'PASS':
                    pass_count += 1
                else:
                    pass_count = 0

                if pass_count >= 3 and len(auction) >= 4:
                    break
                if len(auction) == 4 and all(b == 'PASS' for b in auction):
                    break

                current_bidder = (current_bidder + 1) % 4

        # Get contract
        contract = bidding.get_contract(auction)

        # Handle passed out
        if contract is None:
            # Filter out PAD_START from auction for output
            auction_output = [bid for bid in auction if bid != 'PAD_START']
            result = {
                "deal": deal_str,
                "dealer": dealer,
                "vulnerability": vuln_str,
                "auction": auction_output,
                "auction_with_explanations": bid_explanations,
                "contract": "PASS",
                "declarer": None,
                "tricks": 0,
                "score": 0,
                "ns_score": 0,
                "play": [],
                "elapsed": round(time.time() - t_start, 2)
            }
            print(f'[Autoplay] Passed out - took {(time.time() - t_start):0.2f} seconds')
            print(ModelTimer.get_summary())
            return jsonify(result)

        strain_i = bidding.get_strain_i(contract)
        decl_i = bidding.get_decl_i(contract)
        level = int(contract[0])
        is_decl_vuln = [vuln_ns, vuln_ew, vuln_ns, vuln_ew][decl_i]

        if verbose:
            print(f"[Autoplay] Contract: {contract} by {['N','E','S','W'][decl_i]}")

        # Print PBN after bidding (for use with game.py verification)
        auction_for_pbn = [bid for bid in auction if bid != 'PAD_START']
        print("\n=== PBN AFTER BIDDING (use as input to game.py) ===")
        print(f'[Event "BEN Autoplay"]')
        print(f'[Board "{board_number}"]')
        print(f'[Dealer "{dealer}"]')
        print(f'[Vulnerable "{vuln_str}"]')
        print(f'[Deal "N:{deal_str}"]')
        print(f'[Declarer "{["N","E","S","W"][decl_i]}"]')
        print(f'[Contract "{contract}"]')
        print(f'[Auction "{dealer}"]')
        print(' '.join(auction_for_pbn))
        print("=== END PBN ===\n")

        # If bidding_only mode, return now without card play
        # Check for various true values (True, true, TRUE, 1, yes)
        bidding_only_value = str(bidding_only).upper().strip()
        is_bidding_only = bidding_only_value in ["TRUE", "1", "YES"]

        if verbose:
            print(f"[Autoplay] bidding_only parameter: '{bidding_only}' -> is_bidding_only: {is_bidding_only}")

        if is_bidding_only:
            # Calculate opening leader (LHO of declarer)
            leader_i = (decl_i + 1) % 4
            opening_leader = ['N','E','S','W'][leader_i]

            result = {
                "deal": deal_str,
                "dealer": dealer,
                "vulnerability": vuln_str,
                "auction": auction_for_pbn,
                "auction_with_explanations": bid_explanations,
                "contract": contract,
                "declarer": ['N','E','S','W'][decl_i],
                "opening_leader": opening_leader,
                "bidding_only": True,
                "elapsed": round(time.time() - t_start, 2)
            }
            print(f'[Autoplay] Bidding only: {contract} by {["N","E","S","W"][decl_i]} - took {(time.time() - t_start):0.2f} seconds')
            print(ModelTimer.get_summary())
            return jsonify(result)

        # Run card play
        play_cards = []

        # Opening lead from LHO of declarer
        # leader_nesw is in NESW coordinates (for BotLead), leader_i is in CardPlayer coordinates (for card play tracking)
        leader_nesw = (decl_i + 1) % 4
        leader_i = 0  # Player 0 is always lefty (opening leader) in CardPlayer coordinates

        # Get opening lead
        # Need to find aces first if using BBA
        aceking = {}
        if models.use_bba:
            from bba.BBA import BBABotBid
            bba_bot = BBABotBid(models.bba_our_cc, models.bba_their_cc, leader_nesw, hands[leader_nesw], vuln, dealer_i, models.matchpoint, False)
            aceking = bba_bot.find_aces(auction)

        with model_lock_play:
            lead_bot = BotLead(vuln, hands[leader_nesw], models, sampler, leader_nesw, dealer_i, dds, False)
            lead_resp = lead_bot.find_opening_lead(auction, aceking)

        opening_lead = lead_resp.card.code()
        play_cards.append(deck52.decode_card(opening_lead))

        # Print play header for comparison with game.py
        print(f"\n=== PLAY (compare with game.py) ===")
        print(f"Opening leader: {['N','E','S','W'][leader_nesw]} (LHO of declarer {['N','E','S','W'][decl_i]})")
        print(f"Trick:   S   W   N   E   Winner")

        if verbose:
            print(f"[Autoplay] Opening lead: {deck52.decode_card(opening_lead)}")

        # Setup card players
        lefty_hand_str = hands[(decl_i + 1) % 4]
        dummy_hand_str = hands[(decl_i + 2) % 4]
        righty_hand_str = hands[(decl_i + 3) % 4]
        decl_hand_str = hands[decl_i]

        # Create PIMC/ACE objects based on model settings (following game.py pattern)
        pimc = [None, None, None, None]

        # ACE takes priority over PIMC if both are enabled
        if getattr(models, 'ace_use_declaring', False):
            from ace.ACE import ACEDLL
            declarer_pimc = ACEDLL(models, dummy_hand_str, decl_hand_str, contract, is_decl_vuln, sampler, verbose)
            pimc[1] = declarer_pimc
            pimc[3] = declarer_pimc
            if verbose:
                print(f"[Autoplay] ACE (declarer) enabled")
        elif getattr(models, 'pimc_use_declaring', False):
            from pimc.PIMC import BGADLL
            declarer_pimc = BGADLL(models, dummy_hand_str, decl_hand_str, contract, is_decl_vuln, sampler, verbose)
            pimc[1] = declarer_pimc
            pimc[3] = declarer_pimc
            if verbose:
                print(f"[Autoplay] PIMC (declarer) enabled")

        if getattr(models, 'ace_use_defending', False):
            from ace.ACEDef import ACEDefDLL
            pimc[0] = ACEDefDLL(models, dummy_hand_str, lefty_hand_str, contract, is_decl_vuln, 0, sampler, verbose)
            pimc[2] = ACEDefDLL(models, dummy_hand_str, righty_hand_str, contract, is_decl_vuln, 2, sampler, verbose)
            if verbose:
                print(f"[Autoplay] ACE (defender) enabled")
        elif getattr(models, 'pimc_use_defending', False):
            from pimc.PIMCDef import BGADefDLL
            pimc[0] = BGADefDLL(models, dummy_hand_str, lefty_hand_str, contract, is_decl_vuln, 0, sampler, verbose)
            pimc[2] = BGADefDLL(models, dummy_hand_str, righty_hand_str, contract, is_decl_vuln, 2, sampler, verbose)
            if verbose:
                print(f"[Autoplay] PIMC (defender) enabled")

        card_players = [
            CardPlayer(models, 0, lefty_hand_str, dummy_hand_str, contract, is_decl_vuln, sampler, pimc[0], dds, verbose),
            CardPlayer(models, 1, dummy_hand_str, decl_hand_str, contract, is_decl_vuln, sampler, pimc[1], dds, verbose),
            CardPlayer(models, 2, righty_hand_str, dummy_hand_str, contract, is_decl_vuln, sampler, pimc[2], dds, verbose),
            CardPlayer(models, 3, decl_hand_str, dummy_hand_str, contract, is_decl_vuln, sampler, pimc[3], dds, verbose)
        ]

        # Clear sample cache at start of new hand
        sampler.clear_sample_cache()

        # Play all 13 tricks
        player_cards_played = [[] for _ in range(4)]
        player_cards_played52 = [[] for _ in range(4)]
        shown_out_suits = [set() for _ in range(4)]
        discards = [set() for _ in range(4)]
        tricks52 = []
        current_trick52 = [opening_lead]
        current_trick = [deck52.card52to32(opening_lead)]

        # Features dict for play_card
        features = {"aceking": aceking}

        # Opening lead is already in current_trick/current_trick52
        # player_cards_played is only updated AFTER a trick completes (following game.py pattern)
        opening_lead32 = deck52.card52to32(opening_lead)

        # Update card players with opening lead
        card_players[0].hand52[opening_lead] -= 1
        for i, card_player in enumerate(card_players):
            card_player.set_real_card_played(opening_lead, 0, openinglead=True)
            card_player.set_card_played(trick_i=0, leader_i=0, i=0, card=opening_lead32)

        current_player_i = 1  # Dummy plays next after opening lead
        trick_i = 0

        for _ in range(51):  # 51 more cards to play
            cardplayer_i = current_player_i

            # Get play status
            play_status = get_play_status(card_players[cardplayer_i].hand52, current_trick52, strain_i)

            # Check for forced play (singleton in suit)
            card_resp = None
            if play_status == "Forced" and models.autoplaysingleton:
                card = get_singleton(card_players[cardplayer_i].hand52, current_trick52)
                card_resp = CardResp(
                    card=Card.from_code(card),
                    candidates=[],
                    samples=[],
                    shape=-1,
                    hcp=-1,
                    quality=None,
                    who="Forced",
                    claim=-1
                )

            # Check for equivalent cards (follow with same value cards)
            if card_resp is None and play_status == "Follow":
                high, low = get_possible_cards(card_players[cardplayer_i].hand52, current_trick52)
                if high != -1:
                    card = high if cardplayer_i == 3 else low
                    card_resp = CardResp(
                        card=Card.from_code(card),
                        candidates=[],
                        samples=[],
                        shape=-1,
                        hcp=-1,
                        quality=None,
                        who="Follow",
                        claim=-1
                    )

            # Need to do rollout sampling
            if card_resp is None:
                played_cards = [card for row in player_cards_played52 for card in row] + current_trick52

                try:
                    with model_lock_play:
                        rollout_states, bidding_scores, c_hcp, c_shp, quality, probability_of_occurence, lead_scores, play_scores, logical_play_scores, discard_scores, worlds = sampler.init_rollout_states(
                            trick_i, cardplayer_i, card_players, played_cards, player_cards_played,
                            shown_out_suits, discards, features["aceking"], current_trick, opening_lead,
                            auction, card_players[cardplayer_i].hand_str, card_players[cardplayer_i].public_hand_str,
                            [vuln_ns, vuln_ew], models, card_players[cardplayer_i].get_random_generator()
                        )

                        card_players[cardplayer_i].check_pimc_constraints(trick_i, rollout_states, quality)

                        card_resp = card_players[cardplayer_i].play_card(
                            trick_i, leader_i, current_trick52, tricks52,
                            rollout_states, worlds, bidding_scores, quality, probability_of_occurence,
                            shown_out_suits, play_status, lead_scores, play_scores,
                            logical_play_scores, discard_scores, features
                        )
                except Exception as e:
                    # Log the actual error for debugging
                    print(f"[Autoplay] Error in card play at trick {trick_i}, player {cardplayer_i}: {type(e).__name__}: {e}")

                    # Check if this is a PIMC no-playout error - fallback to first legal card
                    is_pimc_error = (
                        (PIMCNoPlayoutErrorDeclarer and isinstance(e, PIMCNoPlayoutErrorDeclarer)) or
                        (PIMCNoPlayoutErrorDefender and isinstance(e, PIMCNoPlayoutErrorDefender)) or
                        "PIMCNoPlayoutError" in type(e).__name__
                    )
                    if is_pimc_error:
                        print(f"[Autoplay] PIMC fallback for player {cardplayer_i} at trick {trick_i}: {e}")
                        # Pick first legal card from hand
                        hand52 = card_players[cardplayer_i].hand52
                        if current_trick52:  # Must follow suit if possible
                            lead_suit = current_trick52[0] // 13
                            suit_cards = [i for i in range(lead_suit * 13, (lead_suit + 1) * 13) if hand52[i] == 1]
                            if suit_cards:
                                fallback_card = suit_cards[0]
                            else:
                                # No cards in lead suit, play any card
                                fallback_card = next(i for i in range(52) if hand52[i] == 1)
                        else:
                            # Leading - play any card
                            fallback_card = next(i for i in range(52) if hand52[i] == 1)
                        card_resp = CardResp(
                            card=Card.from_code(fallback_card),
                            candidates=[],
                            samples=[],
                            shape=-1,
                            hcp=-1,
                            quality=None,
                            who="PIMC Fallback",
                            claim=-1
                        )
                    else:
                        raise  # Re-raise non-PIMC errors

            card52 = card_resp.card.code()
            card32 = deck52.card52to32(card52)
            play_cards.append(deck52.decode_card(card52))

            # Update card players with played card
            for card_player in card_players:
                card_player.set_real_card_played(card52, cardplayer_i)
                card_player.set_card_played(trick_i=trick_i, leader_i=leader_i, i=cardplayer_i, card=card32)

            card_players[cardplayer_i].set_own_card_played52(card52)
            if cardplayer_i == 1:
                for i in [0, 2, 3]:
                    card_players[i].set_public_card_played52(card52)
            if cardplayer_i == 3:
                card_players[1].set_public_card_played52(card52)

            # Add to current trick (player_cards_played is updated only after trick completes)
            current_trick52.append(card52)
            current_trick.append(card32)

            # Check for shown out
            if len(current_trick52) > 1:
                lead_card32 = current_trick[0]
                lead_suit32 = lead_card32 // 8
                card_suit32 = card32 // 8
                if card_suit32 != lead_suit32:  # Player showed out of lead suit
                    shown_out_suits[cardplayer_i].add(lead_suit32)  # Add the lead suit they can't follow
                    discards[cardplayer_i].add((trick_i, card32))

            if len(current_trick52) == 4:
                # Determine trick winner
                # Note: strain_i from bidding uses N=0,S=1,H=2,D=3,C=4
                # But deck52.get_trick_winner_i expects suit indices S=0,H=1,D=2,C=3
                # The formula (strain_i - 1) % 5 converts correctly (N=0 becomes 4 which never matches any suit)
                winner_i = deck52.get_trick_winner_i(current_trick52, (strain_i - 1) % 5)
                winner_pos = (leader_i + winner_i) % 4

                if winner_pos in [0, 2]:  # Defenders (lefty/righty)
                    card_players[0].n_tricks_taken += 1
                    card_players[2].n_tricks_taken += 1
                    # Update PIMC/ACE trick needed for defenders
                    if getattr(models, 'pimc_use_defending', False) or getattr(models, 'ace_use_defending', False):
                        if card_players[0].pimc:
                            card_players[0].pimc.update_trick_needed()
                        if card_players[2].pimc:
                            card_players[2].pimc.update_trick_needed()
                else:  # Declarers (dummy/declarer)
                    card_players[1].n_tricks_taken += 1
                    card_players[3].n_tricks_taken += 1
                    # Update PIMC/ACE trick needed for declarer
                    if getattr(models, 'pimc_use_declaring', False) or getattr(models, 'ace_use_declaring', False):
                        if card_players[3].pimc:
                            card_players[3].pimc.update_trick_needed()

                tricks52.append(current_trick52)

                # Print trick for comparison with game.py
                # Cards are in CardPlayer order: lefty(0), dummy(1), righty(2), declarer(3)
                # Convert to NESW order for PBN output
                cardplayer_to_nesw = [(decl_i + 1) % 4, (decl_i + 2) % 4, (decl_i + 3) % 4, decl_i]
                trick_cards_nesw = [''] * 4
                for i, c52 in enumerate(current_trick52):
                    nesw_pos = cardplayer_to_nesw[(leader_i + i) % 4]
                    trick_cards_nesw[nesw_pos] = deck52.decode_card(c52)
                # Print in order starting from South (opening leader for 3N by E is S)
                winner_nesw = cardplayer_to_nesw[winner_pos]
                print(f"Trick {trick_i + 1}: {trick_cards_nesw[2]:>3} {trick_cards_nesw[3]:>3} {trick_cards_nesw[0]:>3} {trick_cards_nesw[1]:>3}  Won by {['N','E','S','W'][winner_nesw]}")

                # Update player_cards_played AFTER trick completes (following game.py pattern)
                for i, c32 in enumerate(current_trick):
                    player_cards_played[(leader_i + i) % 4].append(c32)
                for i, c52 in enumerate(current_trick52):
                    player_cards_played52[(leader_i + i) % 4].append(c52)

                # Reset PIMC/ACE trick state if enabled
                if getattr(models, 'pimc_use_declaring', False) or getattr(models, 'pimc_use_defending', False) or getattr(models, 'ace_use_declaring', False) or getattr(models, 'ace_use_defending', False):
                    for card_player in card_players:
                        if card_player.pimc:
                            card_player.pimc.reset_trick()

                # Initialize x_play for next trick (following game.py pattern)
                # Skip for the last trick (trick_i == 12) since there's no trick 13
                if trick_i < 12:
                    # Initialize hands
                    for i, c32 in enumerate(current_trick):
                        card_players[(leader_i + i) % 4].x_play[:, trick_i + 1, 0:32] = card_players[(leader_i + i) % 4].x_play[:, trick_i, 0:32]
                        card_players[(leader_i + i) % 4].x_play[:, trick_i + 1, 0 + c32] -= 1

                    # Initialize public hands
                    for i in (0, 2, 3):
                        card_players[i].x_play[:, trick_i + 1, 32:64] = card_players[1].x_play[:, trick_i + 1, 0:32]
                    card_players[1].x_play[:, trick_i + 1, 32:64] = card_players[3].x_play[:, trick_i + 1, 0:32]

                    for card_player in card_players:
                        # Initialize last trick
                        for i, c32 in enumerate(current_trick):
                            card_player.x_play[:, trick_i + 1, 64 + i * 32 + c32] = 1

                        # Initialize last trick leader
                        card_player.x_play[:, trick_i + 1, 288 + leader_i] = 1

                        # Initialize level
                        card_player.x_play[:, trick_i + 1, 292] = level

                        # Initialize strain
                        card_player.x_play[:, trick_i + 1, 293 + strain_i] = 1

                if verbose:
                    # Convert winner_pos (CardPlayer index: 0=lefty, 1=dummy, 2=righty, 3=declarer) to NESW for display
                    cardplayer_to_nesw = [(decl_i + 1) % 4, (decl_i + 2) % 4, (decl_i + 3) % 4, decl_i]
                    winner_nesw = cardplayer_to_nesw[winner_pos]
                    print(f"[Autoplay] Trick {trick_i+1}: {[deck52.decode_card(c) for c in current_trick52]} - won by {['N','E','S','W'][winner_nesw]}")

                # Setup for next trick
                trick_i += 1
                leader_i = winner_pos
                current_trick52 = []
                current_trick = []
                current_player_i = winner_pos
            else:
                current_player_i = (leader_i + len(current_trick52)) % 4

        # Final tricks count from declarer's perspective
        decl_tricks = card_players[3].n_tricks_taken

        # Calculate score
        from scoring import score as calculate_score
        score = calculate_score(contract, is_decl_vuln, decl_tricks)
        ns_score = score if decl_i in [0, 2] else -score

        # Filter out PAD_START from auction for output
        auction_output = [bid for bid in auction if bid != 'PAD_START']
        result = {
            "deal": deal_str,
            "dealer": dealer,
            "vulnerability": vuln_str,
            "auction": auction_output,
            "auction_with_explanations": bid_explanations,
            "contract": contract,
            "declarer": ['N','E','S','W'][decl_i],
            "tricks": decl_tricks,
            "score": score,
            "ns_score": ns_score,
            "play": play_cards,
            "elapsed": round(time.time() - t_start, 2)
        }

        print(f"=== END PLAY ===")
        print(f'[Autoplay] {contract} by {["N","E","S","W"][decl_i]}, {decl_tricks} tricks, score={score} - took {(time.time() - t_start):0.2f} seconds')

        # Print PBN to console for verification with game.py
        print("\n=== PBN OUTPUT (use as input to game.py) ===")
        print(f'[Event "BEN Autoplay"]')
        print(f'[Board "{board_number}"]')
        print(f'[Dealer "{dealer}"]')
        print(f'[Vulnerable "{vuln_str}"]')
        print(f'[Deal "N:{deal_str}"]')
        print(f'[Declarer "{["N","E","S","W"][decl_i]}"]')
        print(f'[Contract "{contract}"]')
        print(f'[Result "{decl_tricks}"]')
        # Auction line - format bids in groups of 4
        auction_line = ' '.join(auction_output)
        print(f'[Auction "{dealer}"]')
        print(auction_line)
        # Play line - format cards
        opening_leader_nesw = ["N","E","S","W"][(decl_i + 1) % 4]
        print(f'[Play "{opening_leader_nesw}"]')
        # Format play in groups of 4 (one trick per line)
        for i in range(0, len(play_cards), 4):
            trick_cards = play_cards[i:i+4]
            print(' '.join(trick_cards))
        print("=== END PBN ===\n")

        # Print timing summary for this request
        print(ModelTimer.get_summary())

        return jsonify(result)

    except Exception as e:
        handle_exception(e)
        error_message = "An error occurred: {}".format(str(e))
        return jsonify({"error": error_message}), 400

@app.route('/robots.txt')
def robots_txt():
    content = "User-agent: *\nDisallow: /"
    return Response(content, mimetype='text/plain')

if __name__ == "__main__":
    # Before the port opens, so no request pays for the first inference
    models.warm_up()
    print(Back.BLACK)
    try:
        # Run the Flask app with gevent server
        # No connection limit and no timeout: gevent starts a greenlet per connection
        http_server = WSGIServer((host, port), app)
        if sys.platform != 'win32':
            gevent.signal_handler(signal.SIGTERM, stop_taking_requests, http_server)
        http_server.serve_forever()
        if stopping:
            wait_for_requests_in_flight()
    finally:
        print(Style.RESET_ALL)        