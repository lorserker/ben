import copy
import sys
import time
import math
import os
import numpy as np
import tensorflow as tf

import binary

from bidding import bidding
import deck52
from util import get_all_hidden_cards32, get_all_hidden_cards, convert_to_probability_with_weight, sample_keys
from configparser import ConfigParser
from util import hand_to_str
from collections import OrderedDict, defaultdict
from colorama import Fore, Back, Style, init
from objects import Card
from openinglead.openinglead import validate_lead
from nn.timing import ModelTimer
from cardbot.role import cardbot_role
import itertools
import sample_jit
import re
from nn.shape_patterns import SHAPE_PATTERNS, N_PATTERNS, pattern_index

init()

# log(n!) for n = 0..13
LOG_FACTORIAL = np.array([math.lgamma(n + 1) for n in range(14)])


def shape_keys(shapes):
    """One integer per shape combination (..., 3, 4): the lengths of LHO and partner (RHO has the rest)."""
    s = np.asarray(shapes, dtype=np.int64)
    return (s[..., :2, :].reshape(s.shape[:-2] + (8,)) * (14 ** np.arange(8, dtype=np.int64))).sum(axis=-1)

np.set_printoptions(precision=3, suppress=True, linewidth=220, threshold=np.inf)

def get_small_out_i(small_out):
    x = small_out.copy()
    dec = np.minimum(1, x)

    result = []
    while np.max(x) > 0:
        result.extend(np.nonzero(x)[0])
        x = x - dec
        dec = np.minimum(1, x)

    return result


def distr_vec(x, rng):

    xpos = np.maximum(x, 0) + 0.1
    pvals = xpos / (np.sum(xpos, axis=1, keepdims=True) + 1e-10)
    p_cumul = np.cumsum(pvals, axis=1)
    
    # This kind of issue is common in probability distributions and Monte Carlo simulations 
    # where floating-point precision can cause unexpected results.
    # Ensure last column of p_cumul is exactly 1.0
    p_cumul[:, -1] = 1.0  

    rnd = rng.random(pvals.shape[0])
    
    # Vectorized computation of indexes
    indexes = np.sum(rnd[:, None] > p_cumul, axis=1)
    return indexes

def distr_ak_vec(x1, x2, rng, verbose=False):
    x1pos = np.maximum(x1, 0) + 0.1
    x2pos = np.maximum(x2, 0) + 0.1

    pvals1 = x1pos / np.sum(x1pos, axis=1, keepdims=True)
    pvals2 = x2pos / np.sum(x2pos, axis=1, keepdims=True)

    pvals = pvals1 * pvals2
    pvals = pvals / np.sum(pvals, axis=1, keepdims=True)

    indexes = distr_vec(pvals,rng)

    return indexes


def player_to_nesw_i(player_i, contract):
    decl_i = bidding.get_decl_i(contract)
    return (decl_i + player_i + 1) % 4

class SharedRowCache:
    """Scores per row (hand) kept across requests and boards, in at most max_bytes.
    gameapi gets the whole board with every /play, so without this the hands sampled at the
    previous card are scored again. The least recently used contexts are dropped first."""

    # Dict slot, the headers of the key and the value (a float32 scalar), rounded up
    ROW_OVERHEAD = 200

    def __init__(self, max_bytes):
        self.max_bytes = max_bytes
        self.bytes = 0
        self.contexts = OrderedDict()   # context -> [rows, bytes]
        self.requested = 0
        self.computed = 0

    def rows(self, context):
        entry = self.contexts.setdefault(context, [{}, 0])
        self.contexts.move_to_end(context)
        return entry[0]

    def added(self, context, rows, size):
        """size bytes were added to rows. A context dropped while its rows were computed (by
        another greenlet) is not counted: its rows go away with the caller."""
        entry = self.contexts.get(context)
        if entry is None or entry[0] is not rows:
            return
        entry[1] += size
        self.bytes += size
        while self.bytes > self.max_bytes:
            _, (_, dropped) = self.contexts.popitem(last=False)
            self.bytes -= dropped


class Sample:

    def __init__(self, lead_accept_threshold, lead_accept_threshold_suit, lead_accept_threshold_honors, lead_accept_threshold_partner_trust, bidding_threshold_sampling, play_accept_threshold_opponents, play_accept_threshold_declarer, play_accept_threshold_partner, min_play_accept_threshold_samples, bid_accept_play_threshold, 
                 bid_accept_threshold_bidding, bid_extend_play_threshold, sample_hands_auction, min_sample_hands_auction, sample_boards_for_auction, sample_boards_for_auction_step, warn_to_few_samples, increase_for_bid_count, sample_boards_for_auction_opening_lead, 
                 sample_hands_opening_lead, sample_hands_play, min_sample_hands_play, min_sample_hands_play_bad, sample_boards_for_play, max_unknown_cards_for_sampling, use_biddinginfo, check_remaining_cards, check_discard, use_distance, no_samples_when_no_search, exclude_samples, no_biddingqualitycheck_after_bid_count, 
                 hcp_reduction_factor, shp_reduction_factor, sample_previous_round_if_needed, verbose, shared_cache_mb=32, max_sampling_seconds=0, shape_pattern_share=0.0, shape_pattern_min_pool=50, shape_pattern_mix=True, belief_share=0.5,
                 belief_weighting=True, belief_defensive=0.1, belief_weight_quantile=0.97, shape_honours='guided'):
        self.max_sampling_seconds = max_sampling_seconds
        self.lead_accept_threshold = lead_accept_threshold
        self.lead_accept_threshold_suit = lead_accept_threshold_suit
        self.lead_accept_threshold_honors = lead_accept_threshold_honors
        self.lead_accept_threshold_partner_trust = lead_accept_threshold_partner_trust
        self.bidding_threshold_sampling = bidding_threshold_sampling
        self.play_accept_threshold_opponents = play_accept_threshold_opponents
        self.play_accept_threshold_declarer = play_accept_threshold_declarer
        self.play_accept_threshold_partner = play_accept_threshold_partner
        self.min_play_accept_threshold_samples = min_play_accept_threshold_samples
        self.bid_accept_play_threshold = bid_accept_play_threshold
        self.bid_accept_threshold_bidding = bid_accept_threshold_bidding
        self.bid_extend_play_threshold = bid_extend_play_threshold
        self._sample_hands_auction = sample_hands_auction
        self._min_sample_hands_auction = min_sample_hands_auction
        self.sample_boards_for_auction = sample_boards_for_auction
        self.sample_boards_for_auction_step = sample_boards_for_auction_step
        self.warn_to_few_samples = warn_to_few_samples
        self.increase_for_bid_count = increase_for_bid_count
        self.sample_boards_for_auction_opening_lead = sample_boards_for_auction_opening_lead
        self.sample_hands_opening_lead = sample_hands_opening_lead
        self.sample_hands_play = sample_hands_play
        self.min_sample_hands_play = min_sample_hands_play
        self.min_sample_hands_play_bad = min_sample_hands_play_bad
        self.sample_boards_for_play = sample_boards_for_play
        self.max_unknown_cards_for_sampling = max_unknown_cards_for_sampling
        self.use_biddinginfo = use_biddinginfo
        self.check_remaining_cards = check_remaining_cards
        self.check_discard = check_discard
        self.use_distance = use_distance
        self.no_samples_when_no_search = no_samples_when_no_search
        self.exclude_samples = exclude_samples
        self.no_biddingqualitycheck_after_bid_count = no_biddingqualitycheck_after_bid_count
        self.hcp_reduction_factor = hcp_reduction_factor
        self.shp_reduction_factor = shp_reduction_factor
        self.sample_previous_round_if_needed = sample_previous_round_if_needed
        # From the second sampling round on, this share of the auction samples copies the shape
        # (all three hidden hands, all four suits) of a deal the bidding check accepted in an earlier
        # round. Bidding info only gives an average length per suit, which cannot describe an OR
        # (Michaels: 5 spades and 5 in one of the minors), so few guided deals fit such auctions.
        # 0 switches it off.
        self.shape_pattern_share = min(max(shape_pattern_share, 0.0), 1.0)
        # Accepted deals needed before shapes are copied: a small pool makes the samples repeat a few shapes
        self.shape_pattern_min_pool = shape_pattern_min_pool
        # Combine the shape of one hidden hand from one accepted deal with another hand's from another deal
        self.shape_pattern_mix = shape_pattern_mix
        # When the bidding info model is a belief model (it also gives a distribution over the 560
        # shapes of each hidden hand), this share of the auction samples gets its three shapes
        # drawn from those distributions, together, so they fit the cards we do not hold. Unlike
        # the average lengths, a distribution can describe an OR. No effect with a plain model.
        self.belief_share = min(max(belief_share, 0.0), 1.0)
        # The bidding check only accepts or rejects, so deals drawn from the belief model keep its
        # view: shapes it thinks unlikely stay rare even where the bidding check accepts them.
        # belief_weighting corrects that: belief_defensive of the shapes are drawn as in random
        # deals, and an accepted deal is kept with a chance that follows (chance of its shapes in
        # random deals) / (chance they were drawn with), the cap being the belief_weight_quantile
        # of those weights in the round. Then all deals of the auction are belief deals.
        self.belief_weighting = belief_weighting
        self.belief_defensive = min(max(belief_defensive, 0.0), 1.0)
        self.belief_weight_quantile = min(max(belief_weight_quantile, 0.0), 1.0)
        # How deals with given suit lengths (copied shapes, belief shapes) get their honours:
        # 'guided' weights aces and kings by the expected hcp of each hand like the guided dealing,
        # 'uniform' deals them at random, 'all' weights all honours (strongest, pulls the hcp up)
        self.shape_honours = shape_honours

        self.verbose = verbose
        # Shared by the copies for_request makes; None when switched off
        self._shared_rows = SharedRowCache(shared_cache_mb * 1024 * 1024) if shared_cache_mb > 0 else None
        self._row_cache = {}
        self._row_cache_bytes = 0
        self._order_stats = {}
        self._belief_cache = {}

    # Bytes (keys and results) kept in the per-board cache before it is emptied
    ROW_CACHE_MAX_BYTES = 512 * 1024 * 1024

    def clear_sample_cache(self):
        """Forget the per-row results cached for the previous board. The shared rows stay:
        their contexts hold everything the scores depend on."""
        self._row_cache = {}
        self._row_cache_bytes = 0
        self._order_stats = {}
        self._belief_cache = {}

    def for_request(self):
        """A copy for one request, with its own settings and per-board cache, so concurrent
        requests cannot change or clear each other's. The shared rows are common."""
        sampler = copy.copy(self)
        sampler.clear_sample_cache()
        return sampler

    @staticmethod
    def encoding_context(models):
        """The settings the auction and hand encoding depends on, for a shared context."""
        return (models.model_version, models.ns, models.ew, models.n_cards_play, models.n_cards_bidding)

    def cached_rows(self, context, rows, compute, shared=False):
        """One result per row of rows (a 2D array), computed by compute(rows_subset), which
        must return one result per row. A row's result does not depend on the other rows in
        the batch (the networks predict every row on its own, and give bit-identical
        results for any batch), so results are kept for the board: context must hold
        everything else the result depends on (model, seat, auction, vulnerability, ...).
        Each distinct new row is computed once, in one batch.
        The exception is a batch of one row: TensorFlow takes another kernel for it, which
        can differ in the last bit, so single rows are cached apart from batched rows, and a
        single new row of a larger batch is computed in a batch of two.
        shared keeps the rows across requests (one number per row only). The context must then
        also hold the models themselves (not their id, which can be reused) and
        encoding_context, as another request may play other systems."""
        single = rows.shape[0] == 1
        shared_rows = self._shared_rows if shared else None
        if shared_rows is not None:
            context = (context, single, rows.dtype.str, rows.shape[1:])
            cache = shared_rows.rows(context)
        else:
            context = (context, single)
            if self._row_cache_bytes > self.ROW_CACHE_MAX_BYTES:
                self.clear_sample_cache()
            cache = self._row_cache.setdefault(context, {})
        flat = np.ascontiguousarray(rows).reshape(rows.shape[0], -1)
        keys = [row.tobytes() for row in flat]
        missing = {}
        for i, key in enumerate(keys):
            if key not in cache and key not in missing:
                missing[key] = i
        if missing:
            index = list(missing.values())
            if len(index) == 1 and not single:
                results = compute(rows[index * 2])[:1]
            else:
                results = compute(rows[index])
            for key, result in zip(missing, results):
                cache[key] = result
            if shared_rows is not None:
                shared_rows.added(context, cache, len(missing) * (len(keys[0]) + shared_rows.ROW_OVERHEAD))
            else:
                self._row_cache_bytes += sum(len(key) + 100 + getattr(result, 'nbytes', 8) for key, result in zip(missing, results))
        if shared_rows is not None:
            shared_rows.requested += len(keys)
            shared_rows.computed += len(missing)
        return np.array([cache[key] for key in keys])

    @classmethod
    def from_conf(cls, conf: ConfigParser, verbose=False) -> "Sample":
        lead_accept_threshold = float(conf['sampling']['lead_accept_threshold'])
        lead_accept_threshold_suit = conf.getboolean('sampling', 'lead_accept_threshold_suit', fallback=False)
        lead_accept_threshold_honors = conf.getboolean('sampling', 'lead_accept_threshold_honors', fallback=False)
        lead_accept_threshold_partner_trust = float(conf['sampling']['lead_accept_threshold_partner_trust'])
        bidding_threshold_sampling = float(conf['sampling']['bidding_threshold_sampling'])
        play_accept_threshold_opponents = float(conf['sampling'].get('play_accept_threshold_opponents',0))
        play_accept_threshold_declarer = float(conf['sampling'].get('play_accept_threshold_declarer',0))
        play_accept_threshold_partner = float(conf['sampling'].get('play_accept_threshold_partner',0))
        min_play_accept_threshold_samples = conf.getint('sampling','min_play_accept_threshold_samples',fallback=20)
        bid_accept_play_threshold = float(conf['sampling']['bid_accept_play_threshold'])
        bid_accept_threshold_bidding = float(conf['sampling']['bid_accept_threshold_bidding'])
        bid_extend_play_threshold = float(conf['sampling'].get('bid_extend_play_threshold', 0))
        exclude_samples = float(conf['sampling'].get('exclude_samples', 0))
        sample_hands_auction = int(conf['sampling']['sample_hands_auction'])
        min_sample_hands_auction = int(conf['sampling']['min_sample_hands_auction'])
        sample_boards_for_auction = conf.getint('sampling','sample_boards_for_auction',fallback=20000)
        sample_boards_for_auction_step = conf.getint('sampling','sample_boards_for_auction_step',fallback=1000)
        warn_to_few_samples = conf.getint('sampling','warn_to_few_samples',fallback=10)
        increase_for_bid_count = conf.getint('sampling','increase_for_bid_count',fallback=6)
        sample_boards_for_auction_opening_lead = int(conf['sampling']['sample_boards_for_auction_opening_lead'])
        sample_hands_opening_lead = int(conf['sampling']['sample_hands_opening_lead'])
        sample_hands_play = int(conf['cardplay']['sample_hands_play'])
        min_sample_hands_play = int(conf['cardplay']['min_sample_hands_play'])
        min_sample_hands_play_bad = conf.getint('cardplay','min_sample_hands_play_bad',fallback=3)
        sample_boards_for_play = int(conf['cardplay']['sample_boards_for_play'])
        max_unknown_cards_for_sampling = int(conf['cardplay'].get('max_unknown_cards_for_sampling', 0))
        use_biddinginfo = conf.getboolean('cardplay', 'use_biddinginfo', fallback=True)
        check_remaining_cards = conf.getint('cardplay', 'check_remaining_cards', fallback=10)
        check_discard = conf.getboolean('cardplay', 'check_discard', fallback=False)
        use_distance = conf.getboolean('sampling', 'use_distance', fallback=False)
        no_samples_when_no_search = conf.getboolean('sampling', 'no_samples_when_no_search', fallback=False)
        no_biddingquality_after_bid_count = conf.getint('bidding', 'no_biddingquality_after_bid_count', fallback=12)
        hcp_reduction_factor = conf.getfloat('sampling', 'hcp_reduction_factor', fallback=0.9)
        shp_reduction_factor = conf.getfloat('sampling', 'shp_reduction_factor', fallback=0.5)
        shared_cache_mb = conf.getint('sampling', 'shared_cache_mb', fallback=32)
        max_sampling_seconds = conf.getfloat('sampling', 'max_sampling_seconds', fallback=0)
        sample_previous_round_if_needed = conf.getboolean('sampling', 'sample_previous_round_if_needed', fallback=False)        
        # shape_pattern switches the copied shapes on; shape_pattern_share is the share of the deals then
        shape_pattern = conf.getboolean('sampling', 'shape_pattern', fallback=False)
        shape_pattern_share = conf.getfloat('sampling', 'shape_pattern_share', fallback=0.5) if shape_pattern else 0.0
        shape_pattern_min_pool = conf.getint('sampling', 'shape_pattern_min_pool', fallback=50)
        shape_pattern_mix = conf.getboolean('sampling', 'shape_pattern_mix', fallback=True)
        belief_share = conf.getfloat('sampling', 'belief_share', fallback=0.5)
        belief_weighting = conf.getboolean('sampling', 'belief_weighting', fallback=True)
        belief_defensive = conf.getfloat('sampling', 'belief_defensive', fallback=0.1)
        belief_weight_quantile = conf.getfloat('sampling', 'belief_weight_quantile', fallback=0.97)
        shape_honours = conf.get('sampling', 'shape_honours', fallback='guided')
        return cls(lead_accept_threshold, lead_accept_threshold_suit, lead_accept_threshold_honors, lead_accept_threshold_partner_trust, bidding_threshold_sampling, play_accept_threshold_opponents, play_accept_threshold_declarer, play_accept_threshold_partner, min_play_accept_threshold_samples, 
                   bid_accept_play_threshold, bid_accept_threshold_bidding, bid_extend_play_threshold, sample_hands_auction, min_sample_hands_auction, sample_boards_for_auction, sample_boards_for_auction_step, warn_to_few_samples, increase_for_bid_count, 
                   sample_boards_for_auction_opening_lead, sample_hands_opening_lead, sample_hands_play, min_sample_hands_play, min_sample_hands_play_bad, sample_boards_for_play, max_unknown_cards_for_sampling, use_biddinginfo, check_remaining_cards, check_discard, use_distance, no_samples_when_no_search, 
                   exclude_samples, no_biddingquality_after_bid_count, hcp_reduction_factor, shp_reduction_factor, sample_previous_round_if_needed, verbose, shared_cache_mb, max_sampling_seconds,
                   shape_pattern_share=shape_pattern_share, shape_pattern_min_pool=shape_pattern_min_pool, shape_pattern_mix=shape_pattern_mix,
                   belief_share=belief_share, belief_weighting=belief_weighting, belief_defensive=belief_defensive,
                   belief_weight_quantile=belief_weight_quantile, shape_honours=shape_honours)

    @property
    def sample_hands_auction(self):
        return self._sample_hands_auction

    @property
    def min_sample_hands_auction(self):
        return self._min_sample_hands_auction

    def generate_samples_iterative(self, auction_so_far, turn_to_bid, max_samples, needed_samples, rng, hand_str, vuln, models, accepted_samples, aceking, deadline=None):
        # max_sampling_seconds is for the whole call, retries included. Each attempt may use half of the time that is
        # left, so the retries on a simplified auction (doubles skipped, last round dropped) always get their turn.
        if deadline is None and self.max_sampling_seconds > 0:
            deadline = time.monotonic() + self.max_sampling_seconds
        attempt_deadline = None
        if deadline is not None:
            now = time.monotonic()
            attempt_deadline = now + max(0, deadline - now) / 2
        # The longer the aution the more hands we might need to sample
        sample_boards_for_auction = max_samples
        
        bid_count = binary.get_number_of_bids_without_pass(auction_so_far)
        if self.increase_for_bid_count > 0:
            factor = bid_count // self.increase_for_bid_count
            if factor > 0:
                sample_boards_for_auction = round((1.5 ** factor) * sample_boards_for_auction)
                if self.verbose:
                    print(f"Increasing samples to {sample_boards_for_auction} for auction with {binary.get_number_of_bids(auction_so_far)} bids")


        sorted_scores = []
        samplings = 0
        current_count = len(accepted_samples)
        quality = 0
        p_hcp, p_shp = None, None
        step = self.sample_boards_for_auction_step
        extend_samples = False
        shape_pool = []
        while samplings < sample_boards_for_auction and current_count <= needed_samples:
            # Accepted shapes from the earlier rounds, only passed on when there are any
            pool_arg = {'shape_pool': np.concatenate(shape_pool, axis=0)} if shape_pool else {}
            new_samples, new_sorted_scores, p_hcp, p_shp, new_quality = self.sample_cards_auction(auction_so_far, turn_to_bid, hand_str, vuln, step, rng, models, p_hcp, p_shp, aceking, extend_samples, self.verbose and current_count == 0, **pool_arg)
            if getattr(self, 'shape_pattern_share', 0) > 0 and new_samples.shape[0] > 0:
                # Only the deals that passed the bidding check (an extended step adds weaker ones)
                passed = new_samples[:len(new_sorted_scores)][np.asarray(new_sorted_scores) >= self.bidding_threshold_sampling]
                if passed.shape[0] > 0:
                    shape_pool.append(passed.reshape(passed.shape[0], 3, 4, -1).sum(axis=3))
            current_count += new_samples.shape[0]
            quality += new_quality * new_samples.shape[0]
            # Accumulate the samples and scores
            # We should probably check for duplicates
            accepted_samples.append(new_samples)
            sorted_scores.append(new_sorted_scores)
            samplings += step
            timed_out = attempt_deadline is not None and time.monotonic() >= attempt_deadline
            # Out of time: stop if we have the minimum or already extended, else one last step that extends
            if timed_out and (extend_samples or current_count >= self._min_sample_hands_auction):
                break
            # Compare with the bound scaled for the bid count, not max_samples, so long auctions
            # do not start extending before the end of the loop is near
            extend_samples = timed_out or (samplings + 3*step >= sample_boards_for_auction)
            # In the first iterations we did not find enough samples
            # so this time we are going to extend below threshold, and create a large sample
            # Another option could be to save doubted samples from earlier iterations
            if current_count < needed_samples and extend_samples and not timed_out:
                step = self.sample_boards_for_auction_step * 3

        if current_count == 0:
            sys.stderr.write(f"{Fore.RED}No samples found for auction {auction_so_far} - Samplings: {samplings} max {sample_boards_for_auction}{Fore.RESET}\n")

        # Convert list of arrays into a single array along the first dimension
        quality = -1 if current_count == 0 else quality / current_count
        accepted_samples = np.concatenate(accepted_samples, axis=0)
        sorted_scores = np.concatenate(sorted_scores, axis=0)
        if self.verbose:
            print(f"Found {len(accepted_samples)} samples for bidding. Quality={quality:.2f}, Samplings={samplings}, Auction={auction_so_far}")
        

        if quality < self.bid_accept_threshold_bidding and binary.get_number_of_bids(auction_so_far) >= 8:
            sys.stderr.write(f"{Fore.YELLOW}Quality {quality:.2f} to low for auction {auction_so_far} - Samplings: {samplings} max {sample_boards_for_auction}{Fore.RESET}\n") 
        time_left = deadline is None or time.monotonic() < deadline
        if self.sample_previous_round_if_needed and time_left and quality < self.bid_accept_threshold_bidding and binary.get_number_of_bids(auction_so_far) >= 8:
            # Was there a X or XX we can replace with P, then just try again
            auction_updated = False
            auction_so_far_copy = auction_so_far.copy()
            if "X" in auction_so_far:
                sys.stderr.write(f"{Fore.YELLOW}Skipping their doubles{Fore.RESET}\n")
                # Replace every second 'X' starting from the last
                count = 0
                for i in range(len(auction_so_far) - 1, -1, -1):  # Iterate backwards
                    if auction_so_far[i] == 'X':
                        count += 1
                        if count % 2 == 1:  # Replace only every second 'X'
                            auction_updated = True
                            auction_so_far_copy[i] = 'PASS'
                    else:
                        if auction_so_far_copy[i] != 'PASS':
                            break
                # It was a double in last bidding round, and changing that to pass will end the bidding
                if not bidding.auction_over(auction_so_far_copy):
                    if auction_updated:
                        sys.stderr.write(f"{Fore.YELLOW}Updated auction {auction_so_far_copy}{Fore.RESET}\n")
                        needed_samples = needed_samples / 4
                        # Consider transferring found samples, but we also need score and quality then
                        accepted_samples = []
                        accepted_samples, sorted_scores, p_hcp, p_shp, quality2, samplings = self.generate_samples_iterative(auction_so_far_copy, turn_to_bid, max_samples, needed_samples, rng, hand_str, vuln, models, accepted_samples, aceking, deadline)
                        
                    else:
                        sys.stderr.write(f"{Fore.YELLOW}Could not update auction {auction_so_far}{Fore.RESET}\n")

        # Out of time we only go on if there is nothing at all to bid on
        time_left = deadline is None or time.monotonic() < deadline
        if self.sample_previous_round_if_needed and (time_left or len(accepted_samples) == 0) and len(accepted_samples) < self._min_sample_hands_auction and binary.get_number_of_bids(auction_so_far) >= 12:
            if self.verbose:
                sys.stderr.write(f"{Fore.YELLOW}Skipping last bidding round{Fore.RESET}\n")
            auction_so_far_copy = auction_so_far.copy()
            auction_so_far_copy = auction_so_far_copy[:-4]
            needed_samples = needed_samples / 4
            # Consider transferring found samples, but we also need score and quality then
            accepted_samples = []
            accepted_samples, sorted_scores, p_hcp, p_shp, quality2, samplings = self.generate_samples_iterative(auction_so_far_copy, turn_to_bid, max_samples, needed_samples, rng, hand_str, vuln, models, accepted_samples, aceking, deadline)

        return accepted_samples, sorted_scores, p_hcp, p_shp, quality, samplings

    def sample_cards_vec(self, n_samples, c_hcp, c_shp, my_hand, rng, aceking, n_cards=32, shape_pool=None, belief=None):
        """n_samples deals (samples, 3, n_cards) of the hidden hands LHO, partner, RHO. belief (from
        belief_shapes) deals belief_share of them with shapes drawn from it, all of them when the
        accepted belief deals are weighted (the weights are only known for belief deals)."""
        n_belief = 0
        if belief is not None and self.belief_share > 0:
            n_belief = n_samples if self.belief_weighting else min(n_samples, int(round(n_samples * self.belief_share)))
        if n_belief <= 0:
            return self._sample_cards_vec_pool(n_samples, c_hcp, c_shp, my_hand, rng, aceking, n_cards, shape_pool)
        believed = self.sample_cards_belief(n_belief, belief, c_hcp, my_hand, rng, aceking, n_cards)
        if self.verbose:
            print(f"belief: {believed.shape[0]} deals with shapes from the belief model ({len(belief['proposal'])} possible shape combinations, weighting {self.belief_weighting})")
        if n_belief >= n_samples:
            return believed
        rest = self._sample_cards_vec_pool(n_samples - n_belief, c_hcp, c_shp, my_hand, rng, aceking, n_cards, shape_pool)
        return np.concatenate([believed, rest], axis=0)

    def _sample_cards_vec_pool(self, n_samples, c_hcp, c_shp, my_hand, rng, aceking, n_cards=32, shape_pool=None):
        n_pattern = 0
        if shape_pool is not None and len(shape_pool) >= max(1, self.shape_pattern_min_pool) and self.shape_pattern_share > 0 and n_samples > 1:
            n_pattern = min(n_samples - 1, int(round(n_samples * self.shape_pattern_share)))
        if n_pattern <= 0:
            return self._sample_cards_vec_guided(n_samples, c_hcp, c_shp, my_hand, rng, aceking, n_cards)
        guided = self._sample_cards_vec_guided(n_samples - n_pattern, c_hcp, c_shp, my_hand, rng, aceking, n_cards)
        patterned = self.sample_cards_patterns(n_pattern, shape_pool, c_hcp, my_hand, rng, aceking, n_cards)
        if self.verbose:
            print(f"shape_pattern_share {self.shape_pattern_share}: {guided.shape[0]} guided + {patterned.shape[0]} from {len(shape_pool)} accepted shapes")
        return np.concatenate([guided, patterned], axis=0)

    def sample_cards_patterns(self, n_samples, shape_pool, c_hcp, my_hand, rng, aceking, n_cards=32):
        """Deals (samples, 3, n_cards) whose hidden hands copy the suit lengths of a random row of
        shape_pool (rows, 3, 4). Within those lengths the cards are dealt at random, the honours
        weighted by the expected hcp (c_hcp) of each hand like the guided dealing."""
        generate_samples = 2 * n_samples if len(aceking) > 0 else n_samples
        slots = shape_pool[rng.integers(0, len(shape_pool), generate_samples)].astype(np.float64)
        if self.shape_pattern_mix:
            # One hand keeps its shape, one takes the shape of that hand in another accepted deal and
            # the third gets the rest; where a suit would go negative the original row stays
            other = shape_pool[rng.integers(0, len(shape_pool), generate_samples)]
            rows_ = np.arange(generate_samples)
            take = rng.integers(0, 3, generate_samples)
            rest = (take + rng.integers(1, 3, generate_samples)) % 3
            mixed = slots.copy()
            mixed[rows_, rest] += mixed[rows_, take] - other[rows_, take]
            mixed[rows_, take] = other[rows_, take]
            ok = (mixed[rows_, rest] >= 0).all(axis=1)
            slots[ok] = mixed[ok]
        return self.deal_to_lengths(slots, n_samples, c_hcp, my_hand, rng, aceking, n_cards)

    def sample_cards_belief(self, n_samples, belief, c_hcp, my_hand, rng, aceking, n_cards=32):
        """Deals (samples, 3, n_cards) whose hidden hands have shapes drawn from belief['proposal']
        over belief['shapes'] (k, 3, 4), see belief_shapes."""
        shapes, proposal = belief['shapes'], belief['proposal']
        generate_samples = 2 * n_samples if len(aceking) > 0 else n_samples
        picked = rng.choice(len(proposal), size=generate_samples, p=proposal)
        return self.deal_to_lengths(shapes[picked].astype(np.float64), n_samples, c_hcp, my_hand, rng, aceking, n_cards)

    def belief_keep(self, samples, passed, belief, rng):
        """Which of samples (rows, 3, n_cards), all dealt from belief['proposal'], to keep: the
        deals that passed the bidding check are kept with a chance that follows the weight
        (chance of their shapes in random deals) / (chance they were drawn with), so the kept
        deals have the shapes the bidding check accepts from random deals. The cap is the
        belief_weight_quantile of the weights of the passed deals. The others are all kept."""
        keep = np.ones(samples.shape[0], dtype=bool)
        if not passed.any():
            return keep
        L = samples.reshape(samples.shape[0], 3, 4, -1).sum(axis=3)
        idx = np.searchsorted(belief['keys_sorted'], shape_keys(L))
        idx = belief['order'][np.minimum(idx, len(belief['order']) - 1)]
        weights = belief['prior'][idx] / belief['proposal'][idx]
        cap = np.quantile(weights[passed], self.belief_weight_quantile) if passed.sum() >= 10 else weights[passed].max()
        thin = passed & (rng.random(samples.shape[0]) * cap >= weights)
        keep[thin] = False
        return keep

    def deal_to_lengths(self, slots, n_samples, c_hcp, my_hand, rng, aceking, n_cards=32):
        """Deals the cards we do not hold so that hidden hand h gets slots[row, h, suit] cards in
        each suit (slots (rows, 3, 4), float, every suit adding up to the unseen cards of it; it is
        used up). The honours follow shape_honours: 'guided' weights aces and kings by the expected
        hcp (c_hcp) of each hand like the guided dealing, 'uniform' deals at random, 'all' weights
        every honour. With aceking there are 2 * n_samples rows, and the deals that fit it come first."""
        cards_in_suit = n_cards // 4
        deck = np.ones(n_cards, dtype=int)
        for j in range(4):
            deck[cards_in_suit * (j + 1) - 1] = 14 - cards_in_suit
        unseen = np.sort(np.array(get_small_out_i(deck - my_hand), dtype=int))
        generate_samples = slots.shape[0]
        missing_hcp = 40 - binary.get_hcp(np.array([my_hand]))[0]
        expected = np.zeros((generate_samples, 3)) + np.asarray(c_hcp, dtype=np.float64)
        scale = float(np.sum(c_hcp)) / missing_hcp if missing_hcp > 0 else 0.0
        if self.shape_honours == 'guided':
            # As the guided dealing: aces and kings only, each one taking 3 * hcp_reduction_factor
            scale *= self.hcp_reduction_factor
        hands = np.zeros((generate_samples, 3, n_cards), dtype=int)
        rows = np.arange(generate_samples)
        for card in unseen:
            suit, rank = divmod(int(card), cards_in_suit)
            card_hcp = max(0, 4 - rank) if rank < cards_in_suit - 1 else 0
            if self.shape_honours == 'uniform' or (self.shape_honours == 'guided' and rank > 1):
                card_hcp = 0
            elif self.shape_honours == 'guided' and card_hcp > 0:
                card_hcp = 3
            weights = slots[:, :, suit].copy()
            if card_hcp > 0:
                weights *= np.maximum(expected, 0) + 0.1
            cumul = np.cumsum(weights, axis=1)
            draw = rng.random(generate_samples) * cumul[:, -1]
            receivers = np.minimum((draw[:, None] >= cumul).sum(axis=1), 2)
            slots[rows, receivers, suit] -= 1
            hands[rows, receivers, card] += 1
            if card_hcp > 0:
                expected[rows, receivers] -= card_hcp * scale
        if len(aceking) == 0:
            return hands
        valid = self.validate_aces_kings_vec(hands, aceking, n_cards)
        if valid is None:
            valid = np.array([self.validate_aces_kings(h, aceking, n_cards) for h in hands], dtype=bool)
        picked = np.flatnonzero(valid)[:n_samples]
        if picked.shape[0] < n_samples:
            # Too few honour-consistent deals: fill up with the others, as the guided dealing does
            picked = np.concatenate([picked, np.flatnonzero(~valid)[:n_samples - picked.shape[0]]])
        return hands[picked]

    def _sample_cards_vec_guided(self, n_samples, c_hcp, c_shp, my_hand, rng, aceking, n_cards=32):
        #n_samples = 5
        if self.verbose:
            print("sample_cards_vec generating", n_samples, "Seed:", rng.bit_generator.state['state']['state'])
            t_start = time.time()
        deck = np.ones(n_cards, dtype=int)
        cards_in_suit = n_cards // 4

        for j in range(4):
            deck[cards_in_suit* (j  + 1) -1] = 14 - cards_in_suit
        
        #for i in range(4):
        #    deck[[7, 15, 23, 31]] = 1 + 13 - cards_in_suit

        # unseen A K
        ak = np.zeros(n_cards, dtype=int)
        #for i in range(4):
        #    ak[[0, 1, 8, 9, 16, 17, 24, 25]] = 1

        # Generate indices with the specified increments
        indices = [i for j in range(4) for i in ( j * cards_in_suit, j * cards_in_suit + 1)]

        # If we know about AK for some hand we must distribute it correctly
        if len(aceking) > 0:
            generate_samples = 2 * n_samples
        else:
            generate_samples = n_samples

        # Assign values to the specified indices
        ak[indices] = 1

        ak_out = ak - ak * my_hand
        ak_out_i_list = list(np.nonzero(ak_out)[0])
        ak_out_i = np.zeros((generate_samples, len(ak_out_i_list)), dtype=int)
        ak_out_i[:, :] = np.array(ak_out_i_list)

        my_hand_small = my_hand * (1 - ak)

        small = deck * (1 - ak)

        small_out = small - my_hand_small
        small_out_i_list = get_small_out_i(small_out)
        small_out_i = np.zeros((n_samples, len(small_out_i_list)), dtype=int)
        small_out_i[:, :] = np.array(small_out_i_list)

        # calculate missing hcp
        missing_hcp = 40 - binary.get_hcp(np.array([my_hand]))[0]

        if self.use_biddinginfo:
            #c_hcp = (lambda x: 4 * x + 10)(p_hcp.copy())
            c_shp = c_shp.reshape((3, 4))
            r_hcp = np.zeros((generate_samples, 3)) + c_hcp
            r_shp = np.zeros((generate_samples, 3, 4)) + c_shp

            if missing_hcp > 0:
                hcp_reduction_factor = round(self.hcp_reduction_factor * np.sum(r_hcp[0]) / missing_hcp,2)
            else:
                hcp_reduction_factor = 0

            shp_reduction_factor = self.shp_reduction_factor
        else:
            r_hcp = np.ones((generate_samples, 3)) 
            r_shp = np.ones((generate_samples, 3, 4))
            hcp_reduction_factor = 0
            shp_reduction_factor = 0

        lho_pard_rho = np.zeros((generate_samples, 3, n_cards), dtype=int)
        cards_received = np.zeros((generate_samples, 3), dtype=int)


        if self.verbose:
            print("Missing HCP   :", missing_hcp,"Expected HCP  :",r_hcp[0],"Expected Shape:","".join(map(str, r_shp[0])),
                  f"hcp_reduction_factor:{hcp_reduction_factor}  {self.hcp_reduction_factor}",
                  f"shp_reduction_factor:{shp_reduction_factor}  {self.shp_reduction_factor}")            

        # all AK's in the same hand
        # permuted shuffles each sample's row, drawing the same numbers as permutation row by row
        if (ak_out_i.shape[1] != 0):
            # print(ak_out_i.shape[1])
            ak_out_i = rng.permuted(ak_out_i, axis=1)
        small_out_i = rng.permuted(small_out_i, axis=1)

        s_all = np.arange(generate_samples)

        # distribute AK
        loop_counter = 0
        js = np.zeros(generate_samples, dtype=int)
        if sample_jit.usable((r_shp, np.float64), (r_hcp, np.float64), (cards_received, np.int64), (lho_pard_rho, np.int64)):
            # Every sample receives one honour per round (no hand can reach 13 cards),
            # so dealing to the samples with cards left is dealing to all of them
            sample_jit.deal(rng, ak_out_i, r_shp, r_hcp, cards_received, lho_pard_rho, np.full(3, 13), cards_in_suit, True,
                            self.use_biddinginfo, 3 * hcp_reduction_factor, self.use_biddinginfo, self.shp_reduction_factor)
            js[:] = ak_out_i.shape[1]
        while np.min(js) < ak_out_i.shape[1]:
            cards = ak_out_i[s_all, js]
            receivers = distr_ak_vec(r_shp[s_all, :, cards//cards_in_suit], r_hcp, rng)

            can_receive_cards = cards_received[s_all, receivers] < 13

            cards_received[s_all[can_receive_cards], receivers[can_receive_cards]] += 1
            lho_pard_rho[s_all[can_receive_cards], receivers[can_receive_cards], cards[can_receive_cards]] += 1
            if self.use_biddinginfo:
                r_hcp[s_all[can_receive_cards], receivers[can_receive_cards]] -= 3 * hcp_reduction_factor
                r_shp[s_all[can_receive_cards], receivers[can_receive_cards], cards[can_receive_cards] // cards_in_suit] -= self.shp_reduction_factor
            js[can_receive_cards] += 1
            loop_counter += 1  # Increment the loop counter

        valid_aces_kings = 0
        mask = np.zeros(generate_samples, dtype=bool) 
        valid = self.validate_aces_kings_vec(lho_pard_rho, aceking, n_cards)
        if valid is not None:
            # The first n_samples valid samples, as the loop below picks them
            first_valid = np.flatnonzero(valid)[:n_samples]
            mask[first_valid] = True
            valid_aces_kings = len(first_valid)
        else:
            for i in range(generate_samples):
                if self.validate_aces_kings(lho_pard_rho[i, :, :], aceking, n_cards):
                    mask[i] = True
                    valid_aces_kings += 1
                # We break when we have the needed samples
                if valid_aces_kings == n_samples:
                    break
                
        valid_samples = np.sum(mask)
        # Probably a problem with aces if we find less than 100, so we just ignore it and take the first up til n_samples
        # print("valid_aces_kings", valid_aces_kings, "valid_samples", valid_samples, "aceking", aceking, "n_samples", n_samples)
        if valid_samples < 100:
            mask = np.concatenate([
                np.ones(n_samples, dtype=bool),
                np.zeros(generate_samples - n_samples, dtype=bool)
            ])
        else:
            n_samples = valid_samples
        lho_pard_rho = lho_pard_rho[mask, :, :]
        s_all = s_all[mask]
        s_all = np.arange(len(s_all))  # Reset indices to [0, 1, 2, ..., n_samples - 1]
        r_hcp = r_hcp[mask]
        r_shp = r_shp[mask]
        cards_received = cards_received[mask]
        # distribute small cards
        js = np.zeros(n_samples, dtype=int)
        loop_counter = 0
        s_all_r = s_all[js < small_out_i.shape[1]]
        if sample_jit.usable((r_shp, np.float64), (r_hcp, np.float64), (cards_received, np.int64), (lho_pard_rho, np.int64)):
            sample_jit.deal(rng, small_out_i[:n_samples], r_shp, r_hcp, cards_received, lho_pard_rho, np.full(3, 13), cards_in_suit, False,
                            False, 0.0, True, self.shp_reduction_factor)
            js[:] = small_out_i.shape[1]
        while True:
            s_all_r = s_all[js < small_out_i.shape[1]]
            if len(s_all_r) == 0:
                break

            js_r = js[s_all_r]

            cards = small_out_i[s_all_r, js_r]
            receivers = distr_vec(r_shp[s_all_r, :, cards//cards_in_suit], rng)

            #check if trump queen is blocked
            can_receive_cards = cards_received[s_all_r, receivers] < 13

            cards_received[s_all_r[can_receive_cards], receivers[can_receive_cards]] += 1
            lho_pard_rho[s_all_r[can_receive_cards], receivers[can_receive_cards], cards[can_receive_cards]] += 1
            r_shp[s_all_r[can_receive_cards], receivers[can_receive_cards], cards[can_receive_cards] // cards_in_suit] -= self.shp_reduction_factor
            js[s_all_r[can_receive_cards]] += 1

            # This loop_counter stops the handgeneration, and might be implemented to stop instead of using time to get last cards distributed
            # This can result in hands with 12 cards, and interestingly the bidding can be OK with 12 cards, and also single dummy is fine
            # But after implementing the option of Double Dummy for opening lead it is a problem
            # So we could just ship the boards where a player has 12 cards, but for now we just remove the counter
            loop_counter += 1  # Increment the loop counter
            #if loop_counter >= 250:  # Check if the counter reaches 76
            #    print("Loop counter >= 76")
            #    break  #

        if self.verbose:
            print("Loops to deal the hands", loop_counter)
       
        if self.use_biddinginfo:

            # re-apply constraints
            # This is in principle just to reduce the number of samples for performance
            accept_hcp = np.ones(n_samples).astype(bool)
            
            for i in range(3):
                if np.round(c_hcp[i]) >= 11:
                    accept_hcp &= binary.get_hcp(lho_pard_rho[:, i, :]) >= np.round(c_hcp[i]) - 5

            #if self.verbose:
            #    print(f'sample_cards_vec took {(time.time() - t_start):0.4f} Deals hcp accepted: {np.sum(accept_hcp)}')

            accept_shp = np.ones(n_samples).astype(bool)

            for i in range(3):
                for j in range(4):
                    if np.round(c_shp[i, j] < 2):
                        accept_shp &= np.sum(lho_pard_rho[:, i, (j*cards_in_suit):((j+1)*cards_in_suit)], axis=1) <= np.round(c_shp[i, j]) + 1
                    if np.round(c_shp[i, j] >= 6):
                        accept_shp &= np.sum(lho_pard_rho[:, i, (j*cards_in_suit):((j+1)*cards_in_suit)], axis=1) >= np.round(c_shp[i, j]) - 1

            #if self.verbose:
            #    print(f'sample_cards_vec took {(time.time() - t_start):0.4f} Deals shape accepted: {np.sum(accept_shp)}')

            accept = accept_hcp & accept_shp

            accepted = np.sum(accept)
            if self.verbose:
                print(f'sample_cards_vec took {(time.time() - t_start):0.4f} Deals: {accepted}')
            # If we have filtered to many away just return all samples - performance            
            if accepted >= n_samples / 2:
                return lho_pard_rho[accept]
            else:
                return lho_pard_rho
        else:
            return lho_pard_rho

    def validate_aces_kings_vec(self, hands, aceking, n_cards):
        """validate_aces_kings for every sample of hands (samples, 3, n_cards) at once;
        None when the per-sample loop must be used."""
        n = hands.shape[0]
        if len(aceking) == 0:
            return np.ones(n, dtype=bool)
        if len(aceking) > hands.shape[1]:
            return None
        cards_per_suit = int(n_cards / 4)
        valid = np.ones(n, dtype=bool)
        for seat, (_, constraint) in enumerate(aceking.items()):
            if constraint[1] == -1 and constraint[2] == -1 and constraint[3] == 0:
                continue
            hand = hands[:, seat, :]
            count_aces = np.zeros(n, dtype=np.int64)
            count_kings = np.zeros(n, dtype=np.int64)
            for s in range(4):
                count_aces += hand[:, s * cards_per_suit] == 1
                count_kings += hand[:, s * cards_per_suit + 1] == 1
            queen = np.full(n, -1, dtype=np.int64)
            # NT
            if constraint[0] != 4:
                # Check trump king
                trump_king = hand[:, constraint[0] * cards_per_suit + 1] == 1
                count_aces += trump_king
                count_kings -= trump_king
                queen = hand[:, constraint[0] * cards_per_suit + 2]
            if constraint[1] != -1:
                valid &= (count_aces == constraint[1]) | (count_aces == constraint[1] + 3)
            if constraint[2] != -1:
                valid &= count_kings == constraint[2]
            if constraint[3] != -1:
                valid &= queen == constraint[3]
        return valid

    def validate_aces_kings(self, hands, aceking, n_cards):
        if len(aceking) == 0:
            return True
        cards_per_suit = int(n_cards / 4)
        for seat, (_, constraint) in enumerate(aceking.items()):
            if constraint[1] == -1 and constraint[2] == -1 and constraint[3] == 0:
                continue
            # Use plain Python list to avoid numpy scalar operations (called in tight loop)
            hand_list = hands[seat].tolist() if hasattr(hands[seat], 'tolist') else list(hands[seat])
            # Count aces (first element of each suit group) and kings (second element)
            count_aces = 0
            count_kings = 0
            for s in range(4):
                if hand_list[s * cards_per_suit] == 1:
                    count_aces += 1
                if hand_list[s * cards_per_suit + 1] == 1:
                    count_kings += 1
            queen = -1
            # NT
            if constraint[0] != 4:
                # Check trump king
                if hand_list[constraint[0] * cards_per_suit + 1] == 1:
                    count_aces += 1
                    count_kings -= 1
                queen = hand_list[constraint[0] * cards_per_suit + 2]
            if constraint[1] != -1:
                if count_aces != constraint[1] and count_aces != constraint[1] + 3:
                    return False
            if constraint[2] != -1:
                if count_kings != constraint[2]:
                    return False
            if constraint[3] != -1:
                if queen != constraint[3]:
                    return False


        return True
    
    @staticmethod
    def predict_bidding_info(A, models):
        """HCP and shape for LHO, partner and RHO (in that order) from the auction A.
        Each bidding info network reads the whole auction as its own system, so when the
        opponents play another system and we have their network, LHO and RHO come from
        it, and partner from ours."""
        p_hcp, p_shp = models.binfo_model.pred_fun(A)
        opponent_binfo_model = getattr(models, 'opponent_binfo_model', None)
        if opponent_binfo_model is not None and opponent_binfo_model is not models.binfo_model:
            o_hcp, o_shp = opponent_binfo_model.pred_fun(A)
            p_hcp = np.array(p_hcp)
            p_shp = np.array(p_shp)
            p_hcp[..., [0, 2]] = o_hcp[..., [0, 2]]
            p_shp[..., 0:4] = o_shp[..., 0:4]
            p_shp[..., 8:12] = o_shp[..., 8:12]
        return p_hcp, p_shp

    def get_bidding_info(self, n_steps, auction, nesw_i, hand, vuln, models):
        assert n_steps > 0, "n_steps should be greater than zero"
        A = binary.get_auction_binary_sampling(n_steps, auction, nesw_i, hand, vuln, models, models.n_cards_bidding)
        p_hcp, p_shp = self.predict_bidding_info(A, models)

        p_hcp = p_hcp.reshape((-1, n_steps, 3))[:, -1, :]
        p_shp = p_shp.reshape((-1, n_steps, 12))[:, -1, :]

        c_hcp = (lambda x: 4 * x + 10)(p_hcp.copy())
        c_shp = (lambda x: 1.75 * x + 3.25)(p_shp.copy())

        if self.verbose:
            print("Player: ", 'NESW'[nesw_i], "Hand: ", hand_to_str(hand[0],models.n_cards_bidding))
            print("HCP: ", c_hcp)
            print("Shape: ", c_shp)

        return c_hcp, c_shp

    @staticmethod
    def predict_belief_patterns(A, models):
        """Shape probabilities (batch, steps, 3, 560) for LHO, partner and RHO from the auction A,
        or None without a belief model. Like predict_bidding_info LHO and RHO come from the
        opponents' network when we have one; if that is a plain bidding info model, None."""
        binfo_model = models.binfo_model
        if not getattr(binfo_model, 'is_belief', False):
            return None
        patterns = np.array(binfo_model.pred_fun_belief(A)[2])
        opponent_binfo_model = getattr(models, 'opponent_binfo_model', None)
        if opponent_binfo_model is not None and opponent_binfo_model is not binfo_model:
            if not getattr(opponent_binfo_model, 'is_belief', False):
                return None
            o_patterns = opponent_binfo_model.pred_fun_belief(A)[2]
            patterns[..., [0, 2], :] = o_patterns[..., [0, 2], :]
        return patterns

    def belief_shapes(self, n_steps, auction, nesw_i, hand, vuln, models):
        """The shape combinations of the three hidden hands that fit the cards we do not hold,
        as a dict: shapes (k, 3, 4) int8; belief (k,), the product of the belief model's
        probabilities of the three shapes, normalised; prior (k,), the chance in random deals;
        proposal (k,), what the deals are drawn from (belief, mixed with prior when weighting);
        keys_sorted and order to look a combination up (see shape_keys).
        None without a belief model, when belief_share is 0 or when no combination is likely."""
        if self.belief_share <= 0 or not getattr(models.binfo_model, 'is_belief', False):
            return None
        key = (tuple(auction), nesw_i, hand.tobytes(), tuple(vuln), id(models.binfo_model), id(getattr(models, 'opponent_binfo_model', None)))
        if key in self._belief_cache:
            return self._belief_cache[key]
        A = binary.get_auction_binary_sampling(n_steps, auction, nesw_i, hand, vuln, models, models.n_cards_bidding)
        patterns = self.predict_belief_patterns(A, models)
        result = None
        if patterns is not None:
            p_lho, p_pard, p_rho = patterns.reshape((-1, n_steps, 3, N_PATTERNS))[0, -1].astype(np.float64)
            # The cards of each suit we do not hold (the last slot of a suit counts its small cards)
            unseen = 13 - hand.reshape(4, -1).sum(axis=1).astype(np.int16)
            fits = (SHAPE_PATTERNS <= unseen).all(axis=1)
            a = np.flatnonzero(fits & (p_lho > 0))
            b = np.flatnonzero(fits & (p_pard > 0))
            # Every pair of LHO and partner shapes; RHO gets the rest, which adds up to 13 by itself
            rest = unseen - SHAPE_PATTERNS[a][:, None, :].astype(np.int16) - SHAPE_PATTERNS[b][None, :, :]
            ok = (rest >= 0).all(axis=2)
            ia, ib = np.nonzero(ok)
            rest = rest[ia, ib]
            weights = p_lho[a[ia]] * p_pard[b[ib]] * p_rho[pattern_index(rest)]
            total = weights.sum()
            if total > 0:
                shapes = np.stack([SHAPE_PATTERNS[a[ia]], SHAPE_PATTERNS[b[ib]], rest.astype(np.int8)], axis=1)
                belief = weights / total
                # The chance of each combination in random deals: per suit, the ways to split its
                # unseen cards into these three lengths
                log_ways = (LOG_FACTORIAL[unseen].sum() - LOG_FACTORIAL[shapes.astype(np.int64)].sum(axis=(1, 2)))
                prior = np.exp(log_ways - log_ways.max())
                prior /= prior.sum()
                proposal = belief
                if self.belief_weighting:
                    proposal = (1 - self.belief_defensive) * belief + self.belief_defensive * prior
                keys = shape_keys(shapes)
                order = np.argsort(keys)
                result = {'shapes': shapes, 'belief': belief, 'prior': prior, 'proposal': proposal,
                          'keys_sorted': keys[order], 'order': order}
                if self.verbose:
                    top = np.argsort(-weights)[:3]
                    print("Belief shapes LHO/partner/RHO, most likely:",
                          ", ".join(f"{'/'.join('-'.join(map(str, s)) for s in shapes[i])} {weights[i] / total:.3f}" for i in top))
        self._belief_cache[key] = result
        return result

    def process_bidding(self, player, lho_pard_rho, min_scores_lho, min_scores_partner, min_scores_rho, 
                    auction, nesw_i, hand, vuln, models, index, actual_bids, n_steps, size, model, verbose):
        position = player["position"]
        bid_count = player["bid_count"]
        actual_bids = player["actual_bids"]        
        if bid_count > 0:
            # The score of a sample depends only on the hand of this position, and the same
            # hands are drawn again in the later sampling rounds of this auction
            context = ('process_bidding', id(model), (nesw_i + position) % 4, tuple(auction), tuple(vuln), n_steps, index, size, tuple(actual_bids))
            min_scores = self.cached_rows(context, lho_pard_rho[:, position-1, :],
                                          lambda hands: self.compute_position_bid_scores(position, hands, auction, nesw_i, hand, vuln, models, index, actual_bids, n_steps, size, model, verbose))
            min_scores = min_scores.astype(min_scores_lho.dtype, copy=False)

            # Filter samples and update all min scores arrays based on `exclude_samples`
            mask = min_scores >= self.exclude_samples
            lho_pard_rho = lho_pard_rho[mask]
            min_scores_lho = min_scores_lho[mask]
            min_scores_partner = min_scores_partner[mask]
            min_scores_rho = min_scores_rho[mask]
            # Now update the min scores based on response from the NN
            if position == 1:
                min_scores_lho = min_scores[mask]
            if position == 2:
                min_scores_partner = min_scores[mask]
            if position == 3:
                min_scores_rho = min_scores[mask]
            
        else:
            if verbose:
                print(f"No bidding for position {position}")
        return lho_pard_rho, min_scores_lho, min_scores_partner, min_scores_rho

        
    def filter_samples_by_bidding(self, players, lho_pard_rho, auction, nesw_i, hand, vuln, models, index, n_steps, size, order_stats):
        """The deals consistent with every player's bids, checked in the order of players, and
        each player's scores; None if no deal is left. order_stats (if given) gets the share of
        the deals each player keeps."""
        # Initialize min scores arrays for each position
        min_scores_lho = np.ones(lho_pard_rho.shape[0], dtype=np.float32)
        min_scores_partner = np.ones(lho_pard_rho.shape[0], dtype=np.float32)
        min_scores_rho = np.ones(lho_pard_rho.shape[0], dtype=np.float32)
        for player in players:
            n_before = lho_pard_rho.shape[0]
            # Call process_bidding for the current player, updating all `min_scores` arrays
            lho_pard_rho, min_scores_lho, min_scores_partner, min_scores_rho = self.process_bidding(
                player, lho_pard_rho, min_scores_lho, min_scores_partner, min_scores_rho,
                auction, nesw_i, hand, vuln, models, index, player["actual_bids"], n_steps, size, models.bidder_model if player["position"] == 2 else models.opponent_model, self.verbose
            )
            if order_stats is not None and player["bid_count"] > 0:
                order_stats[player["position"]] = lho_pard_rho.shape[0] / n_before
            #print(f"Processed bidding for player {player['position']} lho_pard_rho shape", lho_pard_rho.shape)
            if lho_pard_rho.shape[0] == 0:
                return None
        return lho_pard_rho, min_scores_lho, min_scores_partner, min_scores_rho

    def compute_position_bid_scores(self, position, position_hands, auction, nesw_i, hand, vuln, models, index, actual_bids, n_steps, size, model, verbose):
        """For each hand of the position, the lowest score the bidder gives the bids actually made."""
        X = np.zeros((position_hands.shape[0], n_steps, size), dtype=np.float16)
        # Create the input for bidding sequence - we use our hand and will overwrite it in next step
        A = binary.get_auction_binary_sampling(n_steps, auction, (nesw_i + position) % 4, hand, vuln, models, models.n_cards_bidding)
        X[:, :, :] = A
        # Overwrite hand information withthe samples
        X[:, :, 7+index:7+models.n_cards_bidding+index] = position_hands[:, np.newaxis, :]
        X[:, :, 2+index] = (binary.get_hcp(position_hands).reshape((-1, 1)) - 10) / 4
        X[:, :, 3+index:7+index] = (binary.get_shape(position_hands).reshape((-1, 1, 4)) - 3.25) / 1.75

        # Predict bids based on the model for the specific position
        sample_bids, _ = model.pred_fun_seq(X)
        if verbose:
            print("Model:   ", os.path.basename(model.model_path), "position", position, "bids", sample_bids.shape, "Exclude samples", self.exclude_samples)

        sample_bids = sample_bids.reshape((position_hands.shape[0], n_steps, -1))

        # Update min scores based on actual bids
        min_scores = np.ones(position_hands.shape[0], dtype=np.float32)
        for i in range(n_steps):
            if actual_bids[i] not in (bidding.BID2ID['PAD_START'], bidding.BID2ID['PAD_END']):
                min_scores = np.minimum(min_scores, sample_bids[:, i, actual_bids[i]])
        return min_scores

    def sample_cards_auction(self, auction, nesw_i, hand_str, vuln, n_samples, rng, models, old_c_hcp, old_c_shp, aceking, extend_samples = True, verbose = False, shape_pool=None):
        hand = binary.parse_hand_f(models.n_cards_bidding)(hand_str)
        n_steps = binary.calculate_step_bidding_info(auction)
        bids = 4 if models.model_version >= 2 else 3
        if verbose:
            print("sample_cards_auction, nsteps=", n_steps)
            print("NS: ", models.ns, "EW: ", models.ew, "Auction: ", auction)
            print("hand", hand_str)
            print("nesw_i", nesw_i)
            print("n_samples", n_samples)
            print("aceking", aceking)
        
        if old_c_shp is None:            
            c_hcp, c_shp = self.get_bidding_info(n_steps, auction, nesw_i, hand, vuln, models)
            c_hcp = c_hcp[0]
            c_shp = c_shp[0]
        else:
            c_hcp = old_c_hcp
            c_shp = old_c_shp

        belief = self.belief_shapes(n_steps, auction, nesw_i, hand, vuln, models)
        lho_pard_rho = self.sample_cards_vec(n_samples, c_hcp, c_shp, hand.reshape(models.n_cards_bidding), rng, aceking, models.n_cards_bidding, shape_pool, belief)

        # Consider saving the generated boards, and add the result from previous sampling to this output
        n_samples = lho_pard_rho.shape[0]
        assert n_samples > 0, "No samples found"
        if verbose:
            print(f"n_samples {n_samples} from bidding info")

        n_steps = binary.calculate_step_bidding(auction)

        #print(auction)

        index = 0 if models.model_version == 0 or models.ns == -1 else 2
            
        size = 7 + models.n_cards_bidding + index + bids*40
        
        # Initialize the players list with a loop to get bid information for each position
        players = []
        for i in range(1, 4):
            actual_bids, bid_count = bidding.get_bid_ids(auction, (nesw_i + i) % 4, n_steps)
            players.append({
                "position": i,
                "bid_count": bid_count,
                "actual_bids": actual_bids,
                "active": any(x > 2 for x in actual_bids)
            })
        lho_bid_count = players[0]["bid_count"]
        pard_bid_count = players[1]["bid_count"]
        rho_bid_count = players[2]["bid_count"]
        

        # Calculate the total bid_count for all players
        total_bid_count = sum(player["bid_count"] for player in players)
        if total_bid_count == 0:
            # No bidding yet, so we just return the first samples
            quality = 1
            bidding_scores = np.ones(self.sample_hands_auction, dtype=np.float32)
            accepted_samples = lho_pard_rho[:self.sample_hands_auction]
            return accepted_samples, bidding_scores, c_hcp, c_shp, quality


        # Rearrange the players in the order [2, 3, 1]
        players = [players[1], players[2], players[0]]

        # We will now validate the generated deals against the actual bidding, one player at a
        # time. A deal is dropped as soon as one player's bids are too unlikely with it, so the
        # players that drop the most deals are checked first: the order is learned from the
        # earlier sampling rounds for this auction. The deals kept and their scores do not
        # depend on the order (every deal is scored on its own).
        order_key = (tuple(auction), nesw_i, hand.tobytes())
        order_stats = self._order_stats.setdefault(order_key, {})
        if all(p["position"] in order_stats for p in players if p["bid_count"] > 0):
            ordered_players = sorted(players, key=lambda p: order_stats.get(p["position"], 1.0))
        else:
            ordered_players = players  # learn from the usual order first

        result = self.filter_samples_by_bidding(ordered_players, lho_pard_rho, auction, nesw_i, hand, vuln, models, index, n_steps, size, order_stats)
        if ordered_players != players and (result is None or result[0].shape[0] <= 1):
            # With two deals or more left, every player's batch had two deals or more, in the
            # usual order too. With fewer, the usual order may have scored a deal alone, and a
            # batch of one can differ in the last bit: then check the deals in the usual order
            # (the deals already scored in batches come from the cache).
            result = self.filter_samples_by_bidding(players, lho_pard_rho, auction, nesw_i, hand, vuln, models, index, n_steps, size, None)
        if result is None:
            bidding_scores = []
            quality = -1
            return lho_pard_rho[:0], bidding_scores, c_hcp, c_shp, quality
        lho_pard_rho, min_scores_lho, min_scores_partner, min_scores_rho = result

        min_scores = np.ones(lho_pard_rho.shape[0], dtype=np.float32)

        max_distance = lho_bid_count + 2 * pard_bid_count + rho_bid_count  # Replace with the maximum possible distance in your context
        if self.use_distance:
            # Vectorized distance calculation (avoids numpy scalar overhead in loop)
            distances = ((1 - min_scores_lho) * lho_bid_count + 2 * (1 - min_scores_partner) * pard_bid_count + (1 - min_scores_rho) * rho_bid_count)

            #if distances[i] < max_distance * (1-self.bid_accept_threshold_bidding) :
            #    print(abs_diff_lho * lho_bids, 2 * abs_diff_partner * pard_bids, abs_diff_rho * rho_bids, no_of_bids)
            #    print(i, distances[i], hand_to_str(lho_pard_rho[i, 0:1, :], models.n_cards_bidding), round(abs_diff_lho,3), hand_to_str(lho_pard_rho[i, 1:2, :], models.n_cards_bidding),round(abs_diff_partner,3), hand_to_str(lho_pard_rho[i, 2:3, :], models.n_cards_bidding),round(abs_diff_rho,3))

            # Normalize the total distance to a scale between 0 and 100
            if verbose:
                print("Max distance", max_distance, lho_bid_count, pard_bid_count, rho_bid_count)

            scaled_distance_A = (max_distance - distances) / max_distance
            #print("scaled_distance_A: ", scaled_distance_A.shape)
            sorted_indices = np.argsort(scaled_distance_A)[::-1]

            bidding_scores = scaled_distance_A[sorted_indices]
            #print(sorted_indices[bidding_scores >= 0])
            # Reorder the original lho_pard_rho array based on the sorted indices
            samples = lho_pard_rho[sorted_indices][bidding_scores >= 0]
            bidding_scores = bidding_scores[bidding_scores >= 0]
        else:
            min_scores = np.minimum(min_scores_rho, min_scores)
            min_scores = np.minimum(min_scores_partner, min_scores)
            min_scores = np.minimum(min_scores_lho, min_scores)
            # Get the indices that would sort min_scores in descending order
            sorted_indices = np.argsort(min_scores)[::-1]
            # Extract scores based on the sorted indices
            bidding_scores = min_scores
            samples = lho_pard_rho[sorted_indices]


        if verbose:
            print("Samples after bidding distance: ", len(samples))
            print("Bidding scores after bidding distance: ", bidding_scores.shape)

        if belief is not None and self.belief_weighting and self.belief_share > 0 and len(bidding_scores) > 0:
            # All the deals were belief deals: thin the accepted ones by their weights
            keep = self.belief_keep(samples, bidding_scores >= self.bidding_threshold_sampling, belief, rng)
            if verbose:
                print(f"Belief weighting keeps {keep.sum()} of {len(keep)} deals")
            samples = samples[keep]
            bidding_scores = bidding_scores[keep]

        if len(bidding_scores) == 0:
            return samples, bidding_scores, c_hcp, c_shp, -1

        # How much to trust the bidding for the samples
        accepted_samples = samples[bidding_scores >= self.bidding_threshold_sampling]
        if verbose:
            print("Samples after bidding filtering: ", len(accepted_samples), " Threshold: ", self.bidding_threshold_sampling)

        # If we havent found enough samples, just return the minimum number from configuration
        if (len(accepted_samples) < self._min_sample_hands_auction) and extend_samples:
            if self.use_distance:
                if verbose:
                    print(f"Only found {len(samples[bidding_scores >= self.bid_accept_threshold_bidding])} {self._min_sample_hands_auction}")
            else:
                if verbose:
                    print(f"Only found {len(accepted_samples)} {self._min_sample_hands_auction}")
            accepted_samples = samples[:self._min_sample_hands_auction]

        if len(accepted_samples) == 0:
            if verbose:
                print(f"No samples found. Extend={extend_samples}")
            return accepted_samples, [], c_hcp, c_shp, -1
        
        #accepted_samples = accepted_samples[top_indices_sorted]
        bidding_scores = bidding_scores[:len(accepted_samples)]
        quality = np.mean(bidding_scores)
        if verbose:
            print("Returning", len(accepted_samples), extend_samples, quality, bidding_scores.shape[0])

        return accepted_samples, bidding_scores, c_hcp, c_shp, quality


    def count_combinations(self, n, k):
        if k > n - k:  # Use the property that C(n, k) == C(n, n-k)
            k = n - k
        return math.factorial(n) // (math.factorial(k) * math.factorial(n - k))

    def shuffle_cards(self, hidden_cards, shown_out_suits, n_cards_play, rng, models):
        if self.verbose:    
            print(f"{Fore.YELLOW}Called shuffle_cards - {rng.bit_generator.state['state']['state']}{Fore.RESET}")

        cards_in_suit = n_cards_play // 4
        cards_for_h1 = len(hidden_cards) // 2
        # distribute all cards of suits which are known to have shown out
        cards_shownout_suits = []
        for i, suits in enumerate(shown_out_suits):
            for suit in suits:
                for card in filter(lambda x: x // cards_in_suit == suit, hidden_cards):
                    if i == 1:
                        cards_for_h1 -= 1
                    cards_shownout_suits.append(card)

        cards_to_shuffle = [c for c in hidden_cards if c not in cards_shownout_suits]

        if self.verbose:
            print("shown_out_suits", shown_out_suits)
            print("cards_shownout_suits", cards_shownout_suits)
            print("cards_to_shuffle", cards_to_shuffle)

        n_samples = self.count_combinations(len(cards_to_shuffle), cards_for_h1)
        h1_h2 = np.zeros((n_samples, 2, n_cards_play), dtype=int)

        # distribute the known cards
        for i, suits in enumerate(shown_out_suits):
            for suit in suits:
                for card in filter(lambda x: x // cards_in_suit == suit, hidden_cards):
                    #print(f"card: {card}, suit: {suit}, i: {i}")
                    if i == 0:
                        h1_h2[:, 1, card] += 1
                    if i == 1:
                        h1_h2[:, 0, card] += 1

        def split_into_two(arr, k):
            n = len(arr)
            result = []
            
            # Generate all possible combinations of size k from the array
            for comb in itertools.combinations(arr, k):
                remaining = list(set(arr) - set(comb))  # The complement set
                result.append((list(comb), remaining))  # Add the combination and its complement            
            return result

        cards = np.arange(len(cards_to_shuffle))
        if self.verbose:
            print(f"Create combinations with {cards_for_h1} cards for h1. Hidden cards: {len(cards_to_shuffle)}. Combinations: {n_samples} ")
        combinations = split_into_two(cards, cards_for_h1)
        assert len(combinations) == n_samples, f"Expected {n_samples} combinations, got {len(combinations)}"

        for i,comb in enumerate(combinations):
            for j in range(cards_for_h1):
                h1_h2[i, 0, cards_to_shuffle[comb[0][j]]] += 1
            for j in range(len(cards_to_shuffle) - cards_for_h1):
                h1_h2[i, 1, cards_to_shuffle[comb[1][j]]] += 1
        return h1_h2, False

    # shuffle the cards between the 2 hidden hands
    def shuffle_cards_bidding_info(self, n_samples, auction, hand_str, public_hand_str, vuln, known_nesw, h_1_nesw, h_2_nesw, current_trick, hidden_cards, cards_played, shown_out_suits, rng, models):
        hand = binary.parse_hand_f(models.n_cards_bidding)(hand_str)
        if self.verbose:    
            print(f"{Fore.YELLOW}Called shuffle_cards_bidding_info {n_samples} - {rng.bit_generator.state['state']['state']}{Fore.RESET}")
            print(f"hand_str: {hand_str}, hand: {hand}, Auction: {auction}, use bidding_info: {self.use_biddinginfo} hidden: {hidden_cards}")

        # This is a constant and should probably be define globally
        card_hcp = [4, 3, 2, 1, 0, 0, 0, 0] * 4
        cards_in_suit = models.n_cards_play // 4

        # If we are declarer (or dummy) and they did not bid, we will not use bidding info.

        h1_passive = all(item in {"PASS", "PAD_START"} for item in auction[h_1_nesw::4])
        h2_passive = all(item in {"PASS", "PAD_START"} for item in auction[h_2_nesw::4])

        #print(f"h1_passive: {h1_passive}, h2_passive: {h2_passive}")
        use_bidding_info_stats = self.use_biddinginfo and not (h1_passive and h2_passive)

        if use_bidding_info_stats:
            n_steps = binary.calculate_step_bidding_info(auction)

            if self.verbose:
                print("auction", auction)
                print("n_steps", n_steps)
                print("known_nesw", known_nesw)
                print("hand", hand_str)
                print("vuln", vuln)
                print("n_cards_bidding", models.n_cards_bidding)
            A = binary.get_auction_binary_sampling(n_steps, auction, known_nesw, hand, vuln, models, models.n_cards_bidding)
            #print(f"{Fore.YELLOW}Created A {rng.bit_generator.state['state']['state']}{Fore.RESET}")
            #print(A.shape)
            #for i in range(A.shape[1]):
            #    arr_bytes = A[:,i,:].tobytes()  # Convert the array to bytes
            #    print(f"{Fore.YELLOW}Hash of A{i}: {hashlib.sha256(arr_bytes).hexdigest()} {Fore.RESET}")  # Compute a SHA-256 hashhashlib.sha256(arr_bytes).hexdigest() 
            #print(A[:,0,:])

            p_hcp, p_shp = self.predict_bidding_info(A, models)

            p_hcp = p_hcp.reshape((-1, n_steps, 3))[:, -1, :]
            p_shp = p_shp.reshape((-1, n_steps, 12))[:, -1, :]

            def f_trans_hcp(x): return 4 * x + 10
            def f_trans_shp(x): return 1.75 * x + 3.25

            p_hcp = f_trans_hcp(p_hcp[0, [(h_1_nesw - known_nesw) % 4 - 1, (h_2_nesw - known_nesw) % 4 - 1]])
            p_shp = f_trans_shp(p_shp[0].reshape((3, 4))[[(h_1_nesw - known_nesw) % 4 - 1, (h_2_nesw - known_nesw) % 4 - 1], :])


            # we get an average hcp and distribution from bidding info
            # this average is used to distribute the cards
            # so the final hands are close to stats
            # we need to count the hcp missing and compare it to stats

            missing_hcp = 40 - (binary.get_hcp(hand)[0] + binary.get_hcp(binary.parse_hand_f(models.n_cards_bidding)(public_hand_str))[0])
            if missing_hcp > 0:
                hcp_reduction_factor = round(self.hcp_reduction_factor * np.sum(p_hcp) / missing_hcp, 2)
            else:
                hcp_reduction_factor = 0
                    
            shp_reduction_factor = self.shp_reduction_factor

            if self.verbose:
                print("P_hcp",np.sum(p_hcp),"missing_hcp:", missing_hcp, "hcp_reduction_factor",hcp_reduction_factor, "shp_reduction_factor" ,shp_reduction_factor)

            # acknowledge all played cards
            for i, cards in enumerate(cards_played):
                for c in cards:
                    p_hcp[i] -= card_hcp[c] * hcp_reduction_factor
                    suit = c // cards_in_suit
                    p_shp[i, suit] -= shp_reduction_factor

            if len(current_trick) in {1, 2, 3}:
                indices = [(0, 0), (0, 1), (1, 0), (0, 2)]  # (i, card_index) pairs for each trick length
                for i, card_index in indices[:len(current_trick)]:
                    card = current_trick[card_index]
                    p_hcp[i] -= card_hcp[card] * hcp_reduction_factor
                    p_shp[i, card // cards_in_suit] -= shp_reduction_factor
                    #print("p_hcp: ", p_hcp, "p_shp: ", p_shp)
        
            r_hcp = np.zeros((n_samples, 2)) + p_hcp
            r_shp = np.zeros((n_samples, 2, 4)) + p_shp
        else:
            if self.verbose:
                print(f"We do not use the bidding info. Opponents passive={h1_passive and h2_passive}")
            shp_reduction_factor = 0
            hcp_reduction_factor = 0
            # we do not use the bidding info
            r_hcp = np.ones((n_samples, 2))
            r_shp = np.ones((n_samples, 2, 4))

        n_cards_to_receive = np.array([len(hidden_cards) // 2, len(hidden_cards) - len(hidden_cards) // 2], dtype=int)
        h1_h2 = np.zeros((n_samples, 2, models.n_cards_play), dtype=int)
        cards_received = np.zeros((n_samples, 2), dtype=int)

        # distribute all cards of suits which are known to have shown out
        cards_shownout_suits = []
        for i, suits in enumerate(shown_out_suits):
            for suit in suits:
                for card in filter(lambda x: x // cards_in_suit == suit, hidden_cards):
                    other_hand_i = (i + 1) % 2
                    h1_h2[:, other_hand_i, card] += 1
                    cards_received[:, other_hand_i] += 1
                    if use_bidding_info_stats:
                        p_hcp[other_hand_i] -= card_hcp[card] * hcp_reduction_factor
                        # As we know it is a void, then this will have no effect
                        p_shp[other_hand_i, suit] -= shp_reduction_factor
                    cards_shownout_suits.append(card)

        # With only 10 cards left we don't want to bias hcp and just sample all cards at once
        hidden_cards = [c for c in hidden_cards if c not in cards_shownout_suits]
        if len(hidden_cards) > 10:
            ak_cards = [c for c in hidden_cards if c in {0, 1, 8, 9, 16, 17, 24, 25}]
            small_cards = [c for c in hidden_cards if c not in {0, 1, 8, 9, 16, 17, 24, 25}]
        else:
            ak_cards = []
            small_cards = hidden_cards
        #print("hidden_cards", hidden_cards)

        ak_out_i = np.zeros((n_samples, len(ak_cards)), dtype=int)
        # Fill all samples with the missing AK
        ak_out_i[:, :] = np.array(ak_cards)
        # Shuffle AK in all samples
        ak_out_i = rng.permuted(ak_out_i, axis=1)
        small_out_i = np.zeros((n_samples, len(small_cards)), dtype=int)
        small_out_i[:, :] = np.array(small_cards)
        small_out_i = rng.permuted(small_out_i, axis=1)


        s_all = np.arange(n_samples)

        n_max_cards = np.zeros((n_samples, 2), dtype=int) + n_cards_to_receive

        js = np.zeros(n_samples, dtype=int)
        use_jit = sample_jit.usable((r_shp, np.float64), (r_hcp, np.float64), (cards_received, np.int64), (h1_h2, np.int64))
        if use_jit:
            sample_jit.deal(rng, ak_out_i, r_shp, r_hcp, cards_received, h1_h2, n_cards_to_receive, cards_in_suit, True,
                            use_bidding_info_stats, 3 * hcp_reduction_factor, use_bidding_info_stats, shp_reduction_factor)
            js[:] = ak_out_i.shape[1]
        # Distribute AK
        loop = 0
        while True:
            s_all_r = s_all[js < ak_out_i.shape[1]]
            if len(s_all_r) == 0:
                break
            #print("r_hcp[s_all_r]: ", r_hcp[s_all_r])

            js_r = js[s_all_r]
            cards = ak_out_i[s_all_r, js_r]
            receivers = distr_ak_vec(r_shp[s_all_r, :, cards//cards_in_suit], r_hcp[s_all_r], rng)

            invalid_receivers = receivers[receivers >= cards_received.shape[1]]

            if invalid_receivers.size > 0:
                print(f"Invalid receivers indices: {invalid_receivers}, shape[1]={cards_received.shape[1]}")

            can_receive_cards = cards_received[s_all_r, receivers] < n_max_cards[s_all_r, receivers]

            cards_received[s_all_r[can_receive_cards], receivers[can_receive_cards]] += 1
            h1_h2[s_all_r[can_receive_cards], receivers[can_receive_cards], cards[can_receive_cards]] += 1
            # we update stats from bidding_info so lower odds to get next honor card
            # Above we use hcp / 1.2, but here it is fixed to 3
            if use_bidding_info_stats:
                r_hcp[s_all_r[can_receive_cards], receivers[can_receive_cards]] -= 3 * hcp_reduction_factor
                r_shp[s_all_r[can_receive_cards], receivers[can_receive_cards], cards[can_receive_cards] // cards_in_suit] -= shp_reduction_factor
            js[s_all_r[can_receive_cards]] += 1
            loop += 1
        #print("Loop counter", loop)

        js = np.zeros(n_samples, dtype=int)
        if use_jit:
            sample_jit.deal(rng, small_out_i, r_shp, r_hcp, cards_received, h1_h2, n_cards_to_receive, cards_in_suit, False,
                            False, 0.0, True, shp_reduction_factor)
            js[:] = small_out_i.shape[1]
        loop = 0
        while True:
            s_all_r = s_all[js < small_out_i.shape[1]]
            if len(s_all_r) == 0:
                break

            js_r = js[s_all_r]
            cards = small_out_i[s_all_r, js_r]
            receivers = distr_vec(r_shp[s_all_r, :, cards//cards_in_suit], rng)

            can_receive_cards = cards_received[s_all_r, receivers] < n_max_cards[s_all_r, receivers]

            cards_received[s_all_r[can_receive_cards], receivers[can_receive_cards]] += 1
            h1_h2[s_all_r[can_receive_cards], receivers[can_receive_cards], cards[can_receive_cards]] += 1
            r_shp[s_all_r[can_receive_cards], receivers[can_receive_cards], cards[can_receive_cards] // cards_in_suit] -= shp_reduction_factor
            js[s_all_r[can_receive_cards]] += 1
            loop += 1
        #print("Loop counter", loop)
        #print(f"{Fore.YELLOW} h1_h2 completed - {rng.bit_generator.state['state']['state']}{Fore.RESET}")
        assert np.sum(h1_h2) == n_samples * np.sum(n_cards_to_receive)

        #print("h1_h2", h1_h2[0])
        return h1_h2, use_bidding_info_stats


    # This only focus on the card from the actual suit
    def get_opening_lead_scores(self, auction, vuln, models, handsamples, opening_lead52, partner):
        if self.verbose:
            print(f"get_opening_lead_scores. {models.lead_convention} {opening_lead52} partner {partner}") 
        assert(handsamples.shape[1] == models.n_cards_play)
        opening_lead_scores = np.ones(handsamples.shape[0], dtype=np.float32)
        if models.lead_convention:
            contract = bidding.get_contract(auction)
            strain = bidding.get_strain_i(contract)
            cards_in_suit = models.n_cards_play // 4
            opening_lead = "AKQJT98765432"[ opening_lead52 % 13]
            lead_type = "NT" if strain == 0 else "Suit"
            explanations = set()
            # We should probably ignore the lead if we know how the suit is divided
            for ix, hand in enumerate(handsamples):
                suit = opening_lead52 // 13
                hand_str = deck52.suit32to52str(hand[suit * cards_in_suit: (suit + 1) * cards_in_suit])
                valid, explanation = validate_lead(hand_str, opening_lead, lead_type, self.verbose)
                #print(hand_str, opening_lead, lead_type, valid, explanation)

                if self.verbose and not valid:
                    explanations.update(explanation)
                    
                if not valid:
                    if partner:
                        opening_lead_scores[ix] = 0.1
                    else:
                        opening_lead_scores[ix] = 0.2

            if self.verbose:
                # Print unique elements
                for elem in explanations:
                    print(elem)
                
        return opening_lead_scores  

    def get_opening_lead_scores_nn(self, auction, vuln, models, handsamples, opening_lead_card):
        assert(handsamples.shape[1] == models.n_cards_play)
        # The score depends only on the leader's hand, which comes back at every card of the board
        context = ('lead_scores_nn', models.binfo_model, models.lead_nt_model, models.lead_suit_model, self.encoding_context(models),
                   tuple(auction), tuple(vuln), opening_lead_card)
        return self.cached_rows(context, handsamples,
                                lambda hands: self.compute_opening_lead_scores_nn(auction, vuln, models, hands, opening_lead_card), shared=True)

    def compute_opening_lead_scores_nn(self, auction, vuln, models, handsamples, opening_lead_card):
        cards_in_suit = models.n_cards_play // 4
        #handsamples = handsamples[:1,:]
        contract = bidding.get_contract(auction)

        level = int(contract[0])
        strain = bidding.get_strain_i(contract)
        doubled = int('X' in contract)
        redbld = int('XX' in contract)

        x = np.zeros((handsamples.shape[0], 42), dtype=np.float16)
        x[:, 0] = level
        x[:, 1 + strain] = 1
        x[:, 6] = doubled
        x[:, 7] = redbld

        decl_index = bidding.get_decl_i(contract)
        lead_index = (decl_index + 1) % 4

        vuln_us = vuln[lead_index % 2]
        vuln_them = vuln[decl_index % 2]

        x[:, 8] = vuln_us
        x[:, 9] = vuln_them
        # Model expect a 32 card deck
        x[:, 10:] = handsamples

        b = np.zeros((handsamples.shape[0], 15), dtype=np.float16)

        n_steps = binary.calculate_step_bidding_info(auction)

        binfo_model = models.binfo_model

        handbidding = handsamples

        # convert the deck if different for play and bidding
        if models.n_cards_play != models.n_cards_bidding:
            handbidding = binary.convert_hands(handsamples, models.n_cards_play, models.n_cards_bidding)

        A = binary.get_auction_binary_sampling(n_steps, auction, lead_index, handbidding, vuln, models, models.n_cards_bidding)

        p_hcp, p_shp = binfo_model.pred_fun(A)

        b[:, :3] = p_hcp.reshape((-1, n_steps, 3))[:, -1, :].reshape((-1, 3))
        b[:, 3:] = p_shp.reshape((-1, n_steps, 12))[:, -1, :].reshape((-1, 12))

        if (contract[1] == "N"):
            lead_softmax = models.lead_nt_model.pred_fun(x, b)
        else:
            lead_softmax = models.lead_suit_model.pred_fun(x, b)
        if self.lead_accept_threshold_suit:
            # Sum probabilities per suit using vectorized reshape
            # lead_softmax shape: (n_samples, 4*cards_per_suit) → reshape to (n_samples, 4, cards_per_suit) → sum
            quartile_probabilities = lead_softmax.reshape(lead_softmax.shape[0], 4, -1).sum(axis=2)
            if self.verbose:
                print(quartile_probabilities)
            return quartile_probabilities[:,opening_lead_card // cards_in_suit]
        
        if self.lead_accept_threshold_honors:
            # Reduce each suit: keep first 5 cards, sum remaining into 1 → 6 per suit, 24 total
            # Vectorized: reshape to (n_samples, 4, cards_per_suit), slice and sum
            n_samples = lead_softmax.shape[0]
            cards_per_suit = lead_softmax.shape[1] // 4
            reshaped = lead_softmax.reshape(n_samples, 4, cards_per_suit)
            first5 = reshaped[:, :, :5]                                    # (n_samples, 4, 5)
            sum_rest = reshaped[:, :, 5:].sum(axis=2, keepdims=True)       # (n_samples, 4, 1)
            reduced_data = np.concatenate([first5, sum_rest], axis=2).reshape(n_samples, -1)  # (n_samples, 24)
            new_lead_index = (opening_lead_card // cards_in_suit) * 6 + min(opening_lead_card % cards_in_suit, 5)
            return reduced_data[:, new_lead_index]

        return lead_softmax[:, opening_lead_card]

    def get_bid_scores(self, nesw_i, partner, auction, vuln, sample_hands, models):
        if self.verbose:
            print(f"Get bid scores for samples for {nesw_i}. First hand {hand_to_str(sample_hands[0])}")

        # convert the deck if different for play and bidding
        if models.n_cards_play != models.n_cards_bidding:
            handbidding = binary.convert_hands(sample_hands, models.n_cards_play, models.n_cards_bidding)
        else:
            handbidding = sample_hands

        # The score depends only on the hand (with the pips grouped as the bidder sees them),
        # and the same hands come back at every card of the board
        model = models.bidder_model if partner else models.opponent_model
        context = ('bid_scores', model, self.encoding_context(models), nesw_i, tuple(auction), tuple(vuln))
        return self.cached_rows(context, handbidding,
                                lambda hands: self.compute_bid_scores(nesw_i, partner, auction, vuln, hands, models), shared=True).astype(np.float32, copy=False)

    def compute_bid_scores(self, nesw_i, partner, auction, vuln, handbidding, models):
        n_steps = binary.calculate_step_bidding(auction)
        sample_hands = handbidding

        A = binary.get_auction_binary_sampling(n_steps, auction, nesw_i, handbidding, vuln, models, models.n_cards_bidding)

        X = np.zeros((sample_hands.shape[0], n_steps, A.shape[-1]), dtype=np.float16)
        X[:, :, :] = A

        actual_bids, _ = bidding.get_bid_ids(auction, nesw_i, n_steps)
        if partner:
            sample_bids, _ = models.bidder_model.pred_fun_seq(X)
        else:
            sample_bids, _ = models.opponent_model.pred_fun_seq(X)

        sample_bids = sample_bids.reshape((sample_hands.shape[0], n_steps, -1))
        min_scores = np.ones(sample_hands.shape[0], dtype=np.float32)

        # We check the bid for each bidding round
        for i in range(n_steps):
            if actual_bids[i] not in (bidding.BID2ID['PAD_START'], bidding.BID2ID['PAD_END']):
                # Consider adding more trust in the first bidding rounds by multiplying with bidding round
                min_scores = np.minimum(min_scores, sample_bids[:, i, actual_bids[i]])
        return min_scores
    
    def required_samples(self, X, max_samples, confidence=0.9999):
        """Compute the number of samples needed to see all X combinations with a given confidence."""
        if X <= 0:
            raise ValueError("X must be a positive integer.")
        
        gamma = 0.5772156649  # Euler-Mascheroni constant
        H_X = math.log(X) + gamma  # Approximate harmonic number
        ln_term = math.log(1 / (1 - confidence))  # Log term for probability adjustment

        return min(math.ceil(X * (math.log(X) + H_X + ln_term)), max_samples)


    def init_rollout_states(self, trick_i, player_i, card_players, played_cards, player_cards_played, shown_out_suits, discards, aceking, current_trick, opening_lead52, auction, hand_str, public_hand_str,vuln, models, rng):
        if self.verbose:
            print(f"Called init_rollout_states {self.sample_hands_play} - Contract {bidding.get_contract(auction)} - Player {player_i}")

        role = cardbot_role(models, player_i, trick_i)
        if role is not None:
            # Cardbot samples its own worlds (BeliefNet DP sampler + auction scoring) in CardPlayer.play_card()
            card_players[player_i]._cardbot_ctx = (auction, vuln, rng)
            if role != 'blend':
                # Nothing reads BEN's samples for this card: skip drawing them
                dummy_states = [np.zeros((1, 13, 298), dtype=np.int8) for _ in range(4)]
                ones = np.ones(1, dtype=np.float32)
                return dummy_states, ones, -1, -1, 1.0, ones, ones, ones, ones, ones, []

        # Generate samples
        with ModelTimer.time_call('sampling_play'):
            return self.init_rollout_states_iterative(
                trick_i, player_i, card_players, played_cards, player_cards_played, shown_out_suits, discards, aceking,
                current_trick, opening_lead52, auction, hand_str, public_hand_str, vuln, models, rng
            )
    
    def init_rollout_states_iterative(self, trick_i, player_i, card_players, played_cards, player_cards_played, shown_out_suits, discards, aceking, current_trick, opening_lead52, auction, hand_str, public_hand_str,vuln, models, rng):
        hand_bidding = binary.parse_hand_f(models.n_cards_bidding)(hand_str)
        n_samples = self.sample_hands_play
        contract = bidding.get_contract(auction)
        #if self.verbose:
        #    print(f"Called init_rollout_states_iterative {n_samples} - Contract {contract} - Player {player_i}")

        leader_i = (player_i - len(current_trick)) % 4
        # Dummy is always 1
        hidden_1_i, hidden_2_i = [(3, 2), (0, 2), (0, 3), (2, 0)][player_i]

        # If no n_samples we are using cheat mode, where all cards are known
        exhaustive = False
        if n_samples > 0:
            # sample the unknown cards
            public_hand_i = 3 if player_i == 1 else 1
            public_hand = card_players[public_hand_i].x_play[0, trick_i, :32]
            vis_cur_trick_nonpub = [c for i, c in enumerate(current_trick) if (leader_i + i) % 4 != public_hand_i]
            
            visible_cards = np.concatenate(
                [binary.get_cards_from_binary_hand(card_players[player_i].x_play[0, trick_i, :32]), binary.get_cards_from_binary_hand(public_hand)] +
                [np.array(vis_cur_trick_nonpub)] +
                [np.array(x, dtype=np.int32) for x in player_cards_played]
            )
            hidden_cards32 = get_all_hidden_cards32(visible_cards)
            hidden_cards_no = len(hidden_cards32)
            assert hidden_cards_no <= 26, f"Number of missing cards {hidden_cards_no} is higher than 26"

            known_nesw = player_to_nesw_i(player_i, contract)
            h_1_nesw = player_to_nesw_i(hidden_1_i, contract)
            h_2_nesw = player_to_nesw_i(hidden_2_i, contract)
            # With 7 cards left we can generate all possible combinations
            worlds =  []
            exhaustive = hidden_cards_no <= self.max_unknown_cards_for_sampling
            if exhaustive:
                if models.alphamju_declaring and (player_i == 1 or player_i == 3) and trick_i > models.alphamju_trick:
                    # Generate all worlds for alphamju
                    # Played cards
                    hidden_cards52 = get_all_hidden_cards(played_cards)
                    # remove the cards we can see in dummy
                    hidden_cards52 = [num for num in hidden_cards52 if card_players[player_i].public52[num] == 0]
                    # remove the cards in our hand
                    hidden_cards52 = [num for num in hidden_cards52 if card_players[player_i].hand52[num] == 0]
                    worlds = []
                    h1_h2, use_bidding_info_stats = self.shuffle_cards(
                        hidden_cards52,
                        [shown_out_suits[hidden_1_i], shown_out_suits[hidden_2_i]],
                        52,
                        rng,
                        models
                    )
                    for i in range(h1_h2.shape[0]):
                        # In these worlds declarer is south, and if playing for dummy it is south
                        sample = ('%s %s %s %s' % (
                            hand_to_str(h1_h2[i,1,:52].astype(int),52),
                            deck52.deal_to_str(card_players[player_i].public52),
                            hand_to_str(h1_h2[i,0,:52].astype(int),52),
                            deck52.deal_to_str(card_players[player_i].hand52)
                        ))
                        worlds.append(sample)

                h1_h2, use_bidding_info_stats = self.shuffle_cards(
                    hidden_cards32,
                    [shown_out_suits[hidden_1_i], shown_out_suits[hidden_2_i]],
                    models.n_cards_play,
                    rng,
                    models
                )
            else:
                sample_boards_for_play = self.sample_boards_for_play
                # The more cards we know the less samples are needed to 
                # This should probably be iterative, so we don't have to create 5.000 samples for 7 cards
                # sample_boards_for_play = self.required_samples(hidden_cards_no, sample_boards_for_play)
                h1_h2, use_bidding_info_stats = self.shuffle_cards_bidding_info(
                    sample_boards_for_play,
                    auction,
                    hand_str,
                    public_hand_str,
                    vuln,
                    known_nesw,
                    h_1_nesw,
                    h_2_nesw,
                    current_trick,
                    hidden_cards32,
                    [player_cards_played[hidden_1_i], player_cards_played[hidden_2_i]],
                    [shown_out_suits[hidden_1_i], shown_out_suits[hidden_2_i]],
                    rng,
                    models
                )

            hidden_hand1, hidden_hand2 = h1_h2[:, 0], h1_h2[:, 1]
            #print("hidden_hand1, hidden_hand2", hidden_hand1, hidden_hand2)

            # add the current trick cards to the hidden hands
            if len(current_trick) > 0:
                for i, card in enumerate(current_trick):
                    if (leader_i + i) % 4 == hidden_1_i:
                        hidden_hand1[:, card] += 1
                    if (leader_i + i) % 4 == hidden_2_i:
                        hidden_hand2[:, card] += 1

            def build_states(rows, n_tricks=13):
                # The play states of the samples in rows. The samples only differ in the
                # hidden hands, so the filters below work on the first trick's hands
                # (n_tricks=1) and the full states are built for the samples that are kept.
                h1 = hidden_hand1[rows]
                h2 = hidden_hand2[rows]
                tricks = range(min(trick_i + 1, n_tricks))
                states = [np.zeros((h1.shape[0], n_tricks, 298),dtype=np.int8) for _ in range(4)]
                # we can reuse the x_play array from card_players except the player's hand
                for k in range(4):
                    for i in tricks:
                        states[k][:, i, 32:] = card_players[k].x_play[0, i, 32:]

                # for player_i we can use the hand from card_players x_play (because the cards are known)
                for i in tricks:
                    states[player_i][:, i, :32] = card_players[player_i].x_play[0, i, :32]

                # all players know dummy's cards
                if player_i in (0, 2, 3):
                    for i in tricks:
                        states[player_i][:, i, 32:64] = card_players[1].x_play[0, i, :32]
                        states[1][:, i, :32] = card_players[1].x_play[0, i, :32]

                # dummy knows declarer's cards
                if player_i == 1:
                    for i in tricks:
                        states[player_i][:, i, 32:64] = card_players[3].x_play[0, i, :32]
                        states[3][:, i, :32] = card_players[3].x_play[0, i, :32]

                for k in tricks:
                    states[hidden_1_i][:, k, :32] = h1
                    states[hidden_2_i][:, k, :32] = h2
                    for card in player_cards_played[hidden_1_i][k:]:
                        states[hidden_1_i][:, k, card] += 1
                    for card in player_cards_played[hidden_2_i][k:]:
                        states[hidden_2_i][:, k, card] += 1
                return states

            states = build_states(slice(None), n_tricks=1)
        else:
            # In cheat mode all cards are known
            known_nesw = player_to_nesw_i(player_i, contract)
            full_states = [np.zeros((1, 13, 298),dtype=np.int8) for _ in range(4)]
            for k in range(4):
                for i in range(13):
                    full_states[k][0, i, :32] = card_players[k].x_play[0, i, :32]

            def build_states(rows):
                return [s[rows] for s in full_states]

            states = full_states

        if self.verbose:
            print(f"players_states {states[0].shape[0]} trick {trick_i+1}")

        def get_unique_samples(states):
            counts = defaultdict(int)
            unique_indices = np.ones(states[0].shape[0], dtype=bool)  # Assuming this is a NumPy boolean mask

            for i, sample in enumerate(sample_keys(states)):
                if sample in counts:
                    unique_indices[i] = False
                counts[sample] += 1

            return unique_indices, counts  # Returning counts only if needed

        unique_indices, counts = get_unique_samples(states)

        # Use the unique_indices to filter player_states
        # rows: the samples kept so far, in order; states holds only their first trick
        rows = np.flatnonzero(unique_indices)
        states = [state[unique_indices] for state in states]
        
        if self.verbose:
            print(f"Unique states {states[0].shape[0]}")

        if use_bidding_info_stats:
            accept, c_hcp, c_shp = self.validate_shape_and_hcp_for_sample(auction, known_nesw, hand_bidding, vuln, h_1_nesw, h_2_nesw, hidden_1_i, hidden_2_i, states, models)
            # If to few examples we ignore the above filtering
            if np.sum(accept) < n_samples:
                accept = np.ones_like(accept).astype(bool)

            states = [s[accept] for s in states]
            rows = rows[accept]

        else:
            c_hcp, c_shp = None, None
        
        min_bid_scores = np.ones(states[0].shape[0], dtype=np.float32)
        feature_scores = np.ones(states[0].shape[0], dtype=np.float32)

        # Loop the samples for each of the 2 hidden hands to check features like shown aces
        # We should generally trust our partners bidding most
        
        for h_i in [hidden_1_i, hidden_2_i]:
            feature_scores_h_i =self.validate_features(player_i, aceking, h_i, states[h_i][:, 0, :32], models)
            feature_scores = np.minimum(feature_scores, feature_scores_h_i)

        # Loop the samples for each of the 2 hidden hands to check bidding
        # We should generally trust our partners bidding most
        
        for h_i in [hidden_1_i, hidden_2_i]:
            #if (player_i + 2) % 4 == h_i:
            h_i_nesw = player_to_nesw_i(h_i, contract)
            partner = player_i == (h_i + 2) % 4
            bid_scores_h_i = self.get_bid_scores(h_i_nesw, partner, auction, vuln, states[h_i][:, 0, :32], models)
            min_bid_scores = np.minimum(min_bid_scores, bid_scores_h_i)

        # Perhaps this should be calculated more statistical, as we are just taking the bid with the highest score
        # This need to be updated to euclidian distance or logarithmic
        # Round min_bid_scores to 3 decimals
        min_bid_scores = np.round(min_bid_scores, 5)

        # Get the indices that would sort the rounded scores in descending order
        sorted_indices = np.argsort(min_bid_scores)[::-1]

        sorted_min_bid_scores = min_bid_scores[sorted_indices]
        # Sort second dimension within each array in states based on min_bid_scores
        rows = rows[sorted_indices]

        #print(bidding_states[0].shape[0])
        valid_bidding_samples_good = np.sum(sorted_min_bid_scores > self.bidding_threshold_sampling)
        #valid_bidding_samples = np.sum(sorted_min_bid_scores > self.bid_extend_play_threshold)
        #print(valid_bidding_samples_good, valid_bidding_samples, sample_boards_for_play)
        if rows.shape[0] > 2 * self.sample_hands_play and valid_bidding_samples_good > 10:
            # We drop the samples we are not going to use
            mask = sorted_min_bid_scores > self.bid_extend_play_threshold/2
            rows = rows[mask]
            sorted_min_bid_scores = sorted_min_bid_scores[mask]
        bidding_states = build_states(rows)
        assert bidding_states[0].shape[0] > 0, "No samples after checking bidding"

        if self.verbose:
            print(f"Samples {bidding_states[0].shape[0]} before checking opening lead (after shape and hcp and bidding)")

        # reject samples inconsistent with the opening lead
        # We will only check opening lead if we have a lot of samples, as we can't trust other will follow the same lead rules
        if self.lead_accept_threshold > 0:
            bidding_states_ol, sorted_min_bid_scores_ol, lead_scores_ol, lead_scores = self.validate_opening_lead_for_sample(trick_i, hidden_1_i, hidden_2_i, opening_lead52, models, auction, vuln, bidding_states, sorted_min_bid_scores)
            # Count how many samples we found matching the bidding
            valid_bidding_samples = np.sum(sorted_min_bid_scores_ol > self.bid_extend_play_threshold)
            if self.verbose:
                print(f"Samples {bidding_states_ol[0].shape[0]} after checking lead. {valid_bidding_samples} possible samples. After validation: {bidding_states_ol[0].shape[0]}")
            # We trust bidding more than opening lead
            #if valid_bidding_samples > self.sample_hands_play / 5:
            bidding_states, sorted_min_bid_scores, lead_scores = bidding_states_ol, sorted_min_bid_scores_ol, lead_scores_ol
        else:  
            lead_scores = -np.ones(bidding_states[0].shape[0], dtype=np.float32)

        assert bidding_states[0].shape[0] > 0, "No samples after opening lead"

        # The play checks below run the same card play model on the same samples, so the
        # predictions are shared between them for this decision
        play_cache = {}

        # no play validation for the last tricks (Right or wrong?)
        if trick_i + 1 <= 11:
            bidding_states_play, sorted_min_bid_scores_play, lead_scores_play, play_scores_play, play_scores = self.validate_play_until_now(player_i, trick_i, current_trick, leader_i, player_cards_played, hidden_1_i, hidden_2_i, bidding_states, sorted_min_bid_scores, models, contract, lead_scores, play_cache)
            # Count how many samples we found matching the bidding
            valid_bidding_samples = np.sum(sorted_min_bid_scores_play > self.bid_extend_play_threshold)
            if self.verbose:
                print(f"Samples {bidding_states_play[0].shape[0]} after checking play. {valid_bidding_samples} possible samples")
            # We trust bidding more than play
            if valid_bidding_samples > self.min_sample_hands_play:
                bidding_states, sorted_min_bid_scores, lead_scores, play_scores = bidding_states_play, sorted_min_bid_scores_play, lead_scores_play, play_scores_play
            #else:
            #    play_scores = -np.ones(bidding_states[0].shape[0], dtype=np.float32)
        else:
            play_scores = -np.ones(bidding_states[0].shape[0], dtype=np.float32)
        if self.verbose:
            print(f"Samples {bidding_states[0].shape[0]} after checking the play. Trick {trick_i + 1}")

        assert bidding_states[0].shape[0] > 0, "No samples after checking play"

        # Count how many samples we found matching the bidding
        valid_bidding_samples = np.sum(sorted_min_bid_scores > self.bidding_threshold_sampling)
        if self.verbose:
            print("Bidding samples accepted: ",valid_bidding_samples)

        if trick_i >= self.check_remaining_cards:
            # For the samples we have we will check if any of the remaining cards was the natural play at the previous trick
            logical_play_scores = self.validate_logical_play(player_i, trick_i, current_trick, leader_i, player_cards_played, hidden_1_i, hidden_2_i, bidding_states, models, contract, play_cache)
            #print("logical_play_scores",logical_play_scores)
        else:
            logical_play_scores = np.ones(bidding_states[0].shape[0], dtype=np.float32)

        if self.check_discard:
            # For the samples we have we will check if any of the discards was unnatural with the actual sample
            discard_scores = self.check_discards(player_i, trick_i, current_trick, leader_i, player_cards_played, discards, hidden_1_i, hidden_2_i, bidding_states, models, contract, play_cache)
            #print("discard_scores",discard_scores)
        else:
            discard_scores = np.ones(bidding_states[0].shape[0], dtype=np.float32)

        # When every possible layout was generated (exhaustive, and always from trick 11) the
        # real deal is among them, so if any layout fits the bidding the others are impossible
        # and are dropped. Without this they were all kept: the fallbacks below pad with
        # layouts that contradict the bidding, and the bidding score is not used for weighting
        # when the average score (quality) is below 0.5, so they all counted equally.
        # Board 6 (3NT, East opened 1H): 1 of 70 layouts at trick 10 and 1 of 20 at trick 11
        # fit, and BEN cashed hearts instead of driving out East's club ace.
        # (Up to trick 10 only when the fallbacks below would pad: with enough fitting layouts
        # they already keep just those, drawn at random weighted by the scores.)
        valid_mask = sorted_min_bid_scores > self.bidding_threshold_sampling
        n_fit = valid_mask.sum()
        if 0 < n_fit < bidding_states[0].shape[0] and (trick_i + 1 > 10 or (exhaustive and n_fit < self.sample_hands_play)):
            if self.verbose:
                print(f"All layouts generated: keeping {valid_mask.sum()} of {bidding_states[0].shape[0]} that fit the bidding")
            bidding_states = [state[valid_mask] for state in bidding_states]
            lead_scores = lead_scores[valid_mask]
            play_scores = play_scores[valid_mask]
            logical_play_scores = logical_play_scores[valid_mask]
            discard_scores = discard_scores[valid_mask]
            sorted_min_bid_scores = sorted_min_bid_scores[valid_mask]
        elif trick_i + 1 <= 10:
            # trusting the bidding after sampling cards
            # This could probably be set based on number of deals matching or sorted
            if valid_bidding_samples >= self.sample_hands_play: 
                #if self.verbose:
                valid_mask = sorted_min_bid_scores > self.bidding_threshold_sampling    
                bidding_states = [s[valid_mask] for s in bidding_states]

                lead_scores = lead_scores[valid_mask]
                play_scores = play_scores[valid_mask]
                logical_play_scores = logical_play_scores[valid_mask]
                discard_scores = discard_scores[valid_mask]
                sorted_min_bid_scores = sorted_min_bid_scores[valid_mask]
                # Randomize the samples, as we have to many
                # As we have removed redundant samples we should probably multiply the score with the count of each sample
                # Calculate a combined score for each entry
                min_bid_probabilities = sorted_min_bid_scores / np.sum(sorted_min_bid_scores) if np.sum(sorted_min_bid_scores) > 0 else np.zeros_like(sorted_min_bid_scores)
                lead_probabilities = np.maximum(lead_scores, 0) / np.sum(np.maximum(lead_scores, 0)) if np.sum(np.maximum(lead_scores, 0)) > 0 else np.zeros_like(lead_scores)
                play_probabilities = np.maximum(play_scores, 0) / np.sum(np.maximum(play_scores, 0)) if np.sum(np.maximum(play_scores, 0)) > 0 else np.zeros_like(play_scores)

                # Combine probabilities by adding
                combined_probabilities = min_bid_probabilities + lead_probabilities + play_probabilities

                # Normalize the combined scores to sum to 1
                combined_probabilities /= np.sum(combined_probabilities) if np.sum(combined_probabilities) > 0 else 1
                # Perform weighted random permutation
                random_indices = rng.choice(
                    np.arange(bidding_states[0].shape[0]),  # Indices to choose from
                    size=bidding_states[0].shape[0],        # Number of samples
                    replace=False,                          # No replacement (a permutation)
                    p=combined_probabilities                # Probabilities for weighted randomness
                )
                bidding_states = [s[random_indices] for s in bidding_states]
                sorted_min_bid_scores = sorted_min_bid_scores[random_indices]
                lead_scores = lead_scores[random_indices]
                play_scores = play_scores[random_indices]
                logical_play_scores = logical_play_scores[random_indices]
                discard_scores = discard_scores[random_indices]
            else:            
                # Count how many samples we found matching the bidding
                valid_bidding_samples = np.sum(sorted_min_bid_scores > self.bid_accept_play_threshold)
                if valid_bidding_samples < self.min_sample_hands_play: 
                    if np.sum(sorted_min_bid_scores > self.bid_extend_play_threshold) < self.min_sample_hands_play_bad:
                        if self.verbose:
                            sys.stderr.write(" We did not find enough good samples\n")
                        # We just take top three as we really have no idea about what the bidding means
                        bidding_states = [state[:self.min_sample_hands_play_bad] for state in bidding_states]

                        sorted_min_bid_scores = sorted_min_bid_scores[:self.min_sample_hands_play_bad]
                        lead_scores = lead_scores[:self.min_sample_hands_play_bad]
                        play_scores = play_scores[:self.min_sample_hands_play_bad]
                    else:
                        if self.verbose:
                            sys.stderr.write(" Extending with samples below threshold\n")

                        valid_mask = sorted_min_bid_scores > self.bid_extend_play_threshold    
                        # Count how many `True` values we have
                        num_valid = valid_mask.sum()

                        # If there are more than 200 valid entries, only keep the first 200 `True` values
                        if num_valid > 200:
                            # Find the first 200 `True` values and set all others to `False`
                            valid_mask[valid_mask.cumsum() > 200] = False

                        bidding_states = [s[valid_mask] for s in bidding_states]

                        lead_scores = lead_scores[valid_mask]
                        play_scores = play_scores[valid_mask]
                        logical_play_scores = logical_play_scores[valid_mask]
                        discard_scores = discard_scores[valid_mask]
                        sorted_min_bid_scores = sorted_min_bid_scores[valid_mask]

                        # As we have removed redundant samples we should probably multiply the score with the count of each sample
                        # Randomize the samples even though they are bad 
                        # Normalize individual scores to avoid creating large intermediate arrays
                        min_bid_probabilities = sorted_min_bid_scores / np.sum(sorted_min_bid_scores) if np.sum(sorted_min_bid_scores) > 0 else np.zeros_like(sorted_min_bid_scores)
                        lead_probabilities = np.maximum(lead_scores, 0) / np.sum(np.maximum(lead_scores, 0)) if np.sum(np.maximum(lead_scores, 0)) > 0 else np.zeros_like(lead_scores)
                        play_probabilities = np.maximum(play_scores, 0) / np.sum(np.maximum(play_scores, 0)) if np.sum(np.maximum(play_scores, 0)) > 0 else np.zeros_like(play_scores)

                        # Combine probabilities by adding
                        combined_probabilities = min_bid_probabilities + lead_probabilities + play_probabilities

                        # Normalize the combined scores to sum to 1
                        combined_probabilities /= np.sum(combined_probabilities) if np.sum(combined_probabilities) > 0 else 1
                        
                        # Determine the number of samples needed
                        num_samples = min(self.min_sample_hands_play_bad, bidding_states[0].shape[0])  
                        
                        # Perform the weighted random permutation using argsort to avoid large intermediate arrays
                        random_indices = rng.choice(
                            np.arange(bidding_states[0].shape[0]),
                            size=num_samples,  # Directly select only the required number
                            replace=False,                    # No replacement (a permutation)
                            p=combined_probabilities         # Probabilities for weighted randomness
                        )

                        # Apply random selection and truncation in one step
                        bidding_states = [np.take(state, random_indices, axis=0) for state in bidding_states]
                        sorted_min_bid_scores = np.take(sorted_min_bid_scores, random_indices, axis=0)
                        lead_scores = np.take(lead_scores, random_indices, axis=0)
                        play_scores = np.take(play_scores, random_indices, axis=0)
                        logical_play_scores = np.take(logical_play_scores, random_indices, axis=0)
                        discard_scores = np.take(discard_scores, random_indices, axis=0)
                else:
                    if self.verbose:
                        print("Enough samples above threshold: ",self.bid_accept_play_threshold)

                    valid_mask = sorted_min_bid_scores > self.bid_accept_play_threshold
                    bidding_states = [state[valid_mask] for state in bidding_states]
                    lead_scores = lead_scores[valid_mask]
                    play_scores = play_scores[valid_mask]
                    logical_play_scores = logical_play_scores[valid_mask]
                    discard_scores = discard_scores[valid_mask]
                    sorted_min_bid_scores = sorted_min_bid_scores[valid_mask]
        
        bidding_states = [state[:min(bidding_states[0].shape[0],n_samples)] for state in bidding_states]
        sorted_min_bid_scores = sorted_min_bid_scores[:bidding_states[0].shape[0]]
        lead_scores = lead_scores[:bidding_states[0].shape[0]]
        play_scores = play_scores[:bidding_states[0].shape[0]]
        logical_play_scores = logical_play_scores[:bidding_states[0].shape[0]]
        discard_scores = discard_scores[:bidding_states[0].shape[0]]
        quality = round(np.mean(sorted_min_bid_scores),5)

        if self.verbose:
            print(f"Returning {min(bidding_states[0].shape[0],n_samples)} {quality:.5f}")
        assert bidding_states[0].shape[0] > 0, "No samples generated for play"

        probability_of_occurence = convert_to_probability_with_weight(sorted_min_bid_scores, bidding_states, counts, logical_play_scores, discard_scores, quality)

        return bidding_states, sorted_min_bid_scores, c_hcp, c_shp, quality, probability_of_occurence, lead_scores, play_scores, logical_play_scores, discard_scores, worlds

    def validate_features(self, player_i, aceking, h_i, sample_hands, models):
        scores = np.ones(sample_hands.shape[0], dtype=np.float32)
        if len(aceking) == 0:
            return scores
        if player_i == 0 and h_i == 2:
            feature = aceking["Partner"]
        if player_i == 0 and h_i == 3:
            feature = aceking["RHO"]
        if player_i == 1 and h_i == 2:
            feature = aceking["LHO"]
        if player_i == 1 and h_i == 0:
            feature = aceking["RHO"]
        if player_i == 2 and h_i == 0:
            feature = aceking["Partner"]
        if player_i == 2 and h_i == 3:
            feature = aceking["LHO"]
        if player_i == 3 and h_i == 0:
            feature = aceking["LHO"]
        if player_i == 3 and h_i == 2:
            feature = aceking["RHO"]
        #print(h_i, feature)
        return scores
    
    def validate_shape_and_hcp_for_sample(self, auction, known_nesw, hand, vuln, h_1_nesw, h_2_nesw, hidden_1_i, hidden_2_i, states, models):
        n_steps = binary.calculate_step_bidding_info(auction)
        cards_in_suit = models.n_cards_play // 4

        A = binary.get_auction_binary_sampling(n_steps, auction, known_nesw, hand, vuln, models, models.n_cards_bidding)

        p_hcp, p_shp = self.predict_bidding_info(A, models)

        # Only take the result from the latest bidding round
        p_hcp = p_hcp.reshape((-1, n_steps, 3))[:, -1, :]
        p_shp = p_shp.reshape((-1, n_steps, 12))[:, -1, :]

        def f_trans_hcp(x): return 4 * x + 10
        def f_trans_shp(x): return 1.75 * x + 3.25

        p_hcp = f_trans_hcp(p_hcp[0, [(h_1_nesw - known_nesw) % 4 - 1, (h_2_nesw - known_nesw) % 4 - 1]])
        p_shp = f_trans_shp(p_shp[0].reshape((3, 4))[[(h_1_nesw - known_nesw) % 4 - 1, (h_2_nesw - known_nesw) % 4 - 1], :])

        c_hcp = p_hcp.copy()
        c_shp = p_shp.copy()

        if self.verbose:
            print(f"c_hcp:{c_hcp[0]:0.2f}")
            print(f"c_shp:{c_shp[0]}")

        accept_hcp = np.ones(states[0].shape[0]).astype(bool)

        for i in range(2):
            if np.round(c_hcp[i]) >= 11:
                accept_hcp &= binary.get_hcp(states[[hidden_1_i, hidden_2_i][i]][:, 0, :32]) >= np.round(c_hcp[i]) - 5

        accept_shp = np.ones(states[0].shape[0]).astype(bool)

        for i in range(2):
            for j in range(4):
                if np.round(c_shp[i, j] < 1.5):
                    accept_shp &= np.sum(states[[hidden_1_i, hidden_2_i][i]][:, 0, (j*cards_in_suit):((j+1)*cards_in_suit)], axis=1) <= np.round(c_shp[i, j]) + 2
                if np.round(c_shp[i, j] >= 5):
                    accept_shp &= np.sum(states[[hidden_1_i, hidden_2_i][i]][:, 0, (j*cards_in_suit):((j+1)*cards_in_suit)], axis=1) >= np.round(c_shp[i, j]) - 1
                if np.round(c_shp[i, j] >= 6):
                    accept_shp &= np.sum(states[[hidden_1_i, hidden_2_i][i]][:, 0, (j*cards_in_suit):((j+1)*cards_in_suit)], axis=1) >= np.round(c_shp[i, j])

        accept = accept_hcp & accept_shp

        return accept, c_hcp, c_shp.flatten()

    def validate_opening_lead_for_sample(self, trick_i, hidden_1_i, hidden_2_i, opening_lead52, models, auction, vuln, states, bid_scores):
        if self.verbose:
            print("validate_opening_lead_for_sample:", "lead_accept_threshold:", self.lead_accept_threshold, 
                  "lead_accept_threshold_partner_trust:", self.lead_accept_threshold_partner_trust,
                  "min_sample_hands_play:", self.min_sample_hands_play, "lead_accept_threshold_suit:", self.lead_accept_threshold_suit, 
                  "lead_accept_threshold_honors:", self.lead_accept_threshold_honors)
        # Only make the test if opening leader (0) is hidden
        # The primary idea is to filter away hands, that lead the Q as it denies the K
        lead_scores = -np.ones(states[0].shape[0], dtype=np.float32)
        lead_scores_unfiltered = lead_scores.copy()
        # Opening leader is in first seat (0)
        if (hidden_1_i == 0 or hidden_2_i == 0): 
            # Here we should probably remove leads that should not be possible.
            # But impossible lead should get a very low score from the neural network, so perhaps it is overkill
            if (hidden_2_i == 3):
                # We are RHO and trust partners lead
                lead_accept_threshold = self.lead_accept_threshold + self.lead_accept_threshold_partner_trust
                if self.verbose:
                    print(f"RHO and trust partners lead: {lead_accept_threshold:0.3f}")
            else: 
                # How much trust that opponents would have lead the actual card from the hand sampled
                lead_accept_threshold = self.lead_accept_threshold

            lead_scores_nat = self.get_opening_lead_scores(auction, vuln, models, states[0][:, 0, :models.n_cards_play], opening_lead52, hidden_2_i == 3 )
            
            opening_lead = deck52.card52to32(opening_lead52)
            lead_scores_unfiltered_nn = self.get_opening_lead_scores_nn(auction, vuln, models, states[0][:, 0, :models.n_cards_play], opening_lead)

            lead_scores_unfiltered = lead_scores_nat * lead_scores_unfiltered_nn
            
            if states[0].shape[0] >= self.min_sample_hands_play:
                while np.sum(lead_scores_unfiltered >= lead_accept_threshold) < self.min_sample_hands_play and lead_accept_threshold > 0:
                    # We are RHO and trust partners lead
                    lead_accept_threshold *= 0.5
                    if lead_accept_threshold < 0.001:
                        if self.verbose:
                            print("Skipping validation of opening lead as no samples above threshold")           
                            print(f"lead_scores: {lead_scores}\n") 
                        return states, bid_scores, lead_scores, lead_scores_unfiltered

                # If we did not find 2 samples we ignore the test for opening lead
                if np.sum(lead_scores_unfiltered >= lead_accept_threshold) > 1:
                    mask = lead_scores_unfiltered > lead_accept_threshold
                    states = [s[mask] for s in states]
                    bid_scores = bid_scores[mask]
                    lead_scores = lead_scores_unfiltered[mask]
                else:
                    if self.verbose:
                        print("Skipping filtering of opening as only 1 or less samples")            

            else:
                if self.verbose:
                    print(f"Skipping filtering of opening lead due to to few samples: {states[0].shape[0]} need {self.min_sample_hands_play}")            
        else:
            if self.verbose:
                print("Opening lead not from hidden hand")         
        return states, bid_scores, lead_scores, lead_scores_unfiltered

    def predict_play(self, model, x, play_cache=None):
        # Card play model predictions for the samples x, reusing rows already predicted for
        # this decision. A row's prediction does not depend on the other rows in the batch.
        if play_cache is None:
            return model.pred_fun(x)
        cache = play_cache.setdefault((model.name, x.shape[1]), {})
        flat = np.ascontiguousarray(x).reshape(x.shape[0], -1)
        keys = [row.tobytes() for row in flat]
        missing = [i for i, key in enumerate(keys) if key not in cache]
        if missing:
            # The rows this decision has not predicted yet were often predicted at an earlier
            # card of the board (the same hidden hand, the same play so far); cached_rows
            # keeps them, and predicts the others with the batch-of-one kernel exactly when
            # this decision would have (one missing row).
            predicted = self.cached_rows(('play', model.name, x.shape[1:], x.dtype.str), x[missing], model.pred_fun)
            for i, p in zip(missing, predicted):
                cache[keys[i]] = p
        return np.stack([cache[key] for key in keys])

    # Check that the play until now is expected with the samples
    # In principle we do this to eliminated hands, where the card played is inconsistent with the sample
    # We should probably only validate partner as he follow our rules (what is in the neural net)
    # But it will also help us in eleminating hands, where the play would be illogical
    def validate_play_until_now(self, player_i, trick_i, current_trick, leader_i, player_cards_played, hidden_1_i, hidden_2_i, states, bidding_scores, models, contract, lead_scores, play_cache=None):
        # If they don't cover they dont have that card
        # Should be implemented as a logical rule TODO
        if self.verbose:
            print("Validating play")
            print(trick_i, current_trick, leader_i, player_cards_played, hidden_1_i, hidden_2_i, states[0].shape[0])
        min_play_scores = np.ones(states[0].shape[0], dtype=np.float32)

        strain_i = bidding.get_strain_i(contract)
        # Select playing models based on NT orsuit
        playermodelindex = 0 if strain_i == 0 else 4

        # We should probably look at the positon the card is played in.
        # as it is often more significant which card to follow, than wich card to play
        if player_i == 3:
            play_accept_threshold = self.play_accept_threshold_opponents
        # Implementation need to be changed to have different trust for partner and declarer
        if player_i % 2 == 0:
            play_accept_threshold = self.play_accept_threshold_declarer
        else:
            play_accept_threshold = self.play_accept_threshold_partner

        for p_i in [hidden_1_i, hidden_2_i]:
            # Opening lead is allready checked
            if trick_i == 0 and p_i == 0:
                continue
            # Declarer haven't played any card
            if trick_i == 0 and p_i == 3:
                continue
            if p_i == 3:
                play_accept_threshold = self.play_accept_threshold_declarer
            else:
                # We are defending, so we trust our partner
                play_accept_threshold = self.play_accept_threshold_partner 
            if self.verbose:
                print(f"Validating play for player {player_i} against player {p_i}. Threshold: {play_accept_threshold}" )

            if play_accept_threshold == 0:
                if self.verbose:
                    print("Skipping validation of play as no threshold")
                continue
            card_played_current_trick = []
            for i, card in enumerate(current_trick):
                if (leader_i + i) % 4 == p_i:
                    card_played_current_trick.append(card)

            # If the opening lead isn't included in the neural network for Lefty, then send from trick 2
            if p_i == 0 and not models.opening_lead_included:
                cards_played_prev_tricks = player_cards_played[p_i][1:trick_i]
            else:
                cards_played_prev_tricks = player_cards_played[p_i][:trick_i]

            cards_played = cards_played_prev_tricks + card_played_current_trick

            # No cards played except opening lead, so just return
            if len(cards_played) == 0:
                return states, bidding_scores, lead_scores, min_play_scores, min_play_scores
            
            if self.verbose:
                print(f"cards_played by {p_i} {cards_played}")
            # We have 11 rounds of play in the neural network, but might have only 10 for Lefty
            if p_i == 0 and not models.opening_lead_included:
                n_tricks_pred = trick_i + len(card_played_current_trick) - 1
            else:
                n_tricks_pred = trick_i + len(card_played_current_trick)
                
            # Depending on suit or NT we must select the right model
            # 0-3 is for NT 4-7 is for suit
            # When the player is instantiated the right model is selected, but here we get it from the configuration
            # print("trick_i", trick_i, "len(card_played_current_trick)", len(card_played_current_trick), "n_tricks_pred", n_tricks_pred)
            p_cards = self.predict_play(models.player_models[p_i+playermodelindex], states[p_i][:, :n_tricks_pred, :], play_cache)

            # Convert the response to a 24 card deck
            # Get the shape dynamically
            batch_size, num_groups, num_features = p_cards.shape

            # Reshape to split into 4 blocks of 8 (for all groups)
            p_cards_reshaped = p_cards.reshape(batch_size, num_groups, 4, 8)  # (batch, X, 4, 8)

            # Keep first 5 elements, sum last 3
            p_cards_reduced = np.concatenate([
                p_cards_reshaped[:, :, :, :5],  # First 5 elements remain
                p_cards_reshaped[:, :, :, 5:].sum(axis=3, keepdims=True)  # Sum last 3 elements
            ], axis=3)  # (batch, X, 4, 6)

            # Reshape back to (batch_size, num_groups, 24)
            p_cards_final = p_cards_reduced.reshape(batch_size, num_groups, -1)  # (batch, X, 24)

            cards_played = [deck52.card32to24(c) for c in cards_played]
            card_scores = p_cards_final[:, np.arange(len(cards_played)), cards_played]

            # The opening lead is validated elsewhere, so we just change the score to 1 for all samples
            if p_i == 0 and models.opening_lead_included:
                card_scores[:, 0] = 1
            #print(f"card_scores {card_scores.flatten()}")

            # Compute the average score along axis 1 (across columns)
            avg_scores = np.min(card_scores, axis=1)  

            min_play_scores = np.minimum(min_play_scores, avg_scores)
            
        #print(f"card_scores combined {min_play_scores}")

        if self.verbose:
            print(f"Found deals above play threshold: {np.sum(min_play_scores > play_accept_threshold)} play_accept_threshold={play_accept_threshold}")

        min_play_scores_unfiltered = min_play_scores.copy()

        while np.sum(min_play_scores > play_accept_threshold) < self.min_play_accept_threshold_samples and play_accept_threshold > 0:
            play_accept_threshold -= 0.01
            #print(f"play_accept_threshold {play_accept_threshold:0.3f} reduced")
        
        s_accepted = min_play_scores > play_accept_threshold
        states = [s[s_accepted] for s in states]
        lead_scores = lead_scores[s_accepted]
        bidding_scores = bidding_scores[s_accepted]
        min_play_scores = min_play_scores[s_accepted]
        return states, bidding_scores, lead_scores, min_play_scores, min_play_scores_unfiltered
    
    def validate_logical_play(self, player_i, trick_i, current_trick, leader_i, player_cards_played, hidden_1_i, hidden_2_i, states, models, contract, play_cache=None):
        # If they don't cover they dont have that card
        # Should be implemented as a logical rule TODO
        if self.verbose:
            print("check remaining cards")
            print(trick_i, current_trick, leader_i, player_cards_played, hidden_1_i, hidden_2_i, states[0].shape[0])
        logical_play_scores = np.ones(states[0].shape[0], dtype=np.float32)

        strain_i = bidding.get_strain_i(contract)
        # Select playing models based on NT orsuit
        playermodelindex = 0 if strain_i == 0 else 4

        # We should probably look at the positon the card is played in.
        # as it is often more significant which card to follow, than wich card to play

        for p_i in [hidden_1_i, hidden_2_i]:
            # Opening lead is allready checked
            if trick_i == 0 and p_i == 0:
                continue
            card_played_current_trick = []
            for i, card in enumerate(current_trick):
                if (leader_i + i) % 4 == p_i:
                    card_played_current_trick.append(card)

            # We have 11 rounds of play in the neural network, but might have only 10 for Lefty
            if p_i == 0 and not models.opening_lead_included:
                n_tricks_pred = trick_i + len(card_played_current_trick) - 1
            else:
                n_tricks_pred = trick_i + len(card_played_current_trick)
                
            # Depending on suit or NT we must select the right model
            # 0-3 is for NT 4-7 is for suit
            # When the player is instantiated the right model is selected, but here we get it from the configuration
            # print("trick_i", trick_i, "len(card_played_current_trick)", len(card_played_current_trick), "n_tricks_pred", n_tricks_pred)
            p_cards = self.predict_play(models.player_models[p_i+playermodelindex], states[p_i][:, :n_tricks_pred, :], play_cache)

            remaining_cards = states[p_i][:, trick_i, :32]
            # Convert to plain Python to avoid numpy scalar overhead in nested loops
            n_samples = remaining_cards.shape[0]
            rc_list = remaining_cards.tolist()
            pc_list = p_cards.tolist()
            ls_list = logical_play_scores.tolist()

            for i in range(n_samples):
                # We check only AKQJT
                for j in range(4):
                    for k in range(5):
                        if rc_list[i][j*8+k] == 1:
                            for t in range(trick_i):
                                if pc_list[i][t][j*8+k] > 0.95:
                                    ls_list[i] *= 0.2 if k == 0 else 0.4
                                    continue
                                if pc_list[i][t][j*8+k] > 0.9:
                                    ls_list[i] *= 0.3 if k == 0 else 0.6
                                    continue
                                if pc_list[i][t][j*8+k] > 0.8:
                                    ls_list[i] *= 0.4 if k == 0 else 0.8

            # Write back to numpy array
            logical_play_scores[:] = ls_list

        return logical_play_scores

    def check_discards(self, player_i, trick_i, current_trick, leader_i, player_cards_played, discards, hidden_1_i, hidden_2_i, states, models, contract, play_cache=None):
        # If they don't cover they dont have that card
        # Should be implemented as a logical rule TODO
        if self.verbose:
            print("check discards")
            print("discards", discards)
            print(trick_i, current_trick, leader_i, player_cards_played, hidden_1_i, hidden_2_i, states[0].shape[0])
        discard_scores = np.ones(states[0].shape[0], dtype=np.float32)

        strain_i = bidding.get_strain_i(contract)
        # Select playing models based on NT orsuit
        playermodelindex = 0 if strain_i == 0 else 4

        # We should probably look at the positon the card is played in.
        # as it is often more significant which card to follow, than wich card to play

        for p_i in [hidden_1_i, hidden_2_i]:
            # Opening lead is allready checked
            if trick_i == 0 and p_i == 0:
                continue
            if discards[p_i] == set():
                continue
            card_played_current_trick = []
            for i, card in enumerate(current_trick):
                if (leader_i + i) % 4 == p_i:
                    card_played_current_trick.append(card)

            # We have 11 rounds of play in the neural network, but might have only 10 for Lefty
            if p_i == 0 and not models.opening_lead_included:
                n_tricks_pred = trick_i + len(card_played_current_trick) - 1
            else:
                n_tricks_pred = trick_i + len(card_played_current_trick)
                
            # Depending on suit or NT we must select the right model
            # 0-3 is for NT 4-7 is for suit
            # When the player is instantiated the right model is selected, but here we get it from the configuration
            # print("trick_i", trick_i, "len(card_played_current_trick)", len(card_played_current_trick), "n_tricks_pred", n_tricks_pred)
            p_cards = self.predict_play(models.player_models[p_i+playermodelindex], states[p_i][:, :n_tricks_pred, :], play_cache)

            # Check if opponent would have ruffed
            if strain_i != 0:
                remaining_cards = states[p_i][:, trick_i, :32]
                n_samples = remaining_cards.shape[0]
                # Convert to plain Python to avoid numpy scalar overhead in loops
                pc_list = p_cards.tolist()
                ds_list = discard_scores.tolist()
                for trick, card in discards[p_i]:
                    suit = card // 8 + 1
                    if suit == strain_i:
                        # If ruffed we do not see it as a discard
                        # We could check if the hand contains lower trump if ruffed with a honor
                        continue
                    for i in range(n_samples):
                        pc_trick = pc_list[i][trick]
                        nn_card = max(range(len(pc_trick)), key=lambda x: pc_trick[x])
                        if nn_card == card:
                            continue
                        if (nn_card // 8) + 1 == strain_i:
                            # nn would have trumped it
                            ds_list[i] = 1 - pc_trick[nn_card]
                # Write back to numpy array
                discard_scores[:] = ds_list

            # If discarding AKQ or J the hand would normally have the card below
            # If discard the hand would not give up a stopper. Like dropping a small from Kx, Qxx etc.

        return discard_scores
