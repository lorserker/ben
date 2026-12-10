import time
import json
import os
import sys
import numpy as np
import tensorflow as tf

import binary
import deck52
import calculate
import scoring

from claim import Claimer
from objects import Card, CardResp, CandidateCard
from bidding import bidding

import carding
from alphamju.alphamju import alphamju
from util import hand_to_str, follow_suit, calculate_seed, symbols
from colorama import Fore, init
from nn.timing import ModelTimer
from cardbot.role import cardbot_role
init()
class CardPlayer:

    def __init__(self, models, player_i, hand_str, public_hand_str, contract, is_decl_vuln, sampler, pimc = None, ddsolver = None, verbose = False):
        self.models = models
        self.player_models = models.player_models
        self.strain_i = bidding.get_strain_i(contract)
        # Select playing models based on suit or NT
        if self.strain_i == 0:
            self.playermodel = models.player_models[player_i]
        else:
            self.playermodel = models.player_models[player_i + 4]
        self.player_i = player_i
        self.hand_str = hand_str
        self.public_hand_str = public_hand_str
        self.hand32 = binary.parse_hand_f(32)(hand_str).reshape(32)
        self.hand52 = binary.parse_hand_f(52)(hand_str).reshape(52)
        self.public52 = binary.parse_hand_f(52)(public_hand_str).reshape(52)
        self.dummy = self.public52.copy()
        self.contract = contract
        self.is_decl_vuln = is_decl_vuln
        self.n_tricks_taken = 0
        self.missing_cards = (13 -  np.array(binary.get_shape_array(self.hand52)) -  np.array(binary.get_shape_array(self.public52))).astype(int)
        self.missing_cards_initial = self.missing_cards.copy()
        # Card-play output can be silenced independently of bidding via [cardplay] verbose
        self.verbose = verbose and getattr(models, "play_verbose", True)
        self.level = int(contract[0])
        self.init_x_play(binary.parse_hand_f(32)(public_hand_str), self.level, self.strain_i)
        self.dds = ddsolver
        self.sampler = sampler
        self.claimer = Claimer(self.verbose, self.dds)
        if self.models.use_suitc:
            from suitc.SuitC import SuitCLib
            self.suitc = SuitCLib(self.verbose)
        # If we don't get a hand, the class is just used for recording
        if hand_str != "...":
            self.sample_hands_for_review = models.sample_hands_for_review
            self.bid_accept_play_threshold = sampler.bid_accept_play_threshold
            self.score_by_tricks_taken = [scoring.score(self.contract, self.is_decl_vuln, n_tricks) for n_tricks in range(14)]
            if (player_i == 1):
                self.hash_integer  = calculate_seed(public_hand_str)         
                if self.verbose:
                    print(f"Setting seed {player_i} (Sampling bidding info) from {public_hand_str}: {self.hash_integer}")
            else:
                self.hash_integer  = calculate_seed(hand_str)         
                if self.verbose:
                    print(f"Setting seed {player_i} (Sampling bidding info) from {hand_str}: {self.hash_integer}")
            self.pimc = pimc
            # False until it kicks in
            self.pimc_declaring = False
            self.pimc_defending = False
        else: 
            self.pimc = None
    
    def get_random_generator(self):
        #print(f"{Fore.BLUE}Fetching random generator for player {self.hash_integer}{Style.RESET_ALL}")
        return np.random.default_rng(self.hash_integer)
    
    def init_x_play(self, public_hand, level, strain_i):
        self.x_play = np.zeros((1, 13, 298), dtype=np.int8)
        binary.BinaryInput(self.x_play[:,0,:]).set_player_hand(self.hand32)
        binary.BinaryInput(self.x_play[:,0,:]).set_public_hand(public_hand)
        self.x_play[:,0,292] = level
        self.x_play[:,0,293+strain_i] = 1

    def set_real_card_played(self, card52, played_by, openinglead=False):
        # Dummy has no PIMC
        if self.pimc and self.player_i != 1:
            self.pimc.set_card_played(card52, played_by, openinglead)
        # We do not count our own cards and not dummys cards
        if played_by == 1:
            return
        if self.player_i == played_by:
            return
        # Dummys is not counting declares cards
        if self.player_i == 1 and played_by == 3:
            return
        self.missing_cards[(card52 // 13)] -= 1

    def set_card_played(self, trick_i, leader_i, i, card):
        played_to_the_trick_already = (i - leader_i) % 4 > (self.player_i - leader_i) % 4

        if played_to_the_trick_already:
            return

        if self.player_i == i:
            return

        # update the public hand when the public hand played
        if self.player_i in (0, 2, 3) and i == 1 or self.player_i == 1 and i == 3:
            self.x_play[:, trick_i, 32 + card] -= 1

        # update the current trick
        offset = (self.player_i - i) % 4   # 1 = rho, 2 = partner, 3 = lho
        self.x_play[:, trick_i, 192 + (3 - offset) * 32 + card] = 1

    def set_own_card_played52(self, card52):
        self.hand52[card52] -= 1

    def set_public_card_played52(self, card52):
        self.public52[card52] -= 1

    def find_and_update_constraints(self, players_states, quality, player_i):
        # Based on player states we should be able to find min max for suits and hcps, and add that before calling PIMC
        #print("Updating constraints", player_i)
        idx1 = 2 if player_i == 0 else 0
        idx2 = 3 if player_i % 2 == 0 else 2
        # Vectorized: batch all samples at once instead of per-sample np.array/astype/reshape
        hands1 = players_states[idx1][:, 0, :32].astype(int)
        hands3 = players_states[idx2][:, 0, :32].astype(int)
        h1 = binary.get_hcp(hand=hands1)
        s1 = binary.get_shape(hand=hands1)
        h3 = binary.get_hcp(hand=hands3)
        s3 = binary.get_shape(hand=hands3)
        min_h1 = int(np.min(h1))
        max_h1 = int(np.max(h1))
        min_h3 = int(np.min(h3))
        max_h3 = int(np.max(h3))
        if self.verbose:
            print("HCP constraints:",min_h1, max_h1, min_h3, max_h3, quality)
        self.pimc.set_hcp_constraints(min_h1, max_h1, min_h3, max_h3, quality)
        min_values1 = np.min(s1, axis=0).tolist()
        max_values1 = np.max(s1, axis=0).tolist()
        min_values3 = np.min(s3, axis=0).tolist()
        max_values3 = np.max(s3, axis=0).tolist()
        if self.verbose:
            print("Shape constraints:",min_values1, max_values1, min_values3, max_values3)

        self.pimc.set_shape_constraints(min_values1, max_values1, min_values3, max_values3, quality)

    def check_pimc_constraints(self, trick_i, players_states, quality):
        if cardbot_role(self.models, self.player_i, trick_i) is not None:
            # Cardbot plays this card; PIMC/ACE are not used for this side (models_tf2 refuses both)
            self.pimc_declaring = False
            self.pimc_defending = False
            return
        # If we are declarer and PIMC/ACE enabled - use PIMC/ACE
        # ACE settings take priority if enabled
        ace_declaring = getattr(self.models, 'ace_use_declaring', False)
        ace_defending = getattr(self.models, 'ace_use_defending', False)

        if ace_declaring:
            self.pimc_declaring = trick_i >= (getattr(self.models, 'ace_start_trick_declarer', 1) - 1) and trick_i < getattr(self.models, 'ace_stop_trick_declarer', 13)
        else:
            self.pimc_declaring = self.models.pimc_use_declaring and trick_i >= (self.models.pimc_start_trick_declarer - 1) and trick_i < (self.models.pimc_stop_trick_declarer)

        if ace_defending:
            self.pimc_defending = trick_i >= (getattr(self.models, 'ace_start_trick_defender', 1) - 1) and trick_i < getattr(self.models, 'ace_stop_trick_defender', 13)
        else:
            self.pimc_defending = self.models.pimc_use_defending and trick_i >= (self.models.pimc_start_trick_defender - 1) and trick_i < (self.models.pimc_stop_trick_defender)
        # Only the side that actually uses the engine has one: with PIMC enabled for
        # defence but not declaring, the declarer's self.pimc is None
        engine_in_use = (self.pimc_declaring and self.player_i in (1, 3)) or (self.pimc_defending and self.player_i in (0, 2))
        if not engine_in_use or self.pimc is None:
            return
        if self.models.pimc_constraints:
            if not self.models.pimc_constraints_each_trick and self.pimc.constraints_updated:
                return
            if self.verbose:
                print("Declaring" if self.player_i in (1, 3) else "Defending", self.player_i, trick_i)
            self.find_and_update_constraints(players_states, quality, self.player_i)

    def merge_candidate_cards(self, pimc_resp, dd_resp, engine, weight, quality):
        merged_cards = {}

        if quality < self.models.pimc_bidding_quality:
            weight = 0.5

        for card52, (e_tricks, e_score, e_make, msg) in dd_resp.items():
            if card52 in pimc_resp:
                pimc_e_tricks, pimc_e_score, pimc_e_make, pimc_msg = pimc_resp[card52]
                new_e_tricks = round((pimc_e_tricks * weight + e_tricks * (1-weight)),2) if pimc_e_tricks is not None and e_tricks is not None else None
                new_e_score = round((pimc_e_score * weight + e_score * (1-weight)),2) if pimc_e_score is not None and e_score is not None else None
                new_e_make = round((pimc_e_make * weight + e_make * (1-weight)),2) if pimc_e_make is not None and e_make is not None else None
                new_msg = (msg + "|" if msg else "") + engine + f" {weight*100:.0f}%|" + (pimc_msg or '')
                new_msg += f"|{pimc_e_tricks:.2f} {pimc_e_score:.2f} {pimc_e_make:.2f}"
                new_msg += f"|BEN DD {(1-weight)*100:.0f}%|"
                new_msg += f"{e_tricks:.2f} {e_score:.2f} {e_make:.2f}"
            else:
                # Card not in PIMC response, use DD values only
                new_e_tricks = e_tricks
                new_e_score = e_score
                new_e_make = e_make
                new_msg = msg + f"|{engine} N/A|BEN DD 100%|{e_tricks:.2f} {e_score:.2f} {e_make:.2f}"
            merged_cards[card52] = (new_e_tricks, new_e_score, new_e_make, new_msg)

        return merged_cards
    
    def alphamju_evaluation(self, trick_i, play_status, leader_i, current_trick52, quality, worlds, samples, card_scores_nn):
                # Create a lookup dictionary to find the scores
        card_nn = {c: round(s, 3) for c, s in zip(np.arange(self.models.n_cards_play), card_scores_nn)}

        card_resp_alphamju = []

        suit = "NSHDC"[self.strain_i]
        # if defending the target is another
        level = int(self.contract[0])
        if self.player_i % 2 == 1:
            tricks_needed = level + 6 - self.n_tricks_taken
        else:
            tricks_needed = 13 - (level + 6) - self.n_tricks_taken + 1

        tricks_left = 13 - trick_i

        print(f"Tricks needed: {tricks_needed}, Tricks left: {tricks_left}, trick_i: {trick_i}, play_status: {play_status}, leader_i: {leader_i}, current_trick52: {current_trick52}")

        # Initialize a flag to track if we adjusted tricks_needed up or down
        adjusted_up = False
        adjusted_down = False
        previous_card_resp_alphamju = None  # Store previous result of alphamju when all_100 was True

        # Start by calling alphamju inside the loop to execute at least once
        while True:
            # Call alphamju with the current value of tricks_needed
            card_resp_alphamju = alphamju(tricks_left-2, min(tricks_needed, tricks_left), suit, current_trick52, worlds, self.get_random_generator(), self.verbose)

            if card_resp_alphamju != []:
                candidate_cards = []

            # Check if all candidates have percent 100
                all_100 = all(percent == 100 for card, percent in card_resp_alphamju)
                # Check if all candidates have percent 0
                all_0 = all(percent == 0 for card, percent in card_resp_alphamju)

                # If all percent values are 100 and tricks_needed < tricks_left, increment tricks_needed
                if all_100 and tricks_needed < tricks_left and not adjusted_down:
                    previous_card_resp_alphamju = card_resp_alphamju  # Save the current result
                    tricks_needed += 1
                    adjusted_up = True  # Mark that we've adjusted up
                    adjusted_down = False  # Reset the down adjustment flag
                    continue  # Continue the loop to try again with the updated tricks_needed

                # If all percent values are 0 and tricks_needed > 1, decrement tricks_needed
                if all_0 and tricks_needed > 1:
                    if adjusted_up:
                        # If we encounter all_0 after adjusting up, revert to the previous result from all_100
                        if previous_card_resp_alphamju is not None:
                            card_resp_alphamju = previous_card_resp_alphamju  # Use the previous result
                    else:
                        tricks_needed -= 1
                        adjusted_down = True  # Mark that we've adjusted down
                        continue  # Continue the loop to try again with the updated tricks_needed
    

                # Collect candidate cards
                for card, percent in card_resp_alphamju:
                      
                    insta_score = card_nn.get(deck52.card52to32(Card.from_symbol(card).code()), 0)
                    candidate = CandidateCard(Card.from_symbol(card), percent, -1, -1, -1, -1, -1, -1, -1, f"NN={insta_score:.2f}")
                    candidate_cards.append(candidate)

                if candidate_cards != []:
                    # Sort by insta_score (descending), and in case of tie, by index (ascending)
                    # Attach original index for stable sorting
                    candidate_cards = [c for _, c in sorted(
                        enumerate(candidate_cards),
                        key=lambda x: (x[1].insta_score, x[1].msg, -x[0]),
                        reverse=True
                    )]
                    card_resp = CardResp(
                        card=candidate_cards[0].card,
                        candidates=candidate_cards,
                        samples=samples,
                        shape=-1,
                        hcp=-1, 
                        quality=quality,
                        who='𝛼𝞵', 
                        claim=-1
                    )
                    return card_resp, card_resp_alphamju

                # If card_resp_alphamju is empty, break out of the loop (or handle as needed)
                break

            # If card_resp_alphamju is empty, break out of the loop (or handle as needed)
            break

        return None, card_resp_alphamju

    def cardbot_play_check(self, trick_i, leader_i, current_trick52, tricks52):
        """A play_check for cardbot: how well the cards the hidden hands have played fit each world.

        Cardbot weighs its worlds by the auction and its BeliefNet only, so a world in which a
        defender ducked the king holding the ace kept its full weight (board 4, 2H by South: West
        played the 7 under the king, yet 75% of the weight had West holding the ace). The worlds are
        scored as BEN's own samples are: the card play models' probability of every card each hidden
        hand played (validate_play_until_now), times the logical check of honours the hand would
        have played (validate_logical_play). BEN draws no samples when cardbot plays, so the play
        states are built here as gameapi builds x_play, with each hidden hand taken from the world.
        """
        if trick_i == 0:
            return None
        hidden_1_i, hidden_2_i = [(3, 2), (0, 2), (0, 3), (2, 0)][self.player_i]
        declarer_nesw = "NESW".index(self.contract[-1])
        n_rows = trick_i + 1
        c32 = deck52.card52to32

        # Every trick as (leader, cards52), the current one last; BEN players 0=LHO 1=dummy 2=RHO 3=declarer
        tricks = []
        leader = 0
        for trick in tricks52[:trick_i]:
            tricks.append((leader, list(trick)))
            leader = (leader + deck52.get_trick_winner_i(trick, (self.strain_i - 1) % 5)) % 4
        tricks.append((leader_i, list(current_trick52)))
        player_cards_played = [[] for _ in range(4)]
        for ld, trick in tricks[:trick_i]:
            for pos, card in enumerate(trick):
                player_cards_played[(ld + pos) % 4].append(c32(card))
        current_trick = [c32(c) for c in current_trick52]

        # Cards each player played from trick t on (the current trick included)
        played_from = np.zeros((4, n_rows, 32), dtype=np.int16)
        for t in range(n_rows):
            for ld, trick in tricks[t:]:
                for pos, card in enumerate(trick):
                    played_from[(ld + pos) % 4, t, c32(card)] += 1
        dummy_now = np.zeros(32, dtype=np.int16)
        for card in np.flatnonzero(self.hand52 if self.player_i == 1 else self.public52):
            dummy_now[c32(int(card))] += int((self.hand52 if self.player_i == 1 else self.public52)[card])

        # Everything but the hidden hand is the same in every world
        templates = {}
        for p in (hidden_1_i, hidden_2_i):
            tpl = np.zeros((n_rows, 298), dtype=np.int16)
            for t in range(n_rows):
                ld, trick = tricks[t]
                tpl[t, 32:64] = dummy_now + played_from[1, t]
                for pos, card in enumerate(trick):
                    i = (ld + pos) % 4
                    if (i - ld) % 4 >= (p - ld) % 4:
                        break
                    # A card played before p in this trick
                    if i == 1:
                        tpl[t, 32 + c32(card)] -= 1
                    tpl[t, 192 + (3 - (p - i) % 4) * 32 + c32(card)] = 1
                if t > 0:
                    pld, ptrick = tricks[t - 1]
                    for pos, card in enumerate(ptrick):
                        tpl[t, 64 + pos * 32 + c32(card)] = 1
                    tpl[t, 288 + pld] = 1
                tpl[t, 292] = self.level
                tpl[t, 293 + self.strain_i] = 1
            templates[p] = tpl
        from cardbot.encoder import cb_card_to_ben

        def check(worlds):
            n = len(worlds)
            states = [np.zeros((n, n_rows, 298), dtype=np.int8) for _ in range(4)]
            for p, tpl in templates.items():
                seat = (declarer_nesw + 1 + p) & 3
                hands = np.zeros((n, 32), dtype=np.int16)
                for wi, w in enumerate(worlds):
                    m = w[seat]
                    while m:
                        lsb = m & -m
                        hands[wi, c32(cb_card_to_ben(lsb.bit_length() - 1))] += 1
                        m ^= lsb
                # The hand at trick t: the cards left plus those played from trick t on
                states[p][:, :, :32] = (hands[:, None, :] + played_from[p][None, :, :]).astype(np.int8)
                states[p][:, :, 32:] = tpl[None, :, 32:].astype(np.int8)
            ones = np.ones(n, dtype=np.float32)
            play_cache = {}
            scores = self.sampler.validate_play_until_now(self.player_i, trick_i, current_trick, leader_i, player_cards_played, hidden_1_i, hidden_2_i, states, ones, self.models, self.contract, ones, play_cache)[4]
            if trick_i >= self.sampler.check_remaining_cards:
                scores = scores * self.sampler.validate_logical_play(self.player_i, trick_i, current_trick, leader_i, player_cards_played, hidden_1_i, hidden_2_i, states, self.models, self.contract, play_cache)
            if self.verbose:
                print(f"Cardbot play check: {n} worlds, scores min {float(np.min(scores)):.4f} max {float(np.max(scores)):.4f}")
                print(f"Cardbot play check scores: [{', '.join(f'{x:.4f}' for x in np.asarray(scores)[:20])}{' ]' if n <= 20 else '...]'}")
            return scores

        return check

    def play_card_cardbot(self, role, trick_i, leader_i, current_trick52, tricks52, players_states, quality, probability_of_occurence, shown_out_suits, play_status):
        """Cardbot as a play engine: its own worlds, scored by BEN as IMPs or matchpoints.

        role 'alone': cardbot's worlds decide (BEN drew no samples for this card).
        role 'blend': merged with BEN's own DD result as PIMC is, cardbot weighing cardbot_weight.
        The card is then chosen as after PIMC: claims, NN tie-breaks and carding included.
        """
        play_check = self.cardbot_play_check(trick_i, leader_i, current_trick52, tricks52)
        with ModelTimer.time_call('cardbot'):
            ev = self.models.cardbot.evaluate_play(self, current_trick52, tricks52, play_check=play_check)
        if ev.fallback is not None:
            return ev.fallback
        # Cardbot's worlds are far from equally likely: always weigh them, the making chance too
        cardbot_cards, claims = self.score_dd_solved(ev.dd_solved, ev.weights, True, weighted_make=True)
        if self.verbose:
            print("Cardbot result:")
            print("\n".join(f"{Card.from_code(k)}: {v}" for k, v in cardbot_cards.items()))
        if role == 'alone':
            card_scores_nn = self.models.cardbot.fast_scores_nn(ev, self.models.n_cards_play)
        else:
            card_scores_nn = self.next_card_softmax(trick_i)
        samples = self.models.cardbot.review_samples(ev, self.sample_hands_for_review)
        if role == 'blend':
            dd_resp_cards, claims = self.get_cards_dd_evaluation(trick_i, leader_i, tricks52, current_trick52, players_states, probability_of_occurence, quality)
            merged = self.merge_candidate_cards(cardbot_cards, dd_resp_cards, "Cardbot", self.models.cardbot_weight, quality)
            engine = "Cardbot-BEN"
        else:
            merged = {card: (*values[:3], f"Cardbot|{values[0]:.2f} {values[1]:.2f} {values[2]:.2f}") for card, values in cardbot_cards.items()}
            quality = ev.quality
            engine = "Cardbot"
        play_reward_threshold_NN = getattr(self.models, 'cardbot_play_reward_threshold_NN', None)
        return self.pick_card_after_pimc_eval(trick_i, leader_i, current_trick52, tricks52, players_states, merged, None, quality, samples, play_status, self.missing_cards, claims, shown_out_suits, card_scores_nn, engine=engine, play_reward_threshold_NN=play_reward_threshold_NN)

    def play_card(self, trick_i, leader_i, current_trick52, tricks52, players_states, worlds, bidding_scores, quality, probability_of_occurence, shown_out_suits, play_status, lead_scores, play_scores, logical_play_scores, discard_scores, features):
        role = cardbot_role(self.models, self.player_i, trick_i)
        if role == 'own':
            return self.models.cardbot.play_card(self, trick_i, leader_i, current_trick52, tricks52)
        if role is not None:
            return self.play_card_cardbot(role, trick_i, leader_i, current_trick52, tricks52, players_states, quality, probability_of_occurence, shown_out_suits, play_status)
        #print(f'{Fore.YELLOW}Play card for player {self.player_i}{Fore.RESET}')
        t_start = time.time()
        samples = []

        # Pre-convert scores to plain Python to avoid numpy scalar overhead in loop
        n_review = min(self.sample_hands_for_review, players_states[0].shape[0])
        bidding_scores_list = bidding_scores[:n_review].tolist() if hasattr(bidding_scores, 'tolist') else list(bidding_scores[:n_review])
        prob_list = probability_of_occurence[:n_review].tolist() if hasattr(probability_of_occurence, 'tolist') else list(probability_of_occurence[:n_review])
        lead_scores_list = lead_scores[:n_review].tolist() if hasattr(lead_scores, 'tolist') else list(lead_scores[:n_review])
        play_scores_list = play_scores[:n_review].tolist() if hasattr(play_scores, 'tolist') else list(play_scores[:n_review])
        logical_play_scores_list = logical_play_scores[:n_review].tolist() if hasattr(logical_play_scores, 'tolist') else list(logical_play_scores[:n_review])
        discard_scores_list = discard_scores[:n_review].tolist() if hasattr(discard_scores, 'tolist') else list(discard_scores[:n_review])
        # Pre-extract hands as int arrays for hand_to_str (needs .reshape)
        hands_arrays = [players_states[p][:n_review, 0, :32].astype(int) for p in range(4)]
        for i in range(n_review):
            samples.append('%s %s %s %s - %.5f %.5f %.5f %.5f %.5f %.5f ' % (
                hand_to_str(hands_arrays[0][i]),
                hand_to_str(hands_arrays[1][i]),
                hand_to_str(hands_arrays[2][i]),
                hand_to_str(hands_arrays[3][i]),
                bidding_scores_list[i],
                prob_list[i],
                lead_scores_list[i],
                play_scores_list[i],
                logical_play_scores_list[i],
                discard_scores_list[i]
            ))
        
        if quality < 0.1 and self.verbose:
            print("Bad Samples:")
            print(samples)

        card_scores_nn = self.next_card_softmax(trick_i)
        if self.verbose:
            print(f'Next card response time: {time.time() - t_start:0.4f}')

        if getattr(self.models, 'play_nn_only', False):
            return self.pick_card_nn_only(current_trick52, tricks52, play_status, samples, quality, card_scores_nn)

        card_resp_alphamju = []
        if self.models.alphamju_declaring and (self.player_i == 1 or self.player_i == 3) and trick_i > self.models.alphamju_trick and play_status != "Discard":
            card_resp, card_resp_alphamju = self.alphamju_evaluation(trick_i, play_status,leader_i,current_trick52,quality,worlds, samples, card_scores_nn)
            if card_resp:
                return card_resp

        preempted = features.get("preempted", False)

        # pimc_use_discarding = False: discards are decided by BEN's own DD alone
        if play_status == "Discard" and not self.models.pimc_use_discarding:
            dd_resp_cards, claims = self.get_cards_dd_evaluation(trick_i, leader_i, tricks52, current_trick52, players_states, probability_of_occurence, quality)
            self.update_with_alphamju(card_resp_alphamju, dd_resp_cards)
            card_resp = self.pick_card_after_dd_eval(trick_i, leader_i, current_trick52, tricks52, players_states, dd_resp_cards, bidding_scores, quality, samples, play_status, self.missing_cards, claims, shown_out_suits, card_scores_nn)
        else:                    
            if self.pimc_declaring and (self.player_i == 1 or self.player_i == 3):
                timer_label = 'ace_declaring' if self.pimc.__class__.__name__ == 'ACEDLL' else 'pimc_declaring'
                with ModelTimer.time_call(timer_label):
                    pimc_resp_cards = self.pimc.nextplay(self.player_i, shown_out_suits, self.missing_cards)
                if self.verbose:
                    print("PIMC result:")
                    print("\n".join(f"{Card.from_code(k)}: {v}" for k, v in pimc_resp_cards.items()))
                assert pimc_resp_cards is not None, "PIMC result is None"
                claims = ([], None)
                if self.models.pimc_ben_dd_declaring:
                    #print(pimc_resp_cards)
                    dd_resp_cards, claims = self.get_cards_dd_evaluation(trick_i, leader_i, tricks52, current_trick52, players_states, probability_of_occurence, quality)

                    if preempted and self.models.pimc_after_preempt:
                        weight = 1 - self.models.pimc_after_preempt_weight
                    else:
                        weight = self.models.pimc_ben_dd_declaring_weight
                    merged_card_resp = self.merge_candidate_cards(pimc_resp_cards, dd_resp_cards, "PIMC", weight, quality)
                else:
                    merged_card_resp = pimc_resp_cards
                self.update_with_alphamju(card_resp_alphamju, merged_card_resp)
                card_resp = self.pick_card_after_pimc_eval(trick_i, leader_i, current_trick52, tricks52, players_states, merged_card_resp, bidding_scores, quality, samples, play_status, self.missing_cards, claims, shown_out_suits, card_scores_nn)            
            else:
                if self.pimc_defending and (self.player_i == 0 or self.player_i == 2):
                    timer_label = 'ace_defending' if self.pimc.__class__.__name__ == 'ACEDefDLL' else 'pimc_defending'
                    with ModelTimer.time_call(timer_label):
                        pimc_resp_cards = self.pimc.nextplay(self.player_i, shown_out_suits, self.missing_cards)
                    if self.verbose:
                        print("PIMCDef result:")
                        print("\n".join(f"{Card.from_code(k)}: {v}" for k, v in pimc_resp_cards.items()))

                    assert pimc_resp_cards is not None, "PIMCDef result is None"
                    claims = ([], None)
                    if self.models.pimc_ben_dd_defending:
                        #print(pimc_resp_cards)
                        dd_resp_cards, claims = self.get_cards_dd_evaluation(trick_i, leader_i, tricks52, current_trick52, players_states, probability_of_occurence, quality)
                        #print(dd_resp_cards)
                        merged_card_resp = self.merge_candidate_cards(pimc_resp_cards, dd_resp_cards, "PIMCDef", self.models.pimc_ben_dd_defending_weight, quality)
                    else:
                        merged_card_resp = pimc_resp_cards
                    self.update_with_alphamju(card_resp_alphamju, merged_card_resp)
                    card_resp = self.pick_card_after_pimc_eval(trick_i, leader_i, current_trick52, tricks52, players_states, merged_card_resp, bidding_scores, quality, samples, play_status, self.missing_cards, claims, shown_out_suits, card_scores_nn)            
                    
                else:
                    ben_timer = 'ben_declaring' if (self.player_i == 1 or self.player_i == 3) else 'ben_defending'
                    with ModelTimer.time_call(ben_timer):
                        dd_resp_cards, claims = self.get_cards_dd_evaluation(trick_i, leader_i, tricks52, current_trick52, players_states, probability_of_occurence, quality)
                    self.update_with_alphamju(card_resp_alphamju, dd_resp_cards)
                    card_resp = self.pick_card_after_dd_eval(trick_i, leader_i, current_trick52, tricks52, players_states, dd_resp_cards, bidding_scores, quality, samples, play_status, self.missing_cards, claims, shown_out_suits, card_scores_nn)

        if self.verbose:
            print(f'Play card response time: {time.time() - t_start:0.4f}')
        return card_resp

    def pick_card_nn_only(self, current_trick52, tricks52, play_status, samples, quality, card_scores_nn):
        # The neural network's card, with nothing else deciding (config play_nn_only): the legal
        # card with the highest NN score. The small cards share one NN slot, so equal scores go to
        # the lowest card.
        card_nn = {c: float(s) for c, s in enumerate(card_scores_nn)}
        legal = [c for c in range(52) if self.hand52[c] > 0]
        if current_trick52:
            same_suit = [c for c in legal if c // 13 == current_trick52[0] // 13]
            if same_suit:
                legal = same_suit
        scores = {c: self.get_nn_score(deck52.card52to32(c), c, card_nn, play_status, tricks52) for c in legal}
        # card code = 13 * suit + rank with the ace as 0, so a higher code is a lower card
        ranked = sorted(legal, key=lambda c: (-scores[c], -c))
        candidates = [self.create_card([0, 0, 0, 0], c, 0, 0, 0, "NN only", 0, round(scores[c], 3)) for c in ranked]
        return CardResp(
            card=Card.from_code(ranked[0]),
            candidates=candidates,
            samples=samples,
            shape=-1,
            hcp=-1,
            quality=quality,
            who="NN-only",
            claim=-1
        )

    def update_with_alphamju(self, card_resp_alphamju, merged_card_resp):
        for card, percent in card_resp_alphamju:
            card52 = Card.from_symbol(card).code()
            if card52 in merged_card_resp:
                values = merged_card_resp[card52]
                updated_msg = values[-1] + f"|𝛼𝞵 {percent}%"
                merged_card_resp[card52] = (*values[:-1], updated_msg)

    def get_cards_dd_evaluation(self, trick_i, leader_i, tricks52, current_trick52, players_states, probabilities_list, bidding_quality):
        
        n_samples = players_states[0].shape[0]
        assert n_samples > 0, "No samples for DDSolver"

        use_probability = self.models.use_probability 
        cards_played = list([card for trick in tricks52 for card in trick])
        # All previously played pips are also unavailable, so we use the original dummy and not what we can see
        # unavailable_cards = set(list(np.nonzero(self.hand52)[0]) + list(np.nonzero(self.dummy)[0]) + current_trick52)
        unavailable_cards = set(list(np.nonzero(self.hand52)[0]) + list(np.nonzero(self.public52)[0]) + current_trick52 + cards_played)

        pips = [
            [c for c in range(7, 13) if i*13+c not in unavailable_cards] for i in range(4)
        ]

        current_trick_players = [(leader_i + i) % 4 for i in range(len(current_trick52))]
        rng = self.get_random_generator()
        hands_pbn = []
        for i in range(n_samples):
            hands = [None, None, None, None]
            for j in range(4):
                rng.shuffle(pips[j])
            pip_i = [0, 0, 0, 0]

            hands[self.player_i] = deck52.deal_to_str(self.hand52)
            hands[[1,3,1,1][self.player_i]] = deck52.deal_to_str(self.public52)

            for j in range(4):
                if hands[j] is None:
                    suits = []
                    # Use plain Python list to avoid numpy scalar operations in tight loop
                    hand32 = players_states[j][i,trick_i,:32].tolist()
                    hand32 = [int(x) for x in hand32]

                    # if already played to the trick, subtract the card from the hand
                    if j in current_trick_players:
                        card_of_j = current_trick52[current_trick_players.index(j)]
                        hand32[deck52.card52to32(card_of_j)] -= 1
                    # Reshape as plain Python: 4 suits of 8 cards
                    hand_suits = [hand32[s*8:(s+1)*8] for s in range(4)]

                    for suit_i in range(4):
                        suit = []
                        for card_i in range(8):
                            if hand_suits[suit_i][card_i] == 0:
                                continue
                            if card_i < 7:
                                if suit_i * 13 + card_i not in current_trick52:
                                    suit.append(card_i)
                            else:
                                for _ in range(hand_suits[suit_i][card_i]):
                                    try:
                                        if pip_i[suit_i] < len(pips[suit_i]):
                                            pip = pips[suit_i][pip_i[suit_i]]

                                            if suit_i * 13 + pip not in current_trick52:
                                                suit.append(pip)
                                                pip_i[suit_i] += 1
                                    except:
                                        import pdb; pdb.set_trace()

                        suits.append(''.join([symbols[card] for card in sorted(suit)]))
                    hands[j] = '.'.join(suits)
            # We always use West as start, but hands are in BEN from LHO
            hands_pbn.append('N:' + ' '.join(hands))


        if self.verbose:
            print(f'PBN hands ({len(hands_pbn)} samples):')
            for idx, pbn in enumerate(hands_pbn):
                print(f'  [{idx:2d}] {pbn}')
        
        t_start = time.time()
        if self.verbose:
            print("Samples:", n_samples, " Solving:",len(hands_pbn))
        
        dd_solved = self.dds.solve(self.strain_i, leader_i, current_trick52, hands_pbn, 3, purpose="play")
        # Kept for the tie-break in prefer_losing_trick_now
        self._dd_eval_ctx = {"trick_i": trick_i, "current_trick": list(current_trick52), "pbn": hands_pbn,
                             "dd": dd_solved, "prob": probabilities_list, "use_probability": use_probability}
        result = self.score_dd_solved(dd_solved, probabilities_list, use_probability)
        if self.verbose:
            print(f'dds took: {(time.time() - t_start):0.4f}')
        return result

    def score_dd_solved(self, dd_solved, probabilities_list, use_probability, weighted_make=False):
        """Expected tricks, IMP/MP score and making chance per card from DD results.

        dd_solved maps each card to the tricks this side takes on every world, the worlds
        weighted by probabilities_list (summing to 1) when use_probability. Shared by BEN's own
        samples and by other engines that solve their own worlds (cardbot), so every engine
        is scored the same way for IMPs and matchpoints. weighted_make: weigh the making
        chance too, for engines whose worlds are far from equally likely.
        Returns ({card: (tricks, score, p_make, msg)}, (claim_cards, max_tricks)).
        """
        # if defending the target is another
        level = int(self.contract[0])
        if self.player_i % 2 == 1:
            tricks_needed = level + 6 - self.n_tricks_taken
        else:
            tricks_needed = 13 - (level + 6) - self.n_tricks_taken + 1

        if self.verbose:
            print(f"Tricks needed: {tricks_needed} (level={level}, n_tricks_taken={self.n_tricks_taken}, player_i={self.player_i})")
            print("Calculating tricks. Using probability {}".format(use_probability))
            self.dds.print_dd_results(dd_solved)
        if use_probability:
            card_tricks = self.dds.expected_tricks_dds_probability(dd_solved, probabilities_list)
        else:
            card_tricks = self.dds.expected_tricks_dds(dd_solved)
        #print(card_tricks)
        if weighted_make and use_probability:
            probs = [float(p) for p in probabilities_list]
            making = {card: round(sum(p for p, x in zip(probs, values) if x >= tricks_needed), 3) for card, values in dd_solved.items()}
        else:
            making = self.dds.p_made_target(tricks_needed)(dd_solved)

        if self.verbose:
            print(f"Making probability (p_make with tricks_needed={tricks_needed}):")
            for card, prob in making.items():
                print(f"  {deck52.decode_card(card)}: {prob:.3f}")

        if self.models.use_real_imp_or_mp:
            if self.verbose:
                print(f"Probabilities: [{', '.join(f'{x:>6.2f}' for x in probabilities_list[:20])}{' ]' if len(probabilities_list) <= 20 else '...]'}")

            # print("Calculated scores")
            real_scores = calculate.calculate_score(dd_solved, self.n_tricks_taken, self.player_i, self.score_by_tricks_taken)
            if self.verbose:
                print("Real scores")
                print("\n".join(
                    f"{Card.from_code(int(k))}: [{', '.join(f'{x:>5}' for x in v[:20])}{' ]' if len(v) <= 20 else '...'}"
                    for k, v in real_scores.items()
                ))

            if use_probability:
                if self.models.matchpoint:
                    card_ev = calculate.calculate_mp_score_probability(dd_solved,probabilities_list)
                else:
                    card_ev = calculate.calculate_imp_score_probability(real_scores,probabilities_list)
            else:
                if self.models.matchpoint:
                    card_ev = calculate.calculate_mp_score(real_scores)
                else:
                    card_ev = calculate.calculate_imp_score(real_scores)

        else:
            if use_probability:
                if self.models.matchpoint:
                    card_ev = calculate.get_card_ev_mp_probability(dd_solved, probabilities_list)
                else:
                    card_ev = calculate.get_card_ev_probability(dd_solved, probabilities_list, self.n_tricks_taken, self.player_i, self.score_by_tricks_taken)
            else:
                if self.models.matchpoint:
                    card_ev = calculate.get_card_ev_mp(dd_solved, self.n_tricks_taken, self.player_i)
                else:
                    card_ev = calculate.get_card_ev(dd_solved, self.n_tricks_taken, self.player_i, self.score_by_tricks_taken)

        card_result = {}
        claim_cards = []
        max_value = round(max(card_tricks.values()),1)
        claim_cards = [k for k, v in card_tricks.items() if abs(v - max_value) <= 0.0001]
        for key in dd_solved.keys():
            card_result[key] = (card_tricks[key], card_ev[key], making[key], "")
            if self.verbose:
                print(f'{deck52.decode_card(key)} {card_tricks[key]:0.3f} {card_ev[key]:5.2f} {making[key]:0.2f}')

        return card_result, (claim_cards, max_value)
    
    
    def next_card_softmax(self, trick_i):
        if self.verbose:
            print(f"next_card_softmax. Model: {self.playermodel.name} trick: {trick_i+1}")

        cards_softmax = self.playermodel.next_cards_softmax(self.x_play[:,:(trick_i + 1),:])
        assert cards_softmax.shape == (1, 32), f"Expected shape (1, 32), but got shape {cards_softmax.shape}"

        x = follow_suit(
            cards_softmax,
            binary.BinaryInput(self.x_play[:,trick_i,:]).get_player_hand(),
            binary.BinaryInput(self.x_play[:,trick_i,:]).get_this_trick_lead_suit(),
        )

        # Log features + model output for cross-validation with C# implementation
        log_path = os.environ.get("BEN_PLAY_LOG")
        if log_path:
            self._log_play_state(log_path, trick_i, cards_softmax[0], x.reshape(-1))

        return x.reshape(-1)

    def _log_play_state(self, log_path, trick_i, raw_softmax, follow_suit_softmax):
        """Append a JSON entry with features + model output for cross-validation."""
        entry = {
            "player_i": self.player_i,
            "trick_i": trick_i,
            "model_name": self.playermodel.name,
            "contract": self.contract,
            "level": self.level,
            "strain_i": self.strain_i,
            "x_play": self.x_play[0, :(trick_i + 1), :].tolist(),
            "raw_softmax": raw_softmax.tolist(),
            "follow_suit_softmax": follow_suit_softmax.tolist(),
            "hand": self.x_play[0, trick_i, :32].tolist(),
            "seen_hand": self.x_play[0, trick_i, 32:64].tolist(),
        }
        # Append to JSONL file (one JSON object per line)
        try:
            with open(log_path, "a") as f:
                f.write(json.dumps(entry) + "\n")
        except Exception as e:
            print(f"Warning: could not write play log: {e}")

    def log_player_model_input(self, trick_i):
        """Log the player model input tensor in human-readable format for ONNX comparison."""
        x = self.x_play[:, trick_i, :]  # Shape: (1, 298)

        # Card symbols for 32-card representation (8 cards per suit: A,K,Q,J,T,9,8,x)
        ranks = ['A', 'K', 'Q', 'J', 'T', '9', '8', 'x']
        suits = ['S', 'H', 'D', 'C']

        def decode_hand32(binary_hand):
            """Convert 32-bit binary hand to readable string."""
            result = []
            for suit_i, suit in enumerate(suits):
                cards = []
                for rank_i, rank in enumerate(ranks):
                    idx = suit_i * 8 + rank_i
                    if binary_hand[idx] > 0:
                        cards.append(rank * int(binary_hand[idx]))
                result.append(''.join(cards) if cards else '-')
            return '.'.join(result)

        def decode_card32(binary_card):
            """Convert 32-bit one-hot to card string."""
            idx = np.argmax(binary_card)
            if np.max(binary_card) == 0:
                return "--"
            suit_i = idx // 8
            rank_i = idx % 8
            return f"{suits[suit_i]}{ranks[rank_i]}"

        print(f"\n=== PLAYER MODEL INPUT (trick {trick_i+1}) ===")
        print(f"Input shape: {x.shape}")

        # Player hand (0:32)
        player_hand = x[0, 0:32]
        print(f"[0:32] Player hand: {decode_hand32(player_hand)}")

        # Public/dummy hand (32:64)
        public_hand = x[0, 32:64]
        print(f"[32:64] Public hand: {decode_hand32(public_hand)}")

        # Last trick cards (64:192 = 4 x 32)
        print("[64:192] Last trick cards:")
        for i in range(4):
            start = 64 + i * 32
            end = start + 32
            card = decode_card32(x[0, start:end])
            print(f"  [{start}:{end}] Card {i}: {card}")

        # Current trick cards (192:288 = 3 x 32)
        print("[192:288] Current trick cards (LHO, Partner, RHO):")
        positions = ['LHO', 'Partner', 'RHO']
        for i in range(3):
            start = 192 + i * 32
            end = start + 32
            card = decode_card32(x[0, start:end])
            print(f"  [{start}:{end}] {positions[i]}: {card}")

        # Last trick lead (288:292) - one-hot
        last_lead = x[0, 288:292]
        lead_idx = np.argmax(last_lead) if np.max(last_lead) > 0 else -1
        lead_positions = ['Declarer', 'Dummy', 'LHO', 'RHO']
        print(f"[288:292] Last trick lead: {last_lead} -> {lead_positions[lead_idx] if lead_idx >= 0 else 'None'}")

        # Level (292)
        level = int(x[0, 292])
        print(f"[292] Level: {level}")

        # Strain (293:298) - one-hot for NT, S, H, D, C
        strain = x[0, 293:298]
        strain_names = ['NT', 'S', 'H', 'D', 'C']
        strain_idx = np.argmax(strain) if np.max(strain) > 0 else -1
        print(f"[293:298] Strain: {strain} -> {strain_names[strain_idx] if strain_idx >= 0 else 'Unknown'}")

        # Print raw values for debugging ONNX
        print(f"\n--- RAW INPUT TENSOR ---")
        print(x[0])

    def calculate_sure_tricks(self, our_hands, missing_cards):
        def suit_indices(suit_index):
            """Returns the start and end indices for a suit."""
            return suit_index * 13, (suit_index + 1) * 13

        def extract_cards(hand, suit_index):
            """Extracts cards for a suit from a hand."""
            start, end = suit_indices(suit_index)
            return [12 - i for i, value in enumerate(hand[start:end]) if value == 1]

        def extract_symbols(hand, suit_index):
            """Extracts cards for a suit from a hand."""
            start, end = suit_indices(suit_index)
            return ''.join([symbols[i] for i, value in enumerate(hand[start:end]) if value == 1])

        def sure_tricks_in_suit(our_hand1, our_hand2, opponents_hand):
            """Calculates the sure tricks in a single suit."""
            max_tricks_possible = max(len(our_hand1), len(our_hand2))
            our_cards = sorted(our_hand1 + our_hand2, reverse=True)  # Sorted in descending order
            # If we can take all the tricks in ths suit we will not adjust
            if our_cards == [] or opponents_hand == []:
                return 0
            opponents_cards = sorted(opponents_hand, reverse=True)

            sure_tricks = 0
            opponent_highest = opponents_cards.pop(0)
            # Perhaps we should count possible tricks
            for our_card in our_cards:
                
                # Card 
                if opponent_highest > our_card:
                    break
                else:
                    sure_tricks += 1
                    if sure_tricks >= max_tricks_possible:
                        break
            #This need to evaluate hw many tricks we can take in the suit
            print("We do not want to create tricks for the opponents")
            print(len(opponents_hand)/2, max_tricks_possible, sure_tricks)
            # We do not want to create tricks for the opponents
            if len(opponents_hand)/2 > (max_tricks_possible - sure_tricks):
                return (max_tricks_possible - sure_tricks - (len(opponents_hand)/2)) / 100

            return (max_tricks_possible) / 100

        results = {}

        for suit_index in range(4):
            # Extract cards for the current suit
            our_hand1 = extract_cards(our_hands[0], suit_index)
            our_hand2 = extract_cards(our_hands[1], suit_index)
            opponents_hand = extract_cards(missing_cards, suit_index)
            # Calculate score tricks for the current suit
            if len(opponents_hand) == 0:
                results[suit_index] = 0
                continue

            max_tricks_possible = max(len(our_hand1), len(our_hand2))
            if max_tricks_possible < 2:
                results[suit_index] = 0
                continue

            if not hasattr(self, 'suitc'):
                results[suit_index] = 0
                continue

            our_hand1_symbols = extract_symbols(our_hands[0], suit_index)
            our_hand2_symbols = extract_symbols(our_hands[1], suit_index)
            opponents_hand_symbols = extract_symbols(missing_cards, suit_index)
            try:
                tricks = self.suitc.get_suit_tricks(our_hand1_symbols, our_hand2_symbols, opponents_hand_symbols)
            except Exception as ex:
                # A SuitC failure/timeout must not abort the whole evaluation;
                # skip this suit's adjustment (same fallback as no suitc above).
                sys.stderr.write(f"{Fore.RED}SuitC get_suit_tricks failed: {ex}{Fore.RESET}\n")
                results[suit_index] = 0
                continue
            if max_tricks_possible == tricks:
                results[suit_index] = 0
                continue
            if len(opponents_hand) > (max_tricks_possible):
                results[suit_index] = round((max_tricks_possible - tricks - (len(opponents_hand)/2)) / 10,2)
            else:
                results[suit_index] = round((max_tricks_possible - tricks) / 10, 2)

            #tricks = sure_tricks_in_suit(our_hand1, our_hand2, opponents_hand)
            #results[suit_index] = tricks
        return results

    def calculate_suit_adjust_for_nt(self, leader_i, play_status, strain_i, trump_adjust, tricks52):
        # Only for dummy and declarer snd NT
        result = [0,0,0,0]
        if self.strain_i != 0:
            result[strain_i-1] = trump_adjust
            return result
        if leader_i % 2 != 1:
            return result
        # Only adjustment if we are on lead
        if play_status != "Lead": 
            return result
        s = []
        if self.models.use_suit_adjust:
            played_cards = np.zeros(52)
            remaining_cards = np.ones(52)
            for i in range(len(tricks52)):
                for J in range(4):
                    played_cards[tricks52[i][J]] = 1
            remaining_cards -= played_cards
            remaining_cards -= self.hand52
            remaining_cards -= self.public52
            result = self.calculate_sure_tricks([self.hand52, self.public52], remaining_cards)

        if self.verbose:
            print("Suit adjust", result)
        return result
        
    # Trying to help BEN to know, when to draw trump, and when not to
    def calculate_trump_adjust(self, play_status, tricks52):
        trump_adjust = 0
        # No adjust for NT
        if self.strain_i == 0:
            return trump_adjust
        # No adjust unless we are making a lead
        if play_status != "Lead":
            return trump_adjust
         
        # Only in suit contract and if we are on lead and we are declaring
        if self.player_i % 2 ==0:
            return trump_adjust

        # Only adjust if we are controlling the suit
        # Remember adjust is helping declarer so we still play trump if DD suggest it
        if self.missing_cards_initial[self.strain_i-1] > 5:
            return trump_adjust

        used_trumps = []
        for trick in tricks52:
            for card in trick:
                if card // 13 == self.strain_i -1:
                    used_trumps.append(card % 13)
        highest_trump = -1
        for i in range(13):  # Check numbers from 0 to 12
            if i not in used_trumps:
                highest_trump = i
                break

        if self.verbose:
            print("Used trumps", used_trumps, highest_trump, self.missing_cards[self.strain_i-1], self.hand52[highest_trump + (self.strain_i-1) * 13], self.public52[highest_trump + (self.strain_i-1) * 13])
        # Only 1 trump left, and they have it
        if self.missing_cards[self.strain_i-1] == 1 and self.hand52[highest_trump + (self.strain_i-1) * 13] + self.public52[highest_trump + (self.strain_i-1) * 13] == 0:
            # If they have the highest we will not adjust the play of trump
            return trump_adjust
        
        # Any outstanding trump?
        if self.models.draw_trump_reward > 0 and self.missing_cards[self.strain_i-1] > 0:
            trump_adjust = self.models.draw_trump_reward
        # Just to be sure we won't show opps that they have no trump
        if self.models.draw_trump_penalty > 0 and self.missing_cards[self.strain_i-1] == 0:
            trump_adjust = -self.models.draw_trump_penalty
        if self.models.use_real_imp_or_mp:
            if self.models.matchpoint:
                trump_adjust = trump_adjust * 2
            else:
                if (trump_adjust > 0):
                    trump_adjust = trump_adjust * 2
                else:
                    trump_adjust = trump_adjust / 2
        if self.verbose:
            print("Trump adjust", trump_adjust)
        return trump_adjust

    def pick_card_after_pimc_eval(self, trick_i, leader_i, current_trick, tricks52,  players_states, card_dd, bidding_scores, quality, samples, play_status, missing_cards, claim, shown_out_suits, card_scores_nn, engine=None, play_reward_threshold_NN=None):
        if play_reward_threshold_NN is None:
            play_reward_threshold_NN = self.models.play_reward_threshold_NN
        bad_play = []
        claim_cards, claim_tricks = claim
        if claim_cards :
            if claim_tricks > 10 - trick_i:
                # DD we could claim, so let us check if one card is better
                bad_play = self.claimer.claimcheck(
                    strain_i=self.strain_i,
                    player_i=self.player_i,
                    hands52=[self.hand52, self.public52],
                    tricks52=tricks52,
                    claim_cards=claim_cards,
                    shown_out_suits=shown_out_suits,
                    missing_cards=missing_cards,
                    current_trick=current_trick,
                    n_samples=50,
                    tricks=claim_tricks,
                )
                claim_cards = [card for card in claim_cards if card not in bad_play]
                # If no claim card left, then we won't adjust bad_play cards
                if not claim_cards:
                    bad_play = []
            else:
                claim_cards = []

        if self.verbose:
            print(f"Claim cards after check: {claim_cards}, Bad claim cards {bad_play}. Tricks {claim_tricks}")

        # Create a lookup dictionary to find the scores
        card_nn = {c: round(s, 3) for c, s in zip(np.arange(self.models.n_cards_play), card_scores_nn)}
        
        trump_adjust = self.calculate_trump_adjust(play_status, tricks52)
    
        suit_adjust = self.calculate_suit_adjust_for_nt(leader_i, play_status, self.strain_i, trump_adjust, tricks52)

        # Problem with playing the J from Jxxx as it might be a trick.  Seems to be in second hand as defender when card is played from dummu
        #if self.player_i == 2:
        #    if len(current_trick) == 1:
        #        print("Second hand")

        if self.verbose:
            print(f'Suit adjust: {suit_adjust}, Trump adjust: {trump_adjust}, play_status: {play_status}')
        candidate_cards = []
        
        current_suit = 0
        current_insta_score = 0
        for card52, (e_tricks, e_score, e_make, msg) in card_dd.items():
            adjust_card = suit_adjust[card52 // 13]
            card32 = deck52.card52to32(card52)
            insta_score = self.get_nn_score(card32, card52, card_nn, play_status, tricks52)
            if len(claim_cards) == 0:
                # Ignore cards not suggested by the NN
                if insta_score < self.models.pimc_trust_NN:
                    continue
                if insta_score > play_reward_threshold_NN and play_reward_threshold_NN > 0:
                    if self.models.matchpoint:
                        adjust_card += round(insta_score * self.models.play_reward_threshold_NN_factor_MP,2)
                    else:
                        adjust_card += round(insta_score * self.models.play_reward_threshold_NN_factor_IMP,2)
            else:
                # If we can take rest we don't adjust, then NN will decide if equal
                # Another option could be to resample the hands without restrictions
                if e_tricks >= 13 - trick_i:
                    # Keep the trump adjust, so drawing trump wins a tie with a side suit
                    if card52 // 13 != self.strain_i - 1:
                        adjust_card = 0
                if card52 in bad_play:
                    adjust_card += -0.2            

            card = self.create_card(suit_adjust, card52, e_tricks, e_score, e_make, msg, adjust_card, insta_score)

            # For now we want lowest card first - in deck it is from A->2 so highest value is lowest card
            if (card52 > current_suit) and (insta_score == current_insta_score) and (card52 // 13 == current_suit // 13):
                candidate_cards.insert(0, card)
            else:
                candidate_cards.append(card)
            current_suit = card52
            current_insta_score = insta_score


        if self.models.use_real_imp_or_mp:
            if self.models.matchpoint:
                candidate_cards = sorted(enumerate(candidate_cards), key=lambda x: (x[1].expected_score_mp, x[1].expected_tricks_dd, x[1].insta_score, -x[0]), reverse=True)
            else:
                candidate_cards = sorted(enumerate(candidate_cards), key=lambda x: (x[1].expected_score_imp, x[1].expected_tricks_dd, x[1].insta_score, -x[0]), reverse=True)
        else:            
            if self.models.matchpoint:
                candidate_cards = sorted(enumerate(candidate_cards), key=lambda x: (x[1].expected_tricks_dd, x[1].insta_score, -x[0]), reverse=True)
            else:
                candidate_cards = sorted(enumerate(candidate_cards), key=lambda x: (round(5*x[1].p_make_contract, 1), x[1].expected_score_dd, x[1].insta_score, -x[0]), reverse=True)

        candidate_cards = [card for _, card in candidate_cards]

        if self.verbose:
            for i in range(len(candidate_cards)):
                print(candidate_cards[i].card, f"{candidate_cards[i].insta_score:.3f}", candidate_cards[i].expected_tricks_dd, round(5 * candidate_cards[i].p_make_contract, 1), int(candidate_cards[i].expected_tricks_dd * 10) / 10)

        if engine is not None:
            who = f"{engine}-{'MP' if self.models.matchpoint else 'IMP'}"
        elif self.models.matchpoint:
            if self.models.pimc_ben_dd_declaring or self.models.pimc_ben_dd_defending:
                who = "PIMC-BEN-MP"
            else:
                who = "BEN-MP"
        else:
            if self.models.pimc_ben_dd_declaring or self.models.pimc_ben_dd_defending:
                who = "PIMC-BEN-IMP"
            else:
                who = "BEN-IMP"

        right_card, who = carding.select_right_card_for_play(candidate_cards, self.get_random_generator(), self.contract, self.models, self.hand_str, self.public_hand_str, self.player_i, tricks52, current_trick, missing_cards, play_status, who, claim_cards,self.verbose)
        best_card_resp = CardResp(
            card=right_card,
            candidates=candidate_cards,
            samples=samples,
            shape=-1,
            hcp=-1, 
            quality=quality,
            who = who, 
            claim = -1 if not claim_cards else claim_tricks
        )
        return best_card_resp

    def get_nn_score(self, card32, card52, card_nn, play_status, tricks52):

        if play_status == "Lead":
            if len(tricks52) > 8:
                #print(card52)
                higher_cards = card52 % 13
                for trick in tricks52:
                    for card in trick:
                        if card // 13 == card52 // 13:
                            if card % 13 < card52 % 13:
                                higher_cards -=1
                # When playing the last 5 tricks we add priority to winners, and do not trust the neural network
                if higher_cards == 0:
                    return max(card_nn.get(card32, 0), 0.5)

        return card_nn.get(card32, 0)

    def pick_card_after_dd_eval(self, trick_i, leader_i, current_trick, tricks52, players_states, card_dd, bidding_scores, quality, samples, play_status, missing_cards, claim, shown_out_suits, card_scores_nn):
        bad_play = []
        # print(f"Claim cards before check: {claim}")
        claim_cards, claim_tricks = claim
        if claim_cards :
            if claim_tricks > 10 - trick_i:
                # DD we could claim, so let us check if one card is better
                bad_play = self.claimer.claimcheck(
                    strain_i=self.strain_i,
                    player_i=self.player_i,
                    hands52=[self.hand52, self.public52],
                    tricks52=tricks52,
                    claim_cards=claim_cards,
                    shown_out_suits=shown_out_suits,
                    missing_cards=missing_cards,
                    current_trick=current_trick,
                    n_samples=50,
                    tricks=claim_tricks,
                )
                claim_cards = [card for card in claim_cards if card not in bad_play]
                # If no claim card left, then we won't adjust bad_play cards
                if not claim_cards:
                    bad_play = []
            else:
                claim_cards = []

        if self.verbose:
            print(f"Claim cards after check: {claim_cards}, Bad claim cards {bad_play}. Tricks {claim_tricks}")

        # Create a lookup dictionary to find the scores
        card_nn = {c: round(s, 3) for c, s in zip(np.arange(self.models.n_cards_play), card_scores_nn)}

        trump_adjust = self.calculate_trump_adjust(play_status, tricks52)

        suit_adjust = self.calculate_suit_adjust_for_nt(leader_i, play_status, self.strain_i, trump_adjust, tricks52)

        # Problem with playing the J from Jxxx as it might be a trick.  Seems to be in second hand as defender when card is played from dummu
        #if self.player_i == 2:
        #    if len(current_trick) == 1:
        #        print("Second hand")

        if self.verbose:
            print(f'Suit adjust: {suit_adjust}, Trump adjust: {trump_adjust}, play_status: {play_status}')
        candidate_cards = []
        
        current_card = 0
        current_insta_score = 0
        # Small cards come from DD, but if a sequence is present it is the highest card
        for card52, (e_tricks, e_score, e_make, msg) in card_dd.items():
            adjust_card = suit_adjust[card52 // 13]
            card32 = deck52.card52to32(card52)
            insta_score = self.get_nn_score(card32, card52, card_nn, play_status, tricks52)
            if len(claim_cards) == 0:
            # Ignore cards not suggested by the NN
                if insta_score < self.models.pimc_trust_NN:
                    continue
                if insta_score > self.models.play_reward_threshold_NN and self.models.play_reward_threshold_NN > 0:
                    if self.models.matchpoint:
                        adjust_card += round(insta_score * self.models.play_reward_threshold_NN_factor_MP,2)
                    else:
                        adjust_card += round(insta_score * self.models.play_reward_threshold_NN_factor_IMP,2)
            else:
                # If we can take rest we don't adjust, then NN will decide if equal
                # Another option could be to resample the hands without restrictions
                if e_tricks == 13 - trick_i:
                    # Calculate valid claim cards
                    if card32 // 8 != self.strain_i - 1:
                        adjust_card = 0
                if card52 in bad_play:
                    adjust_card = -0.05            
                    
            card = self.create_card(suit_adjust, card52, e_tricks, e_score, e_make, msg, adjust_card, insta_score)
            # For now we want lowest card first - in deck it is from A->2 so highest value is lowest card
            if (card52 > current_card) and (insta_score == current_insta_score) and (card52 // 13 == current_card // 13):
                candidate_cards.insert(0, card)
            else:
                candidate_cards.append(card)

            current_card = card52
            current_insta_score = insta_score

        valid_bidding_samples = np.sum(bidding_scores >= self.sampler.bidding_threshold_sampling)
        if self.models.use_real_imp_or_mp:
            if self.models.matchpoint:
                candidate_cards = sorted(enumerate(candidate_cards), key=lambda x: (x[1].expected_score_mp, x[1].expected_tricks_dd, x[1].insta_score, -x[0]), reverse=True)
                who = "MP-calc"

            else:
                candidate_cards = sorted(enumerate(candidate_cards), key=lambda x: (x[1].expected_score_imp, x[1].expected_tricks_dd, x[1].insta_score, -x[0]), reverse=True)
                who = "IMP-calc"
            candidate_cards = [card for _, card in candidate_cards]
        else:            
            # Now we will select the card to play
            # We have 3 factors, and they could all be right, so we remove most of the decimals
            # We should probably also consider bidding_scores in this 
            # If we have bad quality of samples we should probably just use the neural network
            if valid_bidding_samples >= 0:
                if self.models.matchpoint:
                    #for i in range(len(candidate_cards)):
                    #    print(candidate_cards[i].card, candidate_cards[i].insta_score, int(candidate_cards[i].expected_tricks_dd* 10) / 10, candidate_cards[i].p_make_contract, candidate_cards[i].expected_score_dd, int(candidate_cards[i].expected_tricks_dd * 10) / 10)
                    candidate_cards = sorted(enumerate(candidate_cards), key=lambda x: (round(x[1].expected_score_dd, 0), round(5*x[1].p_make_contract, 1), round(x[1].insta_score, 3), -x[0]), reverse=True)
                    who = "NN-MP"
                    #print("Who", who)
                else:
                    candidate_cards = sorted(enumerate(candidate_cards), key=lambda x: (round(5*x[1].p_make_contract, 1), int(x[1].expected_tricks_dd * 1000) / 1000, round(x[1].expected_score_dd, 0), round(x[1].insta_score, 3), -x[0]), reverse=True)
                    who = "NN-Make"
                    #print("Who", who)
                candidate_cards = [card for _, card in candidate_cards]
                # for i in range(len(candidate_cards)):
                #     print(candidate_cards[i].card, candidate_cards[i].insta_score, int(candidate_cards[i].expected_tricks_dd* 10) / 10, round(5*candidate_cards[i].p_make_contract,1), round(candidate_cards[i].expected_score_dd,0))
            else:
                if self.models.use_biddingquality_in_eval:
                    candidate_cards = sorted(enumerate(candidate_cards), key=lambda x: ( round(x[1].insta_score, 3), round(5*x[1].p_make_contract, 1), int(x[1].expected_tricks_dd * 1900) / 1900, -x[0]), reverse=True)
                    candidate_cards = [card for _, card in candidate_cards]
                    candidate_cards2 = sorted(enumerate(candidate_cards), key=lambda x: (round(x[1].expected_score_dd, 0), round(x[1].insta_score, 3), int(x[1].expected_tricks_dd * 1090) / 1090, -x[0]), reverse=True)
                    candidate_cards2 = [card for _, card in candidate_cards2]
                    if candidate_cards[0].expected_score_dd < 0 and candidate_cards2[0].expected_score_dd:
                        candidate_cards = candidate_cards2
                    who = "DD"
                else:
                    if self.models.matchpoint:
                        candidate_cards = sorted(enumerate(candidate_cards), key=lambda x: (round(x[1].expected_score_dd, 0), round(5*x[1].p_make_contract, 1), round(x[1].insta_score, 3), -x[0]), reverse=True)
                        who = "MP-Make"
                        #print("Who", who)
                    else:
                        candidate_cards = sorted(enumerate(candidate_cards), key=lambda x: (round(5*x[1].p_make_contract, 1), round(x[1].insta_score, 3), int(x[1].expected_tricks_dd * 1009) / 1090, -x[0]), reverse=True)
                        who = "Make"
                        #print("Who", who)
                    candidate_cards = [card for _, card in candidate_cards]

        candidate_cards = self.prefer_losing_trick_now(trick_i, leader_i, current_trick, play_status, candidate_cards, card_dd)

        # Select the right card
        right_card, who = carding.select_right_card_for_play(candidate_cards, self.get_random_generator(), self.contract, self.models, self.hand_str, self.public_hand_str, self.player_i, tricks52, current_trick, missing_cards, play_status, who, claim_cards,  self.verbose)
        best_card_resp = CardResp(
            card=right_card,
            candidates=candidate_cards,
            samples=samples,
            shape=-1,
            hcp=-1, 
            quality=quality,
            who = who, 
            claim = -1 if not claim_cards else claim_tricks
        )

        return best_card_resp

    def prefer_losing_trick_now(self, trick_i, leader_i, current_trick, play_status, candidate_cards, card_dd):
        """Double-dummy tie-break for declarer on lead: lose the trick we must lose now.

        When the best cards tie double dummy and declarer cannot take all the remaining tricks,
        prefer the card that gives up the trick now, while declarer still holds the winners and
        the stoppers. Cashing winners first keeps the same double-dummy count but can leave a
        later decision to find (board 6, 3NT: with East's bare club ace and long hearts, cashing
        hearts needed a club exit at the right moment; driving out the ace at once did not).
        Ties are otherwise broken by the NN, which likes to cash winners.
        """
        start = getattr(self.models, "lose_trick_early_from_trick", 0)
        if start <= 0 or trick_i + 1 < start or play_status != "Lead" or self.player_i % 2 == 0:
            return candidate_cards
        ctx = getattr(self, "_dd_eval_ctx", None)
        if ctx is None or ctx["trick_i"] != trick_i or ctx["current_trick"] != list(current_trick) or len(ctx["pbn"]) > 20:
            return candidate_cards
        if len(candidate_cards) < 2:
            return candidate_cards

        def raw(c):
            e_tricks, e_score, e_make, _ = card_dd[c.card.code()]
            return e_tricks, e_score, e_make

        top = raw(candidate_cards[0])
        tied = [c for c in candidate_cards if all(abs(a - b) < 1e-6 for a, b in zip(raw(c), top))]
        if len(tied) < 2:
            return candidate_cards

        n = len(ctx["pbn"])
        if ctx["use_probability"]:
            weights = [float(p) for p in ctx["prob"][:n]]
        else:
            weights = [1.0 / n] * n
        remaining = 13 - trick_i

        def p_lose_now(card):
            card52 = card.card.code()
            total = 0.0
            for i, pbn in enumerate(ctx["pbn"]):
                # Only where a trick must be lost anyway
                if ctx["dd"][card52][i] >= remaining:
                    continue
                if self._opponents_win_trick(self._pbn_without(pbn, leader_i, card52), leader_i, [card52]):
                    total += weights[i]
            return total

        scores = [p_lose_now(c) for c in tied]
        best = max(range(len(tied)), key=lambda k: scores[k])
        if self.verbose:
            print("Lose trick now tie-break:", ", ".join(f"{c.card}={s:.2f}" for c, s in zip(tied, scores)))
        if scores[best] > scores[0] + 1e-6:
            chosen = tied[best]
            if self.verbose:
                print(f"Preferring {chosen.card} over {tied[0].card}: gives up the trick that must be lost now")
            candidate_cards = [chosen] + [c for c in candidate_cards if c is not chosen]
        return candidate_cards

    @staticmethod
    def _pbn_without(pbn, seat, card52):
        """The PBN deal (as built for DDS, seats in BEN order after 'N:') without card52 in seat."""
        hands = pbn[2:].split(" ")
        suits = hands[seat].split(".")
        suits[card52 // 13] = suits[card52 // 13].replace(Card.RANKS[card52 % 13], "", 1)
        hands[seat] = ".".join(suits)
        return "N:" + " ".join(hands)

    def _opponents_win_trick(self, pbn, leader_i, trick):
        """Whether the defenders win the current trick when every player plays a double-dummy
        best card, each side choosing among its best cards to win the trick itself."""
        if len(trick) == 4:
            led_suit = trick[0] // 13
            trump = self.strain_i - 1 if self.strain_i > 0 else -1
            def strength(c):
                if c // 13 == trump:
                    return 200 - c % 13
                if c // 13 == led_suit:
                    return 100 - c % 13
                return 0
            winner = (leader_i + max(range(4), key=lambda k: strength(trick[k]))) % 4
            return winner % 2 == 0
        seat = (leader_i + len(trick)) % 4
        solved = self.dds.solve(self.strain_i, leader_i, trick, [pbn], 3, purpose="loseearly")
        if not solved:
            return False
        best = max(v[0] for v in solved.values())
        options = [c for c, v in solved.items() if v[0] == best]
        outcomes = (self._opponents_win_trick(self._pbn_without(pbn, seat, c), leader_i, trick + [c]) for c in options)
        return any(outcomes) if seat % 2 == 0 else all(outcomes)

    def create_card(self, suit_adjust, card52, e_tricks, e_score, e_make, msg, adjust_card, insta_score):
        card = CandidateCard(
                    card=Card.from_code(card52),
                    insta_score=insta_score,
                    expected_tricks_dd=round(e_tricks + adjust_card,3),
                    p_make_contract=e_make,
                    **({
                        "expected_score_mp": round(e_score + 20 * suit_adjust[card52 // 13],0)
                    } if self.models.matchpoint and self.models.use_real_imp_or_mp else
                    {
                        "expected_score_imp": round(e_score + adjust_card,2)
                    } if not self.models.matchpoint and self.models.use_real_imp_or_mp else
                    {
                        "expected_score_dd": e_score + adjust_card
                    }),
                    msg= (f"{msg}|adjust={adjust_card}" if adjust_card != 0 else msg)
                )
            
        return card
