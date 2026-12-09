import pprint
import time
import numpy as np
import tensorflow as tf

import binary
import deck52
import calculate
import scoring

from objects import Card, CardResp, CandidateCard
from bidding import bidding

import carding
from util import hand_to_str, expected_tricks_sd, p_defeat_contract, follow_suit, calculate_seed
from colorama import Fore, init
from nn.timing import ModelTimer

init()
class BotLead:

    def __init__(self, vuln, hand_str, models, sampler, seat, dealer, dds, verbose):
        self.vuln = vuln
        self.hand_str = hand_str
        self.handbidding = binary.parse_hand_f(models.n_cards_bidding)(hand_str)
        self.handplay = binary.parse_hand_f(models.n_cards_play)(hand_str)
        self.hand52 = binary.parse_hand_f(52)(hand_str)
        self.models = models
        self.seat = seat
        self.dealer = dealer
        self.sampler = sampler
        # Opening-lead output follows the card-play switch ([cardplay] verbose), not bidding
        self.verbose = verbose and getattr(models, "play_verbose", True)
        self.hash_integer  = calculate_seed(hand_str)
        if self.verbose:
            print(f"Setting seed (Sampling bidding info) from {hand_str}: {self.hash_integer}")
        self.dds = dds

    def get_random_generator(self):
        #print(f"{Fore.BLUE}Fetching random generator for lead {self.hash_integer}{Style.RESET_ALL}")
        return np.random.default_rng(self.hash_integer)

    def log_lead_model_input(self, x_ftrs, b_ftrs, contract):
        """Log the lead model input tensors in human-readable format for ONNX comparison."""
        # Card symbols for 32-card representation (8 cards per suit: A,K,Q,J,T,9,8,x)
        ranks = ['A', 'K', 'Q', 'J', 'T', '9', '8', 'x']
        suits = ['S', 'H', 'D', 'C']
        strain_names = ['NT', 'S', 'H', 'D', 'C']

        def decode_hand32(binary_hand):
            """Convert 32-bit binary hand to readable string."""
            result = []
            for suit_i, suit in enumerate(suits):
                cards = []
                for rank_i, rank in enumerate(ranks):
                    idx = suit_i * 8 + rank_i
                    if idx < len(binary_hand) and binary_hand[idx] > 0:
                        cards.append(rank * int(binary_hand[idx]))
                result.append(''.join(cards) if cards else '-')
            return '.'.join(result)

        x = x_ftrs[0] if len(x_ftrs.shape) > 1 else x_ftrs

        print(f"\n=== LEAD MODEL INPUT (contract: {contract}) ===")
        print(f"x_ftrs shape: {x_ftrs.shape}, b_ftrs shape: {b_ftrs.shape}")

        # x_ftrs structure (10 + n_cards_play features):
        # [0]: level
        # [1:6]: strain one-hot (NT, S, H, D, C)
        # [6]: doubled
        # [7]: redoubled
        # [8]: vuln_us
        # [9]: vuln_them
        # [10:]: hand (32 cards for n_cards_play=32)

        print(f"[0] Level: {int(x[0])}")

        strain_onehot = x[1:6]
        strain_idx = np.argmax(strain_onehot) if np.max(strain_onehot) > 0 else -1
        print(f"[1:6] Strain: {strain_onehot} -> {strain_names[strain_idx] if strain_idx >= 0 else 'Unknown'}")

        print(f"[6] Doubled: {int(x[6])}")
        print(f"[7] Redoubled: {int(x[7])}")
        print(f"[8] Vuln us: {int(x[8])}")
        print(f"[9] Vuln them: {int(x[9])}")

        hand = x[10:42] if len(x) >= 42 else x[10:]
        print(f"[10:42] Hand: {decode_hand32(hand)}")

        # b_ftrs structure (15 features from bidding info):
        # [0:3]: p_hcp predictions (3 values)
        # [3:15]: p_shp predictions (12 values = 4 suits x 3 opponents)
        b = b_ftrs[0] if len(b_ftrs.shape) > 1 else b_ftrs

        print(f"\n--- Bidding Info (b_ftrs) ---")
        print(f"[0:3] HCP predictions: {b[:3]}")
        print(f"[3:15] Shape predictions: {b[3:15]}")

        # Print raw values for debugging ONNX
        print(f"\n--- RAW x_ftrs ---")
        print(x)
        print(f"--- RAW b_ftrs ---")
        print(b)
        print("=" * 50)

    def _opening_lead_suit_adjust(self, auction, contract):
        suit_adjust = [0.0, 0.0, 0.0, 0.0]
        partnersuit = bidding.get_partner_suit(self.seat, auction)
        if partnersuit is not None and partnersuit < 4:
            suit_adjust[partnersuit] += self.models.reward_lead_partner_suit
        strain_i = bidding.get_strain_i(contract)
        if self.models.trump_lead_penalty and 0 < strain_i < 5:
            suit_adjust[strain_i - 1] -= self.models.trump_lead_penalty[0]
            trumps = self.hand_str.split('.')[strain_i - 1]
            if trumps == 'A':
                suit_adjust[strain_i - 1] -= self.models.trump_lead_penalty[1]
            elif trumps == 'K':
                suit_adjust[strain_i - 1] -= self.models.trump_lead_penalty[2]
            elif trumps == 'Q':
                suit_adjust[strain_i - 1] -= self.models.trump_lead_penalty[3]
        if int(contract[0]) >= 6:
            for i, suit in enumerate(self.hand_str.split('.')):
                if not suit:
                    continue
                if suit[0] == 'Q' and 'J' not in suit:
                    suit_adjust[i] -= 1.0
                elif suit[0] == 'J' and 'T' not in suit:
                    suit_adjust[i] -= 0.5
        return suit_adjust

    def _find_opening_lead_cardbot(self, auction):
        """Cardbot's solved opening-lead worlds scored by BEN for IMPs or matchpoints."""
        from cardbot.encoder import cb_card_to_ben
        with ModelTimer.time_call('cardbot'):
            ev = self.models.cardbot.evaluate_lead(self, auction)
        if ev.fallback is not None:
            return ev.fallback

        contract = bidding.get_contract(auction)
        scores_by_trick = scoring.contract_scores_by_trick(contract, tuple(self.vuln))
        suit_adjust = self._opening_lead_suit_adjust(auction, contract)
        real_scores = calculate.calculate_score(ev.dd_solved, 0, 0, scores_by_trick)
        if self.models.matchpoint:
            mp_scores = calculate.calculate_mp_score(real_scores, weights=ev.weights)
            imp_scores = None
        else:
            mp_scores = None
            imp_scores = calculate.calculate_imp_score(real_scores, weights=ev.weights)

        level = int(contract[0])
        tricks_needed_to_set = 13 - (level + 6) + 1
        wts = np.asarray(ev.weights, dtype=np.float64)
        fast_by_c52 = {cb_card_to_ben(cb_c): float(p) for cb_c, p in zip(ev.legal_cb, ev.fast_probs)}

        candidate_cards = []
        for c52, def_tricks in ev.dd_solved.items():
            dt = np.asarray(def_tricks, dtype=np.float64)
            e_decl_tricks = float(wts @ (13.0 - dt))
            p_defeat = float(wts[dt >= tricks_needed_to_set].sum())
            adj = suit_adjust[c52 // 13]
            e_mp = None if mp_scores is None else float(mp_scores[c52]) + 0.2 * adj
            e_imp = None if imp_scores is None else float(imp_scores[c52]) + adj
            candidate_cards.append(CandidateCard(
                card=Card.from_code(int(c52)),
                insta_score=fast_by_c52.get(int(c52), 0.0),
                expected_tricks_dd=e_decl_tricks,
                p_make_contract=1.0 - p_defeat,
                expected_score_mp=e_mp,
                expected_score_imp=e_imp,
                msg=f"Cardbot|suit adjust={adj}" if adj != 0 else "Cardbot",
            ))

        if self.models.matchpoint:
            candidate_cards.sort(key=lambda c: (c.expected_score_mp, -c.expected_tricks_dd, round(c.insta_score, 3)), reverse=True)
            who = "Cardbot-MP"
        else:
            candidate_cards.sort(key=lambda c: (c.expected_score_imp, round(c.insta_score, 3)), reverse=True)
            who = "Cardbot-IMP"

        # Cardbot picks the suit; BEN's lead conventions pick the card within it
        lead52 = candidate_cards[0].card.code()
        if getattr(self.models, 'cardbot_lead_carding', True):
            carded52 = carding.select_lead_card_in_suit(self.hand52, lead52, self.get_random_generator(), contract, self.models, self.verbose)
            if carded52 != lead52:
                who += "+carding"
            lead52 = carded52

        return CardResp(
            card=Card.from_code(int(lead52)),
            candidates=candidate_cards,
            samples=self.models.cardbot.review_samples(ev, getattr(self.models, "sample_hands_for_review", 20)),
            shape=-1,
            hcp=-1,
            quality=ev.quality,
            who=who,
            claim=-1,
        )

    def find_opening_lead(self, auction, aceking):
        if getattr(self.models, 'cardbot_use_lead', False):
            if getattr(self.models, 'cardbot_own_pick', False):
                return self.models.cardbot.find_opening_lead(self, auction, aceking)
            return self._find_opening_lead_cardbot(auction)
        # Validate input
        # We should check that auction match, that we are on lead
        t_start = time.time()
        lead_card_indexes, lead_softmax = self.get_opening_lead_candidates(auction)
        accepted_samples, sorted_bidding_score, tricks, p_hcp, p_shp, quality = self.simulate_outcomes_opening_lead(auction, lead_card_indexes, aceking)
        contract = bidding.get_contract(auction)
        scores_by_trick = scoring.contract_scores_by_trick(contract, tuple(self.vuln))

        candidate_cards = []
        expected_tricks_sd = None
        expected_tricks_dd = None
        expected_score_sd = None
        expected_score_dd = None
        expected_score_mp = None
        expected_score_imp = None

        # Consider adding reward to lead partner's suit
        # Consider penalty for leading from bad combionations (Singleton King, J9xx, etc)
        # https://kwbridge.com/leads.htm
        suit_adjust = [0,0,0,0]
        #print(self.seat, auction)
        partnersuit = bidding.get_partner_suit(self.seat, auction)
        if partnersuit != None and partnersuit < 4:
            suit_adjust[partnersuit] += self.models.reward_lead_partner_suit

        # penalty for leading trump with a singleton honor
        strain_i = bidding.get_strain_i(contract)
        if self.models.trump_lead_penalty:
            if strain_i > 0 and strain_i < 5:
                suit_adjust[strain_i - 1] -= self.models.trump_lead_penalty[0]
                trumps = self.hand_str.split('.')[strain_i - 1]
                if trumps == 'A' :   
                    suit_adjust[strain_i - 1] -= self.models.trump_lead_penalty[1]
                if trumps == 'K' :   
                    suit_adjust[strain_i - 1] -= self.models.trump_lead_penalty[2]
                if trumps == 'Q' :   
                    suit_adjust[strain_i - 1] -= self.models.trump_lead_penalty[3]

        level = int(contract[0])
        # Penalty for leading from Queen against slam
        # Double dummy is not good enough to handle this
        if level >= 6:
            suits = self.hand_str.split('.')
            for i, suit in enumerate(suits):
                if not suit:  # Skip empty suits
                    continue
        
                first_card = suit[0]  # Get the first card in the suit
        
                if first_card == 'Q':
                    if 'J' not in suit:
                        suit_adjust[i] -= 1
                if first_card == 'J':
                    if 'T' not in suit:
                        suit_adjust[i] -= 0.5
        # Adding reward for leading from a sequence


        if len(accepted_samples) > 0:
            if self.verbose:
                print("scores_by_trick", scores_by_trick)
            if self.models.use_real_imp_or_mp_opening_lead:
                dd_solved = {}
                for i, card_i in enumerate(lead_card_indexes):
                    dd_solved[card_i] = (13 - tricks[:,i,0]).astype(int).flatten().tolist()
                if self.verbose:
                    self.dds.print_dd_results(dd_solved, xcards=True)
                real_scores = calculate.calculate_score(dd_solved, 0, 0, scores_by_trick)
                if self.verbose:
                    print("Real scores")
                    print("\n".join(f"{Card.from_code(int(k), xcards=True)}: [{', '.join(f'{x:>5}' for x in v[:10])}..." for k, v in real_scores.items()))

                if self.models.matchpoint:
                    expected_score_mp_arr = calculate.calculate_mp_score(real_scores)
                else:
                    expected_score_imp_arr = calculate.calculate_imp_score(real_scores)

            for i, card_i in enumerate(lead_card_indexes):
                if self.models.use_real_imp_or_mp_opening_lead:
                    if self.models.matchpoint:
                        expected_score_mp = expected_score_mp_arr[card_i]
                    else:
                        expected_score_imp = round(expected_score_imp_arr[card_i],2)
                else:
                    assert(tricks[:,i,0].all() >= 0)
                    tricks_int = tricks[:,i,0].astype(int)
                    if self.models.double_dummy:
                        expected_tricks_dd=np.mean(tricks[:,i,0])
                        expected_score_dd = np.mean(scores_by_trick [tricks_int])
                    else:
                        expected_tricks_sd=np.mean(tricks[:,i,0])
                        expected_score_sd = np.mean(scores_by_trick [tricks_int])

                candidate_cards.append(CandidateCard(
                    card=Card.from_code(int(card_i), xcards=True),
                    insta_score=lead_softmax[0,card_i],
                    expected_tricks_sd=expected_tricks_sd,
                    expected_tricks_dd=expected_tricks_dd,
                    p_make_contract=np.mean(tricks[:,i,1]),
                    expected_score_sd = expected_score_sd if expected_score_sd is None else expected_score_sd + suit_adjust[int(card_i) // 8],
                    expected_score_dd = expected_score_dd if expected_score_dd is None else expected_score_dd + suit_adjust[int(card_i) // 8],
                    expected_score_mp = expected_score_mp if expected_score_mp is None else expected_score_mp + 10 * (suit_adjust[int(card_i) // 8]),
                    expected_score_imp = expected_score_imp if expected_score_imp is None else expected_score_imp + suit_adjust[int(card_i) // 8],
                    msg= f"suit adjust={suit_adjust[int(card_i) // 8]}" if suit_adjust[int(card_i) // 8] != 0 else ""
                ))

        else:
            # We do not have any samples, so we will just use the neural network        
            for i, card_i in enumerate(lead_card_indexes):
                candidate_cards.append(CandidateCard(
                    card=Card.from_code(int(card_i), xcards=True),
                    insta_score=lead_softmax[0,card_i],
                    expected_tricks_sd=expected_tricks_sd,
                    expected_tricks_dd=expected_tricks_dd,
                    p_make_contract=-1,
                    expected_score_sd = expected_score_sd,
                    expected_score_dd = expected_score_dd,
                    expected_score_mp = expected_score_mp,
                    expected_score_imp = expected_score_imp,
                    msg = ""
                ))

        candidate_cards = sorted(candidate_cards, key=lambda c: c.insta_score, reverse=True)

        # We will always take the card suggested by the neural network if it is above the threshold
        if candidate_cards[0].insta_score > self.models.lead_accept_nn:
            opening_lead = candidate_cards[0].card.code() 
            who = "NN - best"
        else:
            # If our sampling of the hands from the aution is bad.
            # We should probably try to find better samples, but for now, we just trust the neural network

            if (self.models.use_biddingquality_in_eval and  quality < 0):
                opening_lead = candidate_cards[0].card.code() 
                who = "NN - bad quality samples"
            else:
                # Now we will select the card to play
                # We have 3 factors, and they could all be right, so we remove most of the decimals
                # expected_tricks_sd is for declarer
                if self.models.use_real_imp_or_mp_opening_lead:
                    if self.models.matchpoint:
                        candidate_cards = sorted(candidate_cards, key=lambda c: (c.expected_score_mp, round(c.insta_score, 2)), reverse=True)
                        who = "Simulation (MP)"
                    else:
                        candidate_cards = sorted(candidate_cards, key=lambda c: (c.expected_score_imp, round(c.insta_score, 2)), reverse=True)
                        who = "Simulation (IMP)"
                else:
                    if self.models.double_dummy:                    
                        if self.models.matchpoint:
                            candidate_cards = sorted(candidate_cards, key=lambda c: (-round(c.expected_tricks_dd, 1), round(c.insta_score, 2)), reverse=True)
                            who = "Simulation (Tricks DD)"
                        else:
                            candidate_cards = sorted(candidate_cards, key=lambda c: (round(5*c.p_make_contract, 1), -round(c.expected_tricks_dd, 1), round(c.insta_score, 2)), reverse=True)
                            who = "Simulation (make/set DD)"
                    else:
                        if self.models.matchpoint:
                            candidate_cards = sorted(candidate_cards, key=lambda c: (-round(c.expected_tricks_sd, 1), round(c.insta_score, 2)), reverse=True)
                            who = "Simulation (Tricks SD)"
                        else:
                            candidate_cards = sorted(candidate_cards, key=lambda c: (round(5*c.p_make_contract, 1), -round(c.expected_tricks_sd, 1), round(c.insta_score, 2)), reverse=True)
                            who = "Simulation (make/set SD)"
                opening_lead = candidate_cards[0].card.code()

        if self.verbose:
            print(f"Samples quality: {quality:.3f}")
            for card in candidate_cards:
                print(card)
        if opening_lead % 8 > 5:
            contract = bidding.get_contract(auction)
            # Implement human carding here
            opening_lead52 = carding.select_right_card(self.hand52, opening_lead, self.get_random_generator(), contract, self.models, self.verbose)
        else:
            opening_lead52 = deck52.card32to52(opening_lead)

        samples1 = []
        samples2 = []
        samples = []
        if self.verbose:
            print(f"Accepted samples for opening lead: {accepted_samples.shape[0]}")
        if accepted_samples.shape[0] == 0:
            # Consider asking BBA for sample
            print("Accepted samples for opening lead: 0")
        for i in range(accepted_samples.shape[0]):
            # Extract scores for the current sample index i
            if self.models.use_real_imp_or_mp_opening_lead:
                k_values = {k: v[i] for k, v in real_scores.items()}

                # Check if all values in k_values are the same
                if len(set(k_values.values())) == 1:
                    k_str = ""  # All values are identical, so print an empty string
                    samples1.append('%s %s %s %s - %.5f | %s' % (
                        hand_to_str(self.handplay),
                        hand_to_str(accepted_samples[i,0,:], self.models.n_cards_bidding),
                        hand_to_str(accepted_samples[i,1,:], self.models.n_cards_bidding),
                        hand_to_str(accepted_samples[i,2,:], self.models.n_cards_bidding),
                        sorted_bidding_score[i],
                        k_str  # Include formatted key-value scores
                    ))
                else:
                    k_str = " ".join(f"{Card.from_code(int(k), xcards=True)}:{score}" for k, score in k_values.items())  # Format normally
                    samples2.append('%s %s %s %s - %.5f | %s' % (
                        hand_to_str(self.handplay),
                        hand_to_str(accepted_samples[i,0,:], self.models.n_cards_bidding),
                        hand_to_str(accepted_samples[i,1,:], self.models.n_cards_bidding),
                        hand_to_str(accepted_samples[i,2,:], self.models.n_cards_bidding),
                        sorted_bidding_score[i],
                        k_str  # Include formatted key-value scores
                    ))
                samples = (samples2 + samples1)[:self.models.sample_hands_for_review]
            else:
                for i in range(min(self.models.sample_hands_for_review, accepted_samples.shape[0])):
                    samples.append('%s %s %s %s %.5f' % (
                        hand_to_str(self.handplay),
                        hand_to_str(accepted_samples[i,0,:], self.models.n_cards_bidding),
                        hand_to_str(accepted_samples[i,1,:], self.models.n_cards_bidding),
                        hand_to_str(accepted_samples[i,2,:], self.models.n_cards_bidding),
                        sorted_bidding_score[i]
                    ))


        card_resp = CardResp(
            card=Card.from_code(opening_lead52),
            candidates=candidate_cards,
            samples=samples, 
            shape=p_shp,
            hcp=p_hcp,
            quality=quality,
            who=who,
            claim = -1
        )
        if self.verbose:
            print(' Opening lead found in {0:0.1f} seconds.'.format(time.time() - t_start))
            print(f"{Fore.LIGHTCYAN_EX}")
            pprint.pprint(card_resp.to_dict(), width=200)
            print(f"{Fore.RESET}")
        return card_resp

    def get_opening_lead_candidates(self, auction):
        x_ftrs, b_ftrs = binary.get_auction_binary_for_lead(auction, self.handbidding, self.handplay, self.vuln, self.dealer, self.models)
        contract = bidding.get_contract(auction)

        if self.verbose:
            self.log_lead_model_input(x_ftrs, b_ftrs, contract)

        t_lead_start = time.time()
        if contract[1] == "N":
            lead_softmax = self.models.lead_nt_model.pred_fun(x_ftrs, b_ftrs)
        else:
            lead_softmax = self.models.lead_suit_model.pred_fun(x_ftrs, b_ftrs)
        if self.verbose:
            print(f"Lead model inference: {(time.time() - t_lead_start)*1000:.2f} ms")

        # We remove all cards suggested by NN not in hand, and rescale the softmax
        lead_softmax = follow_suit(lead_softmax, self.handplay, np.array([[0, 0, 0, 0]]))

        candidates = []
        # Make a copy of the lead_softmax array
        lead_softmax_copy = np.copy(lead_softmax)

        if self.verbose:
            print("Finding leads from neural network")
        while True:
            c = np.argmax(lead_softmax_copy[0])
            score = lead_softmax_copy[0][c]
            # Always take minimum the number from configuration
            if score < self.models.lead_threshold and len(candidates) >= self.models.min_opening_leads:
                break
            if self.verbose:
                print(f"{Card.from_code(int(c), xcards=True)} {score:.3f}")
            candidates.append(c)
            lead_softmax_copy[0][c] = 0
        
        # Due to error in Keras (Using different versin, that the one used for training) we might get cards not in hand 
        # So we should probably check, and exit if we have a version conflict

        return candidates, lead_softmax

    def simulate_outcomes_opening_lead(self, auction, lead_card_indexes, aceking):
        t_start = time.time()
        contract = bidding.get_contract(auction)

        decl_i = bidding.get_decl_i(contract)
        lead_index = (decl_i + 1) % 4
        
        # Reset randomizer
        self.rng = self.get_random_generator()

        accepted_samples, sorted_scores, p_hcp, p_shp, quality, samplings = self.sampler.generate_samples_iterative(auction, lead_index, self.sampler.sample_boards_for_auction_opening_lead, self.sampler.sample_hands_opening_lead, self.rng, self.hand_str, self.vuln, self.models, [], aceking)

        if self.verbose:
            print(f"Generated samples: {accepted_samples.shape[0]} in {samplings} samples. Quality {quality:.2f}")
            print(f'Now simulate on {min(accepted_samples.shape[0], self.sampler.sample_hands_opening_lead)} deals to find opening lead')
                

        # We have more samples than we want to calculate on
        # They are sorted according to the bidding trust, but above our threshold, so we pick based on scores
        if accepted_samples.shape[0] > self.sampler.sample_hands_opening_lead:
            # Normalize the scores to create a probability distribution
            scores = sorted_scores[:accepted_samples.shape[0]]
            probabilities = np.array(scores) / np.sum(scores)
            
            # Select indices based on the probability distribution
            selected_indices = self.get_random_generator().choice(
                accepted_samples.shape[0], 
                size=self.sampler.sample_hands_opening_lead, 
                replace=False, 
                p=probabilities
            )
            
            accepted_samples = accepted_samples[selected_indices, :, :]
            sorted_scores = sorted_scores[selected_indices]
    
        # We return tricks and the conversion to MP or IMP is done at a higher level
        n_accepted = accepted_samples.shape[0]
        if n_accepted == 0:
            tricks = np.zeros((0, len(lead_card_indexes), 2))
        elif self.models.double_dummy:
            tricks = self.double_dummy_estimates(lead_card_indexes, contract, accepted_samples)
        else:
            tricks = self.single_dummy_estimates(lead_card_indexes, contract, accepted_samples)
        
        if self.verbose:
            print(f'simulate_outcomes_opening_lead took {(time.time() - t_start):0.4f}')

        return accepted_samples, sorted_scores, tricks, p_hcp, p_shp, quality

    def double_dummy_estimates(self, lead_card_indexes, contract, accepted_samples):
        #print("double_dummy_estimates",lead_card_indexes)
        n_accepted = accepted_samples.shape[0]
        tricks = np.zeros((n_accepted, len(lead_card_indexes), 2))
        strain_i = bidding.get_strain_i(contract)
        # When defending the target is another
        level = int(contract[0])
        tricks_needed = 13 - (level + 6) + 1

        t_start = time.time()
        for j, lead_card_i in enumerate(lead_card_indexes):
            # Subtract the opening lead from the hand
            lead_hand = self.hand52[0]
            # So now we need to figure out what the lead was if a pip
            if lead_card_i % 8 == 7:
                # it's a pip ~> choose a random one
                pips_mask = np.array([0,0,0,0,0,0,0,1,1,1,1,1,1])
                lefty_led_pips = self.hand52.reshape((4, 13))[lead_card_i // 8] * pips_mask
                # Perhaps use human carding, but it is only for estimation
                opening_lead52 = int((lead_card_i // 8) * 13 + self.get_random_generator().choice(np.nonzero(lefty_led_pips)[0]))
            else:
                opening_lead52 = deck52.card32to52(lead_card_i)
            # Create PBN for hand
            hand_str = ""
            for k in (range(4)):
                for l in (range(13)):
                    if lead_hand[k*13 + l] == 1 and opening_lead52 != k*13 + l:
                        hand_str += 'AKQJT98765432'[l]
                if (k != 3): 
                    hand_str += '.'
            if self.verbose:
                print(f"Opening lead being examined: {Card.from_code(opening_lead52)} {n_accepted} samples. " , end="")
            t_start = time.time()
            hands_pbn = []
            for i in range(n_accepted):
                sample_pbn = 'N:' + hand_str + ' ' + ' '.join(deck52.handxxto52str(hand,self.models.n_cards_bidding) for hand in accepted_samples[i])
                hands_pbn.append(deck52.convert_cards(sample_pbn,opening_lead52, hand_str, self.get_random_generator(),self.models.n_cards_bidding))
                # lead is relative to the order in the PBN-file, so West is 0 here
            onlead = 0
                
            dd_solved = self.dds.solve(strain_i, onlead, [opening_lead52], hands_pbn, 1, purpose="lead")

            # Convert to plain Python list to avoid numpy scalar overhead in loop
            dd_max = dd_solved["max"][:n_accepted].tolist() if hasattr(dd_solved["max"], 'tolist') else list(dd_solved["max"][:n_accepted])
            for i in range(n_accepted):
                tricks[i, j, 0] = dd_max[i]
                tricks[i, j, 1] = 1 if (13 - dd_max[i]) >= tricks_needed else 0

            if self.verbose:
                print(f'dds took: {(time.time() - t_start):0.4f}')
        return tricks

    def single_dummy_estimates(self, lead_card_indexes, contract, accepted_samples):
        t_start = time.time()
        n_accepted = accepted_samples.shape[0]
        X_sd = np.zeros((n_accepted, 32 + 5 + 4*32))

        strain_i = bidding.get_strain_i(contract)

        # The single dummy model takes 32-card hands (like the play models); the
        # samples are in the bidding encoding, which is 24 cards from model version 3.
        if self.models.n_cards_bidding != 32:
            accepted_samples = binary.convert_hands(accepted_samples, self.models.n_cards_bidding, 32)

        X_sd[:,32 + strain_i] = 1
        # lefty (That is us)
        X_sd[:,(32 + 5 + 0*32):(32 + 5 + 1*32)] = binary.parse_hand_f(32)(self.hand_str).reshape(32)
        # dummy
        X_sd[:,(32 + 5 + 1*32):(32 + 5 + 2*32)] = accepted_samples[:,0,:].reshape((n_accepted, 32))
        # righty
        X_sd[:,(32 + 5 + 2*32):(32 + 5 + 3*32)] = accepted_samples[:,1,:].reshape((n_accepted, 32))
        # declarer
        X_sd[:,(32 + 5 + 3*32):] = accepted_samples[:,2,:].reshape((n_accepted, 32))

        tricks = np.zeros((n_accepted, len(lead_card_indexes), 2))

        for j, lead_card_i in enumerate(lead_card_indexes):
            X_sd[:, :32] = 0
            X_sd[:, lead_card_i] = 1

            tricks_softmax = self.models.sd_model.pred_fun(X_sd)
            # Get the indices of the top three probabilities
            probabilities = tricks_softmax.flatten()
            top_indices = np.argsort(tricks_softmax.flatten())[-3:]

            # Get the top three probabilities
            top_probs = probabilities[top_indices]

            # Normalize the top probabilities to sum up to 1.0 (or 100%)
            normalized_probs = top_probs / np.sum(top_probs)

            # Reconstruct the array with updated probabilities
            result_array = np.zeros_like(probabilities)
            result_array[top_indices] = normalized_probs

            # Reshape the result to match the original shape
            result_array = result_array.reshape((1, -1))

            tricks[:, j, 0:1] = expected_tricks_sd(result_array)
            tricks[:, j, 1:2] = p_defeat_contract(contract, result_array)
        if self.verbose:
            print(f'single dummy estimates took {(time.time() - t_start):0.4f}')
        return tricks

