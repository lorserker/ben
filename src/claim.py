import time
import deck52
import random
import numpy as np
from collections.abc import Sequence
from itertools import combinations
from math import comb
from util import calculate_seed

def _position_rng(*position):
    """Random draws seeded by the position, so the same question always gets the same answer."""
    return random.Random(calculate_seed(repr(position)))

class Claimer:

    def __init__(self, verbose, ddsolver) -> None:
        self.verbose = verbose
        self.dd = ddsolver

    def claimcheck(self, strain_i, player_i, hands52, tricks52, claim_cards, shown_out_suits, missing_cards, current_trick, n_samples, tricks):
        # If any voids we will not manipulate the suit, as we can take finesses if needed
        # We remove any intermediate cards, so there is no finesse 
        hidden_cards = []
        used_cards =  [item for row in tricks52 for item in row] + current_trick

        for i in range(52):
            if i in used_cards:
                continue
            if i in current_trick:
                continue
            if hands52[0][i] == 1:
                continue
            if hands52[1][i] == 1:
                continue
            hidden_cards.append(i)
        used_cards.sort()
        index_for_dummy = 2
        if player_i == 0:
            index_for_dummy = 1
        if player_i == 2:
            index_for_dummy = 3
        # Hands are laid out relative to us (index 0); the sampled combination goes to
        # chosen_i, the rest to remaining_i. Map them to absolute seats to look up voids
        chosen_i, remaining_i = {2: (3, 1), 1: (3, 2), 3: (2, 1)}[index_for_dummy]
        chosen_voids = set(shown_out_suits[(player_i + chosen_i) % 4])
        remaining_voids = set(shown_out_suits[(player_i + remaining_i) % 4])
        n = 13 * 4  # Number of cards per hand
        hands = [np.zeros(n, dtype=np.int32) for _ in range(4)]
        for i in range(4):
            # all cards know for this suit, or an opponent has shown out so we know where the cards are
            if missing_cards[i] == 0 or i in chosen_voids or i in remaining_voids:
                for j in range(13):
                    card52 = i * 13 + j
                    # Do not transfer cards if played in current trick
                    if card52 in current_trick:
                        continue
                    hands[0][card52] = hands52[0][card52] 
                    hands[index_for_dummy][card52] = hands52[1][card52] 
                continue
            # if we have a card lower than a missing card we swap it with the lovest hidden card in that suit
            hidden_for_suit = [c for c in hidden_cards if c >= i * 13 and c < (i + 1) * 13]
            #print("suit", i, hidden_for_suit)

            for j in range(13):
                card52 = i * 13 + j
                # Do not transfer cards if played in current trick
                if card52 in current_trick:
                    continue
                if hands52[0][card52] == 1:
                    # Remember 0 = Ace
                    if len(hidden_for_suit) == 0 or card52 < hidden_for_suit[0]: 
                        hands[0][card52] = 1
                    else:
                        # Never swap to a higher card
                        if hidden_for_suit[-1] < card52:
                            hands[0][card52] = 1
                            continue
                        hands[0][hidden_for_suit[-1]] = 1
                        for k in range(len(hidden_cards)):
                            if hidden_cards[k] == hidden_for_suit[-1]:
                                hidden_cards[k] = card52
                                break  # Stop after the first replacement
                        hidden_for_suit = hidden_for_suit[:-1]

                if hands52[1][card52] == 1:
                    # Remember 0 = Ace
                    if len(hidden_for_suit) == 0 or card52 < hidden_for_suit[0]: 
                        hands[index_for_dummy][card52] = 1
                    else:
                        # Never swap to a higher card
                        if hidden_for_suit[-1] < card52:
                            hands[index_for_dummy][card52] = 1
                            continue
                        hands[index_for_dummy][hidden_for_suit[-1]] = 1
                        for k in range(len(hidden_cards)):
                            if hidden_cards[k] == hidden_for_suit[-1]:
                                hidden_cards[k] = card52
                                break  # Stop after the first replacement
                        hidden_for_suit = hidden_for_suit[:-1]

        if self.verbose:
            hands_pbn = ['N:' + ' '.join([deck52.deal_to_str(hand) for hand in hands])]
            print("Claimcheck for player", player_i, hands_pbn)
        
        hands[0] = deck52.deal_to_str(hands[0])
        hands[index_for_dummy] = deck52.deal_to_str(hands[index_for_dummy])

        # With 6 or less cards, we should probably just check all combinations instead of shuffle
        sampled_hands_pbn = []
        # Ensure the number of combinations is correct based on the number of hidden cards
        n_cards = len(hidden_cards) // 2

        # A suit an opponent has shown out of must be held by the other opponent
        forced_chosen = [c for c in hidden_cards if c // 13 in remaining_voids]
        forced_remaining = [c for c in hidden_cards if c // 13 in chosen_voids]
        free_cards = [c for c in hidden_cards if c not in forced_chosen and c not in forced_remaining]
        n_free = n_cards - len(forced_chosen)
        if n_free < 0 or n_free > len(free_cards):
            # The voids do not fit the hand sizes, so ignore them
            if self.verbose:
                print("Claimcheck: shown out suits do not fit the hidden cards, ignoring them", shown_out_suits)
            forced_chosen, free_cards, n_free = [], hidden_cards, n_cards

        card_combinations = _Combinations(free_cards, n_free)  # Get all possible splits

        # Ensure the number of requested samples doesn't exceed available combinations
        n_possible_samples = min(n_samples, len(card_combinations))

        # Select unique samples without replacement
        rng = _position_rng(strain_i, player_i, hands[0], hands[index_for_dummy], [int(c) for c in used_cards])
        unique_combinations = rng.sample(card_combinations, n_possible_samples)

        for combination in unique_combinations:

            # Create the hands based on the selected combination
            chosen_cards = forced_chosen + list(combination)
            remaining_cards = [card for card in hidden_cards if card not in chosen_cards]

            hands[chosen_i] = deck52.deal_to_str(_hand_from_cards(52, chosen_cards))
            hands[remaining_i] = deck52.deal_to_str(_hand_from_cards(52, remaining_cards))
            sampled_hands_pbn.append('N:' + ' '.join(hands))

        if self.verbose:
            print(f"Claimcheck samples ({len(sampled_hands_pbn)}):")
            for i, pbn in enumerate(sampled_hands_pbn):
                print(f"  Sample {i+1}: {pbn}")

        dd_solved = self.dd.solve(strain_i, (4 - len(current_trick)) % 4, current_trick, sampled_hands_pbn, 3, purpose="claimcheck")

        if self.verbose:
            print(f"DD solved results per card:")
            for card, tricks_list in dd_solved.items():
                card_str = deck52.decode_card(card)
                print(f"  {card_str}: {tricks_list} (min={min(tricks_list)}, max={max(tricks_list)}, all_equal={all(t == tricks_list[0] for t in tricks_list)})")

        # Check if any card in any sample can give MORE tricks than we're trying to claim
        # If so, we should NOT claim but continue playing to try for the higher number
        max_possible_tricks = max(max(values) for values in dd_solved.values()) if dd_solved else 0
        if max_possible_tricks > tricks:
            if self.verbose:
                print(f"Some samples show {max_possible_tricks} tricks possible, higher than claim of {tricks}. Should not claim.")
            # All cards are bad for claiming - we should continue playing
            bad_plays = claim_cards
        else:
            # Filter keys where all values in the list are equal
            equal_value_keys = {key: values[0] for key, values in dd_solved.items() if all(value == values[0] for value in values)}

            if equal_value_keys:
                # Find the maximum value among keys with all equal values
                max_value = max(equal_value_keys.values())
                if self.verbose:
                    print(f"Max value: {max_value}")
                if  max_value < tricks:
                    # None of the cards give same result for all combinations
                    # So we just ignore our claimcheck
                    if self.verbose:
                        print(f"No cards yield the needed tricks {tricks} best {max_value}")
                    bad_plays = claim_cards
                else:
                    # Collect keys that:
                    # - Either have all equal values but are NOT the max
                    # - Or have non-uniform values
                    non_max_keys = [
                        key
                        for key, values in dd_solved.items()
                        if (key in equal_value_keys and equal_value_keys[key] != max_value)
                        or (key not in equal_value_keys)
                    ]
                    bad_plays = [key for key in non_max_keys if key in claim_cards]
                    # This should probably be extended as we might have moved a card to be a pip
                    # and DDSolver is not aware of that, and only reports the first card from a sequence
                    # will create redundant cards, but that is OK
                    for card in claim_cards:
                        if card not in equal_value_keys:
                            bad_plays.append(card)
            else:
                # None of the cards give same result for all combinations
                # So we just ignore our claimcheck
                bad_plays = claim_cards


        if self.verbose:
            print(f"Play without sure claim: {bad_plays}")
        return bad_plays

    def claimapi(self, strain_i, player_i, hands52, n_samples, hidden_cards, current_trick):
        t_start = time.time()

        hands_pbn = ['N:' + ' '.join([deck52.deal_to_str(hand) for hand in hands52])]
        sampled_hands_pbn = []
        seen_hand_indexes = [player_i, 3 if player_i == 1 else 1]
        hidden_hand_indexes = [i for i in range(4) if i not in seen_hand_indexes]
        hidden_cards = list(np.nonzero(hidden_cards)[0])

        if self.verbose:
            print(f"Claimapi for player {player_i} {hands_pbn} {len(hidden_cards)} {hidden_cards} {current_trick} {n_samples}")

        hands = [None, None, None, None]
        hands[seen_hand_indexes[0]] = deck52.deal_to_str(hands52[seen_hand_indexes[0]])
        hands[seen_hand_indexes[1]] = deck52.deal_to_str(hands52[seen_hand_indexes[1]])

        # With an odd number of cards, we give the extra card to the player at our left
        if (player_i == 0 or player_i == 3):
            n_cards = len(hidden_cards) // 2
        else:
            n_cards = (len(hidden_cards) + 1) // 2
        if self.verbose:
            print(f"Claimapi: Cards for player RHO {n_cards} {hidden_hand_indexes} {seen_hand_indexes}")
        # The claim must hold whatever the hidden cards are, so check every split
        # when there are few enough, otherwise n_samples distinct random splits.
        rng = _position_rng(strain_i, player_i, [hands[i] for i in seen_hand_indexes], [int(c) for c in current_trick])
        for chosen in _hidden_splits(hidden_cards, n_cards, n_samples, rng):
            remaining = [card for card in hidden_cards if card not in chosen]
            hands[hidden_hand_indexes[1]] = deck52.deal_to_str(_hand_from_cards(52, list(chosen)))
            hands[hidden_hand_indexes[0]] = deck52.deal_to_str(_hand_from_cards(52, remaining))

            sampled_hands_pbn.append('N:' + ' '.join(hands))

        if self.verbose:
            print(f"Claimapi for player {player_i} {sampled_hands_pbn}")

        max_min_tricks = self._get_max_min_tricks(strain_i, player_i, sampled_hands_pbn, current_trick)
        
        
        if self.verbose:
            print(f'player {player_i} could claim {max_min_tricks} tricks.')
            print(f'claim check took {time.time() - t_start}')

        return max_min_tricks

    def claim(self, strain_i, player_i, hands52, n_samples):
        t_start = time.time()

        hands_pbn = ['N:' + ' '.join([deck52.deal_to_str(hand) for hand in hands52])]

        if self.verbose:
            print(f"Claiming for player {player_i} {hands_pbn}")
        sampled_hands_pbn = []
        seen_hand_indexes = [player_i, 3 if player_i == 1 else 1]
        hidden_hand_indexes = [i for i in range(4) if i not in seen_hand_indexes]
        hidden_cards = (
            list(np.nonzero(hands52[hidden_hand_indexes[0]])[0]) +
            list(np.nonzero(hands52[hidden_hand_indexes[1]])[0])
        )

        hands = [None, None, None, None]
        hands[seen_hand_indexes[0]] = deck52.deal_to_str(hands52[seen_hand_indexes[0]])
        hands[seen_hand_indexes[1]] = deck52.deal_to_str(hands52[seen_hand_indexes[1]])

        rng = _position_rng(strain_i, player_i, hands_pbn)
        for i in range(n_samples):
            rng.shuffle(hidden_cards)
            
            n_cards = len(hidden_cards) // 2
            hands[hidden_hand_indexes[0]] = deck52.deal_to_str(_hand_from_cards(52, hidden_cards[:n_cards]))
            hands[hidden_hand_indexes[1]] = deck52.deal_to_str(_hand_from_cards(52, hidden_cards[n_cards:]))

            sampled_hands_pbn.append('N:' + ' '.join(hands))

        if self.verbose:
            print(f"Claiming for player {player_i} {sampled_hands_pbn}")

        max_min_tricks = min(
            self._get_max_min_tricks(strain_i, player_i, hands_pbn, []),
            self._get_max_min_tricks(strain_i, player_i, sampled_hands_pbn, []),
        )
        
        if self.verbose:
            print(f'player {player_i} could claim {max_min_tricks} tricks.')
            print(f'claim check took {time.time() - t_start}')

        return max_min_tricks

    def _get_max_min_tricks(self, strain_i, player_i, hands_pbn, current_trick):
        dd_solved = self.dd.solve(strain_i, (player_i-len(current_trick)) % 4, current_trick, hands_pbn, 1, purpose="claimtricks")
        
        max_min_tricks = 0
        for _, dd_tricks in dd_solved.items():
            max_min_tricks = max(max_min_tricks, min(dd_tricks))
        
        return max_min_tricks


CLAIM_MAX_EXHAUSTIVE_SPLITS = 500

def _hidden_splits(hidden_cards, n_cards, n_samples, rng):
    """Ways to give n_cards of hidden_cards to one hidden hand: all of them when
    there are at most CLAIM_MAX_EXHAUSTIVE_SPLITS, else n_samples distinct ones."""
    if comb(len(hidden_cards), n_cards) <= max(CLAIM_MAX_EXHAUSTIVE_SPLITS, n_samples):
        return list(combinations(hidden_cards, n_cards))
    splits = set()
    while len(splits) < n_samples:
        splits.add(tuple(sorted(rng.sample(hidden_cards, n_cards))))
    return list(splits)

class _Combinations(Sequence):
    """list(combinations(items, r)) without building the list: random.sample only needs
    its length and the combinations at the indices it draws, and draws the same random
    numbers for this sequence as for the list."""

    def __init__(self, items, r):
        self.items = list(items)
        self.r = r
        self.n = comb(len(self.items), r)

    def __len__(self):
        return self.n

    def __iter__(self):
        return combinations(self.items, self.r)

    def __getitem__(self, j):
        if j < 0:
            j += self.n
        if not 0 <= j < self.n:
            raise IndexError("combination index out of range")
        # The j-th combination in itertools (lexicographic) order
        m = len(self.items)
        r = self.r
        result = []
        start = 0
        while r > 0:
            for i in range(start, m):
                with_i = comb(m - i - 1, r - 1)
                if j < with_i:
                    result.append(self.items[i])
                    start = i + 1
                    r -= 1
                    break
                j -= with_i
        return tuple(result)


def _hand_from_cards(n, cards):
    hand = np.zeros(n, dtype=np.int32)
    hand[cards] = 1
    return hand
