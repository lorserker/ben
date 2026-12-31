"""How BEN scores a solver's double-dummy results as IMPs or matchpoints, without TensorFlow.

Shared by gameapi.py's card play (botcardplayer.CardPlayer.score_dd_solved, BotLead's cardbot lead)
and the slim cardbot server (cardbot_api.py), so cardbot's worlds are scored the same way in both.
"""
import numpy as np

import calculate
import deck52
from bidding import bidding
from objects import Card, CandidateCard


def score_dd_solved(dd_solved, probabilities_list, use_probability, *, contract, player_i, n_tricks_taken,
                    score_by_tricks_taken, matchpoint, use_real_imp_or_mp, dds, weighted_make=False, verbose=False):
    """Expected tricks, IMP/MP score and making chance per card from DD results.

    dd_solved maps each card to the tricks this side takes on every world, the worlds
    weighted by probabilities_list (summing to 1) when use_probability. player_i: 0 LHO, 1 dummy,
    2 RHO, 3 declarer; n_tricks_taken: tricks this side has won so far. weighted_make: weigh the
    making chance too, for engines whose worlds are far from equally likely.
    Returns ({card: (tricks, score, p_make, msg)}, (claim_cards, max_tricks)).
    """
    # if defending the target is another
    level = int(contract[0])
    if player_i % 2 == 1:
        tricks_needed = level + 6 - n_tricks_taken
    else:
        tricks_needed = 13 - (level + 6) - n_tricks_taken + 1

    if verbose:
        print(f"Tricks needed: {tricks_needed} (level={level}, n_tricks_taken={n_tricks_taken}, player_i={player_i})")
        print("Calculating tricks. Using probability {}".format(use_probability))
        dds.print_dd_results(dd_solved)
    if use_probability:
        card_tricks = dds.expected_tricks_dds_probability(dd_solved, probabilities_list)
    else:
        card_tricks = dds.expected_tricks_dds(dd_solved)
    if weighted_make and use_probability:
        probs = [float(p) for p in probabilities_list]
        making = {card: round(sum(p for p, x in zip(probs, values) if x >= tricks_needed), 3) for card, values in dd_solved.items()}
    else:
        making = dds.p_made_target(tricks_needed)(dd_solved)

    if verbose:
        print(f"Making probability (p_make with tricks_needed={tricks_needed}):")
        for card, prob in making.items():
            print(f"  {deck52.decode_card(card)}: {prob:.3f}")

    if use_real_imp_or_mp:
        if verbose:
            print(f"Probabilities: [{', '.join(f'{x:>6.2f}' for x in probabilities_list[:20])}{' ]' if len(probabilities_list) <= 20 else '...]'}")

        real_scores = calculate.calculate_score(dd_solved, n_tricks_taken, player_i, score_by_tricks_taken)
        if verbose:
            print("Real scores")
            print("\n".join(
                f"{Card.from_code(int(k))}: [{', '.join(f'{x:>5}' for x in v[:20])}{' ]' if len(v) <= 20 else '...'}"
                for k, v in real_scores.items()
            ))

        if use_probability:
            if matchpoint:
                card_ev = calculate.calculate_mp_score_probability(dd_solved, probabilities_list)
            else:
                card_ev = calculate.calculate_imp_score_probability(real_scores, probabilities_list)
        else:
            if matchpoint:
                card_ev = calculate.calculate_mp_score(real_scores)
            else:
                card_ev = calculate.calculate_imp_score(real_scores)

    else:
        if use_probability:
            if matchpoint:
                card_ev = calculate.get_card_ev_mp_probability(dd_solved, probabilities_list)
            else:
                card_ev = calculate.get_card_ev_probability(dd_solved, probabilities_list, n_tricks_taken, player_i, score_by_tricks_taken)
        else:
            if matchpoint:
                card_ev = calculate.get_card_ev_mp(dd_solved, n_tricks_taken, player_i)
            else:
                card_ev = calculate.get_card_ev(dd_solved, n_tricks_taken, player_i, score_by_tricks_taken)

    card_result = {}
    max_value = round(max(card_tricks.values()), 1)
    claim_cards = [k for k, v in card_tricks.items() if abs(v - max_value) <= 0.0001]
    for key in dd_solved.keys():
        card_result[key] = (card_tricks[key], card_ev[key], making[key], "")
        if verbose:
            print(f'{deck52.decode_card(key)} {card_tricks[key]:0.3f} {card_ev[key]:5.2f} {making[key]:0.2f}')

    return card_result, (claim_cards, max_value)


def opening_lead_suit_adjust(seat, hand_str, auction, contract, reward_lead_partner_suit, trump_lead_penalty):
    """BEN's lead preferences per suit (S, H, D, C): partner's suit up, trumps (and a bare trump
    honour) down, and against a slam no lead from Q or J without the next card."""
    suit_adjust = [0.0, 0.0, 0.0, 0.0]
    partnersuit = bidding.get_partner_suit(seat, auction)
    if partnersuit is not None and partnersuit < 4:
        suit_adjust[partnersuit] += reward_lead_partner_suit
    strain_i = bidding.get_strain_i(contract)
    if trump_lead_penalty and 0 < strain_i < 5:
        suit_adjust[strain_i - 1] -= trump_lead_penalty[0]
        trumps = hand_str.split('.')[strain_i - 1]
        if trumps == 'A':
            suit_adjust[strain_i - 1] -= trump_lead_penalty[1]
        elif trumps == 'K':
            suit_adjust[strain_i - 1] -= trump_lead_penalty[2]
        elif trumps == 'Q':
            suit_adjust[strain_i - 1] -= trump_lead_penalty[3]
    if int(contract[0]) >= 6:
        for i, suit in enumerate(hand_str.split('.')):
            if not suit:
                continue
            if suit[0] == 'Q' and 'J' not in suit:
                suit_adjust[i] -= 1.0
            elif suit[0] == 'J' and 'T' not in suit:
                suit_adjust[i] -= 0.5
    return suit_adjust


def score_cardbot_lead(ev, contract, vuln, matchpoint, suit_adjust):
    """Cardbot's solved opening-lead worlds (CardbotEngine.evaluate_lead / _evaluate) scored as IMPs
    or matchpoints. Returns the candidates, best first, and who ("Cardbot-IMP" / "Cardbot-MP")."""
    import scoring
    from cardbot.encoder import cb_card_to_ben

    if getattr(ev, 'move_scores', None) is not None:
        mp_scores = ev.move_scores if matchpoint else None
        imp_scores = None if matchpoint else ev.move_scores
    else:
        scores_by_trick = scoring.contract_scores_by_trick(contract, tuple(vuln))
        real_scores = calculate.calculate_score(ev.dd_solved, 0, 0, scores_by_trick)
        if matchpoint:
            mp_scores = calculate.calculate_mp_score_probability(real_scores, ev.weights)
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
        e_mp = None if mp_scores is None else float(mp_scores[c52]) + 10.0 * adj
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

    if matchpoint:
        candidate_cards.sort(key=lambda c: (c.expected_score_mp, round(c.insta_score, 3)), reverse=True)
        return candidate_cards, "Cardbot-MP"
    candidate_cards.sort(key=lambda c: (c.expected_score_imp, round(c.insta_score, 3)), reverse=True)
    return candidate_cards, "Cardbot-IMP"
