"""Whole-board check for a play-only server (cardbot_api.py in Dockerfile.cardbot).

Plays one fixed board to the end by asking the server for every card: /lead for the opening lead, then
/play for each seat in turn, declarer for dummy's cards. Passes when every answer is a card the hand
holds, follows suit when it can, and the /play after the last card answers boardOver. It checks only
that the server can play a board through, not how well it plays.

Usage: python3 check_board_play.py [base-url]    (default http://localhost:8085). Exit 0 = pass, 1 = fail.
"""
import json
import sys
import urllib.parse
import urllib.request

RANKS = "AKQJT98765432"
NESW = "NESW"
# Dealer N, 1NT - 3NT by North; the example deal of Brill's docs/SeatRobotApi.md
HANDS = ["AKQ5.KJ4.A73.K82", "T986.Q73.J54.QJ3", "J74.A986.KQ2.T75", "32.T52.T986.A964"]
CTX = "1N-P-3N-P-P-P"
DECLARER, DUMMY, TRUMP = 0, 2, None


def ask(base, path, **params):
    params.update(user="smoketest", dealer="N", vul="None", ctx=CTX)
    url = base + path + "?" + urllib.parse.urlencode(params)
    with urllib.request.urlopen(url, timeout=120) as response:
        return json.loads(response.read())


def cards_of(hand):
    return [suit + rank for suit, holding in zip("SHDC", hand.split(".")) for rank in holding]


def trick_winner(trick):
    best = 0
    for i, card in enumerate(trick):
        top = trick[best]
        if (card[0] == top[0] and RANKS.index(card[1]) < RANKS.index(top[1])) or (card[0] == TRUMP and top[0] != TRUMP):
            best = i
    return best


def main(base):
    held = [cards_of(h) for h in HANDS]
    played = []
    leader = (DECLARER + 1) % 4
    for trick_no in range(1, 14):
        trick = []
        for k in range(4):
            seat = (leader + k) % 4
            if not played:
                answer = ask(base, "/lead", hand=HANDS[seat], seat=NESW[seat])
            else:
                asker = DECLARER if seat == DUMMY else seat
                answer = ask(base, "/play", hand=HANDS[asker], dummy=HANDS[DUMMY], seat=NESW[asker], played="".join(played))
            card = answer.get("card")
            if card not in held[seat]:
                print(f"FAIL trick {trick_no}: {NESW[seat]} was answered {answer}, not a card the hand holds")
                return 1
            if trick and card[0] != trick[0][0] and any(c[0] == trick[0][0] for c in held[seat]):
                print(f"FAIL trick {trick_no}: {NESW[seat]} played {card} holding {trick[0][0]}")
                return 1
            held[seat].remove(card)
            trick.append(card)
            played.append(card)
        leader = (leader + trick_winner(trick)) % 4
        print(f"trick {trick_no:2}: {' '.join(trick)}")
    answer = ask(base, "/play", hand=HANDS[DECLARER], dummy=HANDS[DUMMY], seat=NESW[DECLARER], played="".join(played))
    if not answer.get("boardOver"):
        print(f"FAIL: the /play after the last card answered {answer}, not boardOver")
        return 1
    print("PASS: 52 legal cards and boardOver")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8085"))
