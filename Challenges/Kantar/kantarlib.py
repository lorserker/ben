"""Shared model for the Kantar tools: the deal, the play so far, legality, trick winners, equivalent
cards and double dummy (BEN's dds3, as the Bridge Master tools use it).

Cards are two characters, suit then rank: "SA", "HT", "C2". Seats are N E S W.
"""
import json, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get("KANTAR_DATA", os.path.join(HERE, "data"))
PROBLEMS = os.path.join(DATA, "problems.json")
ANNOTATIONS = os.path.join(DATA, "annotations")  # one JSON list per batch, merged by board
_PLAT = "win" if sys.platform.startswith("win") else "darwin" if sys.platform == "darwin" else "linux"


def _find_dds3():
    """DDS3_PATH, else BEN's bin/dds3-<platform> when this file sits in BEN's Challenges/Kantar,
    else the BEN checkout this tool was written beside."""
    if os.environ.get("DDS3_PATH"): return os.environ["DDS3_PATH"]
    for c in (os.path.join(HERE, "..", "..", "bin", f"dds3-{_PLAT}"), rf"D:\GitHub\ben\bin\dds3-{_PLAT}"):
        if os.path.isdir(c): return os.path.abspath(c)
    return ""


DDS3 = _find_dds3()

ORDER, SUITS, RANKS = "NESW", "SHDC", "AKQJT98765432"
CALL_RE = re.compile(r"^(P|X|XX|[1-7][SHDCN])$")


def nxt(seat, k=1): return ORDER[(ORDER.index(seat) + k) % 4]
def partner(seat): return nxt(seat, 2)


def hands_of(deal):
    """'N:AJT875.A4.764.A4 ...' -> {seat: set(cards)}"""
    first, hs = deal.split(":")
    out = {}
    for i, h in enumerate(hs.split()):
        out[nxt(first, i)] = {s + r for s, p in zip(SUITS, h.split(".")) for r in p}
    return out


def hand_str(cards):
    return ".".join("".join(r for r in RANKS if s + r in cards) for s in SUITS)


def deal_str(H, first="N"):
    return first + ":" + " ".join(hand_str(H[nxt(first, i)]) for i in range(4))


def load(path):
    return json.load(open(path, encoding="utf-8"))


def load_annotations():
    import glob
    out = {}
    for f in sorted(glob.glob(os.path.join(ANNOTATIONS, "*.json"))):
        try:
            batch = load(f)
        except ValueError as e:  # a file being written, or broken: say which, use the rest
            print(f"WARNING: {os.path.basename(f)} skipped, not valid JSON: {e}", file=sys.stderr)
            continue
        for a in batch: out[a["id"]] = a
    return sorted(out.values(), key=lambda a: (a["id"][0] == "D", a["id"]))


def contract_of(auction, dealer):
    """(level, strain, doubled, declarer) from a closed auction; None if passed out."""
    last, lastseat, dbl = None, None, ""
    seat = dealer
    first_bid = {}
    for c in auction:
        if c[0].isdigit():
            last, lastseat, dbl = c, seat, ""
            side = seat in "NS"
            first_bid.setdefault((side, c[1]), seat)
        elif c == "X": dbl = "X"
        elif c == "XX": dbl = "XX"
        seat = nxt(seat)
    if not last: return None
    side = lastseat in "NS"
    return int(last[0]), last[1], dbl, first_bid[(side, last[1])]


def winner(trick, trump):
    """trick = [(seat, card)...] of 4; trump = 'S'..'C' or None."""
    led = trick[0][1][0]
    def key(sc):
        s, r = sc[1][0], sc[1][1]
        return (2 if trump and s == trump else 1 if s == led else 0, -RANKS.index(r))
    return max(trick, key=key)[0]


class Replay:
    """Replays `played` from the opening lead. Raises ValueError on the first illegal card."""
    def __init__(self, deal, declarer, strain, played):
        self.H0 = hands_of(deal)
        self.H = {s: set(c) for s, c in self.H0.items()}
        self.declarer, self.trump = declarer, (None if strain == "N" else strain)
        self.dummy = partner(declarer)
        self.seat = nxt(declarer)
        self.trick, self.tricks, self.won = [], [], {"NS": 0, "EW": 0}
        self.played = []
        for c in played: self.play(c)

    def side(self, seat): return "NS" if seat in "NS" else "EW"

    def legal(self, seat=None):
        seat = seat or self.seat
        h = self.H[seat]
        if self.trick:
            led = self.trick[0][1][0]
            f = {c for c in h if c[0] == led}
            if f: return f
        return set(h)

    def play(self, c):
        c = c.upper().replace("10", "T")
        if c not in self.H[self.seat]:
            holder = [s for s in ORDER if c in self.H[s]]
            raise ValueError(f"card {len(self.played) + 1} {c}: {self.seat} to play but "
                             + (f"{holder[0]} holds it" if holder else "already played"))
        if c not in self.legal():
            raise ValueError(f"card {len(self.played) + 1} {c}: {self.seat} revokes (must follow {self.trick[0][1][0]})")
        self.H[self.seat].discard(c); self.played.append(c); self.trick.append((self.seat, c))
        if len(self.trick) == 4:
            w = winner(self.trick, self.trump)
            self.won[self.side(w)] += 1; self.tricks.append(self.trick); self.trick = []; self.seat = w
        else:
            self.seat = nxt(self.seat)

    def equivalents(self, card):
        """Cards in the same hand and suit with no outstanding card between them (incl. itself)."""
        seat = [s for s in ORDER if card in self.H[s]]
        if not seat: return {card}
        h = self.H[seat[0]]
        live = {c for s in ORDER for c in self.H[s]}
        suit = [r for r in RANKS if card[0] + r in live]
        i = suit.index(card[1])
        eq = {card}
        for step in (-1, 1):
            j = i + step
            while 0 <= j < len(suit) and card[0] + suit[j] in h:
                eq.add(card[0] + suit[j]); j += step
        return eq


def decision_points(a):
    """[(suffix, played, answer)]: the first decision, then each one in `more` (".2", ".3", ...)."""
    pts = [("", a["played"], a.get("answer", []))]
    for i, m in enumerate(a.get("more", [])):
        pts.append((f".{i + 2}", m["played"], m.get("answer", [])))
    return pts


_dds = None


def dds():
    global _dds
    if _dds is None:
        if DDS3 not in sys.path: sys.path.insert(0, DDS3)
        import dds3
        _dds = dds3
    return _dds


def dd_scores(r: Replay):
    """{card: tricks the side to move takes from here (incl. tricks still to come in this trick)}."""
    d = dds()
    pbn = deal_str(r.H)
    tr = 4 if r.trump is None else SUITS.index(r.trump)
    first = ORDER.index(r.trick[0][0]) if r.trick else ORDER.index(r.seat)
    ts = tuple([SUITS.index(c[0]) for _, c in r.trick] + [0] * (3 - len(r.trick)))
    rk = tuple([14 - RANKS.index(c[1]) for _, c in r.trick] + [0] * (3 - len(r.trick)))
    res = d.solve_board_pbn(pbn, trump=tr, first=first, current_trick_suit=ts, current_trick_rank=rk,
                            target=-1, solutions=3, mode=1)
    out = {}
    for i in range(res["cards"]):
        s = SUITS[res["suit"][i]]
        for b in [res["rank"][i]] + [b for b in range(2, 15) if res["equals"][i] & (1 << b)]:
            out[s + RANKS[14 - b]] = res["score"][i]
    return out


def dd_card(r: Replay):
    """Double dummy card for the seat to move: lowest of the best."""
    sc = dd_scores(r)
    best = max(sc.values())
    cands = [c for c, v in sc.items() if v == best and c in r.H[r.seat]]
    return min(cands, key=lambda c: (-RANKS.index(c[1]), c[0]))


def have_dds():
    try:
        dds(); return True
    except Exception:
        return False


# --- test positions: one per decision point ---------------------------------------------------
# {id, board, kind, title, deal, dealer, vul, scoring, auction, contract, hero, played, answer,
#  goal, need, first}; `first` = the problem's first decision point (the play-out starts there)

def load_test_repo():
    probs = {p["id"]: p for p in load(PROBLEMS)}
    out = []
    for a in load_annotations():
        if a.get("status") != "ok": continue
        p = probs[a["id"]]
        for suf, played, answer in decision_points(a):
            out.append({"id": a["id"] + suf, "board": p["board"], "kind": p["kind"], "title": p["title"],
                        "deal": p["deal"], "dealer": a["dealer"], "vul": a.get("vul", "None"),
                        "scoring": a.get("scoring", "IMP"), "auction": a["auction"], "contract": a["contract"],
                        "hero": a["hero"], "played": played, "answer": answer, "goal": a.get("goal", "make"),
                        "need": a["need"], "first": not suf,
                        "explanations": {int(k): v for k, v in (a.get("explanations") or {}).items()}})
    return out


def read_pbn_games(path):
    """[{tag: value, '_auction': [tokens], '_play': [lines]}] -- enough PBN for export.py's files."""
    games, g, section = [], None, None
    for line in open(path, encoding="utf-8-sig", errors="replace"):
        line = line.strip()
        if not line or line.startswith("%"):
            continue
        if line.startswith("{"):
            section = None; continue
        m = re.match(r'^\[(\w+) "(.*)"\]$', line)
        if m:
            k, v = m.groups()
            if k == "Event" or g is None:
                g = {"_auction": [], "_play": [], "_marks": {}, "_notes": {}}; games.append(g)
            if k == "Note":
                nm = re.match(r"^(\d+):(.*)$", v)
                if nm: g["_notes"][nm.group(1)] = nm.group(2)
                continue
            g[k] = v
            section = {"Auction": "_auction", "Play": "_play"}.get(k)
            continue
        if section == "_auction":
            for t in line.split():
                if t == "*" or t == "+": continue
                nm = re.match(r"^=(\d+)=$", t)
                if nm:
                    if g["_auction"]: g["_marks"][len(g["_auction"]) - 1] = nm.group(1)
                    continue
                g["_auction"].append(t)
        elif section == "_play":
            g["_play"].append(line)
    return games


def play_order(columns_from, lines, declarer, strain):
    """A PBN [Play] grid (columns from the opening leader, one line per trick) -> play order."""
    trump = None if strain == "N" else strain
    cols = [nxt(columns_from, i) for i in range(4)]
    order, seat = [], columns_from
    for line in lines:
        if line == "*": break
        cards = dict(zip(cols, line.split()))
        trick = []
        for i in range(4):
            s = nxt(seat, i)
            c = cards.get(s, "-")
            if c in ("-", "*"): break
            trick.append((s, c)); order.append(c)
        if len(trick) == 4: seat = winner(trick, trump)
    return order


def load_test_pbn(path):
    out = []
    for g in read_pbn_games(path):
        if not g.get("Answer") and not g.get("Hero"): continue  # a problem without a test position
        auction = [{"PASS": "P", "AP": "P", "D": "X", "R": "XX"}.get(t.upper(), t.upper()) for t in g["_auction"]]
        auction = [t[0] + "N" if len(t) == 3 and t[1:] == "NT" else t for t in auction]
        decl, strain = g["Declarer"], g["Contract"][1]
        played = play_order(g.get("Play", nxt(decl)), g["_play"], decl, strain) if g["_play"] else []
        point = g.get("DecisionPoint", "1")
        out.append({"id": g["KantarId"] + ("" if point == "1" else f".{point}"), "board": int(g.get("Board", 0)),
                    "kind": "play" if g["KantarId"].startswith("P") else "defense", "title": g.get("KantarTitle", ""),
                    "deal": g["Deal"], "dealer": g["Dealer"], "vul": g.get("Vulnerable", "None").replace("Both", "All"),
                    "scoring": g.get("Scoring", "IMP"), "auction": auction, "contract": g["Contract"],
                    "hero": g["Hero"], "played": played, "answer": g.get("Answer", "").split(),
                    "goal": g.get("Goal", "make"), "need": int(g["Need"]), "first": point == "1",
                    "explanations": {i: g["_notes"][n] for i, n in g["_marks"].items() if n in g["_notes"]}})
    return out
