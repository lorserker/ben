"""Bid explanations in the draft robot standard (Brill, "Bid explanations between robots").

One line per call:

    <ranges> :: <readable text>

- The ranges are for robots and describe the bidder's whole hand as its side has shown it so
  far: S=,H=,D=,C=,HCP=,Total= (always all six), then flags (WBF convention-card abbreviations:
  ART, TRF, F1, FG, BAL, ...) and the shared vocabulary (Stop_H=1, ...).
- The readable text is for people and says what this call adds. It is left out, with the ` :: `,
  when there is nothing to say.

Example: `S=0+,H=5+,D=0-6,C=0-6,HCP=0+,Total=0+,TRF,F1 :: Transfer`

The same text goes in `explanation` on /bid and /explain, and after `Infos.` / `Alert.` over a
Table Manager.
"""
import re

SEPARATOR = " :: "

# BBA's arrays are in the order C, D, H, S; the standard writes S, H, D, C
_BBA_SUITS = "CDHS"

# Words in BBA's meaning that name what a call does, as WBF flags. Only words that say it
# without doubt: a flag a reader trusts must not be a guess.
_MEANING_FLAGS = [
    # The transfer itself, not its completion or acceptance
    (re.compile(r"\btransfer(?!s? (completed|complete|accepted|accept))", re.I), "TRF"),
    (re.compile(r"\bsplinter", re.I), "SPL"),
    (re.compile(r"\bcue", re.I), "CUE"),
    (re.compile(r"\brelay", re.I), "(R)"),
    (re.compile(r"\bpuppet", re.I), "PUP"),
    (re.compile(r"\bnegative double", re.I), "NEG"),
    (re.compile(r"\bpenalty", re.I), "PEN"),
    (re.compile(r"\btake ?-?out", re.I), "T/O"),
    (re.compile(r"\binvit", re.I), "INV"),
    (re.compile(r"\bpreempt|\bpre-empt", re.I), "PRE"),
    (re.compile(r"\bsign ?-?off", re.I), "S/O"),
    (re.compile(r"\b(stayman|blackwood|gerber|asking|asks|king ask|queen ask)", re.I), "ASK"),
]
_BALANCED = re.compile(r"(?<![a-z-])balanced", re.I)  # not "unbalanced", "semi-balanced"

# BBA's answers to an ace or keycard ask: "A=0/5 or 3/5" (of five keycards), "A=1/4" or
# "A=2 out of 4" (of four aces), "A=2/5 or 5/5, Q(H)=1" (with or without the trump queen)
_ACE_ANSWER = re.compile(
    r"^A=(\d)(?:/| out of )([45])((?:\s+or\s+\d/[45])*)(?:,\s*Q\([CDHS]\)=([01]))?$", re.I)
_KING_ANSWER = re.compile(r"^K=(\d)$", re.I)


def ask_answer(text):
    """(readable text, plain items, either/or item) for BBA's answer to an ace, keycard or king ask:
    "A=2/5 or 5/5, Q(H)=1" is ("2 or 5 keycards and the trump queen", ["TQ=1"], "KC=2 OR KC=5").
    None for any other text, so a wording not known here is sent as BBA wrote it."""
    match = _KING_ANSWER.match(text or "")
    if match:
        # Text only: K= counts the whole hand, and BBA does not say if the trump king is included
        count = match.group(1)
        return ("No kings" if count == "0" else f"{count} king{'' if count == '1' else 's'}"), [], ""
    match = _ACE_ANSWER.match(text or "")
    if not match:
        return None
    first, of, others, queen = match.groups()
    key, noun = ("KC", "keycard") if of == "5" else ("A", "ace")
    counts = list(dict.fromkeys([first] + re.findall(r"(\d)/[45]", others)))
    readable_text = f"{' or '.join(counts)} {noun}{'' if counts == ['1'] else 's'}"
    if queen:
        readable_text += " and the trump queen" if queen == "1" else ", no trump queen"
    items = [f"{key}={n}" for n in counts]
    plain = [f"TQ={queen}"] if queen else []
    if len(items) == 1:
        return readable_text, items + plain, ""
    return readable_text, plain, " OR ".join(items)


def unknown_minor(text, min_lengths, max_lengths):
    """"C=5+ OR D=5+" for a Michaels cuebid that shows one major and a minor not named yet, or "".
    EPBot gives one range per suit, so it leaves the minor out until it is named. A Michaels call
    with two known suits (both majors, major and clubs) already has them in its ranges."""
    if not re.search(r"\bmichaels\b", text or "", re.I):
        return ""
    clubs, diamonds, hearts, spades = range(4)
    one_major = (min_lengths[hearts] >= 5) != (min_lengths[spades] >= 5)
    minor_open = all(min_lengths[m] < 5 <= max_lengths[m] for m in (clubs, diamonds))
    return "C=5+ OR D=5+" if one_major and minor_open else ""


FORCING_FLAGS = {"F", "F1", "F2NT"}
GAME_FORCING_FLAGS = {"FG", "GF"}


def suit_range(minimum, maximum):
    """A suit length as the standard writes it: 4, 5+, 2-5 or 0+."""
    if maximum >= 13:
        return f"{minimum}+"
    if minimum == maximum:
        return f"{minimum}"
    return f"{minimum}-{maximum}"


def points_range(minimum, maximum, no_limit):
    """HCP or Total; a maximum at or above no_limit means the call does not limit it."""
    minimum = max(0, minimum)
    if maximum is None or maximum >= no_limit:
        return f"{minimum}+"
    if maximum < minimum:
        maximum = minimum
    if minimum == maximum:
        return f"{minimum}"
    return f"{minimum}-{maximum}"


def readable(text):
    """BBA's meaning as a readable text: one line, no ` :: `, and no `: ` (that would mark a
    convention name)."""
    if not text:
        return ""
    text = " ".join(str(text).split())
    if text.lower() == "calculated bid":
        return "Natural"
    text = text.replace("::", ":").replace(": ", " - ")
    return text[0].upper() + text[1:]


def line(ranges, text=""):
    """The whole explanation: ranges, then ` :: ` and the readable text if there is one."""
    ranges = ",".join(item for item in ranges if item)
    return f"{ranges}{SEPARATOR}{text}" if text else ranges


def from_bba(meaning, min_lengths, max_lengths, features, alert, stoppers=None, call_id=None):
    """Build the standard line from what EPBot knows about a call.

    min_lengths/max_lengths/stoppers are EPBot's arrays (C, D, H, S); features its 512-value
    array: 402/403 HCP, 404/405 total points (42 = no limit), 410 balanced, 411 forcing up to
    the call with that id, 412 forcing, 443 game forcing. call_id is the explained call's id in
    bidding.BID2ID (the same as BBA's for contract bids), to tell "forcing to a higher call" from
    a call already at that level; it counts only for contract bids, as BEN always did."""
    ranges = []
    for suit in "SHDC":
        i = _BBA_SUITS.index(suit)
        ranges.append(f"{suit}={suit_range(min_lengths[i], max_lengths[i])}")
    ranges.append(f"HCP={points_range(features[402], features[403], 37)}")
    ranges.append(f"Total={points_range(features[404], features[405], 40)}")

    text = readable(meaning)
    flags = []
    if alert:
        flags.append("ART")
    for pattern, flag in _MEANING_FLAGS:
        if pattern.search(text) and flag not in flags:
            flags.append(flag)
    if "TRF" in flags and "ART" not in flags:
        flags.insert(0, "ART")
    if features[443]:
        flags.append("FG")
    elif features[412] or (features[411] and call_id is not None and call_id > 4 and features[411] > call_id):
        flags.append("F1")
    if features[410] or _BALANCED.search(text):
        flags.append("BAL")
    ranges.extend(flags)

    if stoppers is not None:
        for suit in "SHDC":
            if stoppers[_BBA_SUITS.index(suit)] > 0:
                ranges.append(f"Stop_{suit}=1")

    either_or = [unknown_minor(text, min_lengths, max_lengths)]
    answer = ask_answer(text)
    if answer:
        text, plain, counts = answer
        ranges.extend(plain)
        either_or.append(counts)
    elif text.lower() == "transfer completed":
        text = ""  # completing a transfer adds nothing: the ranges say it all

    # Either/or items go after the plain tokens, so a simple reader reads those first
    ranges.extend(either_or)

    return line(ranges, text)


def split(explanation):
    """(ranges, readable text) of an explanation. A text without ` :: ` that does not look like
    ranges (an older robot's free text) is all readable text."""
    if not explanation:
        return "", ""
    if SEPARATOR in explanation:
        ranges, text = explanation.split(SEPARATOR, 1)
        return ranges.strip(), text.strip()
    if re.match(r"^\s*[A-Za-z_]+=\(?\d", explanation):
        return explanation.strip().rstrip("."), ""
    return "", explanation.strip()


def flags(explanation):
    """The upper-case flags and tokens in the ranges of an explanation."""
    ranges, _ = split(explanation)
    return {item.strip().upper() for item in re.split(r",| OR |\(|\)", ranges) if item.strip()}


def is_forcing(explanation):
    """Forcing for (at least) one round, but not to game: F, F1 or F2NT, or an older text
    saying Forcing."""
    if not explanation:
        return False
    return bool(flags(explanation) & FORCING_FLAGS) or "Forcing" in split(explanation)[1]


def is_game_forcing(explanation):
    """Forcing to game: FG (or GF), or an older text with GF."""
    if not explanation:
        return False
    return bool(flags(explanation) & GAME_FORCING_FLAGS) or "GF" in split(explanation)[1]


_MARKER = re.compile(r"\b(alert|infos)\.\s*", re.I)


def from_table_manager(line_text):
    """(alert, explanation) of a Table Manager bid line: the text after `Alert.` or `Infos.`,
    in any case, with or without a space after the marker. (False, None) without a marker."""
    match = _MARKER.search(line_text)
    if not match:
        return False, None
    return match.group(1).lower() == "alert", line_text[match.end():].strip() or None
