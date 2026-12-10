"""Request parsing shared by gameapi.py and cardbot_api.py: the Seat Robot API's ctx, vul, hand
and played parameters. Plain Python, so the slim card-play server (cardbot_api.py) can use it
without TensorFlow."""


class BadRequest(Exception):
    """A request the caller got wrong: answered 400 with this text as `error`."""


def create_auction(bids, dealer_i):
    # Convert various bid notations to standard format:
    # '--' or 'P' -> 'PASS', 'DB' or 'X' -> 'X', 'RD' or 'XX' -> 'XX'
    def normalize_bid(bid):
        b = bid.upper()
        if b == 'P' or b == '--':
            return 'PASS'
        if b == 'DB':
            return 'X'
        if b == 'RD':
            return 'XX'
        return b
    auction = [normalize_bid(bid) for bid in bids]
    auction = ['PAD_START'] * dealer_i + auction
    return auction

def parse_ctx_to_bids(ctx):
    """
    Parse the ctx (auction context) parameter into a list of bids.

    Accepts multiple formats:
    - New dash-separated: "P-1S-P-3N-P-4S-P-P-P" (single dashes between bids)
    - Old 2-char format: "P 1SP 3NP 4SP P P " or "--1N--3N------" (where -- = Pass)

    Returns a list of bid strings.
    """
    if not ctx:
        return []

    # Detect format: if contains '--' (double dash = Pass in old format), use 2-char chunking
    # New format uses single dashes to separate bids like "P-1N-P-3N"
    # Old format uses '--' for Pass: "--1N--3N--" means "Pass, 1N, Pass, 3N, Pass"

    if '--' in ctx:
        # Old format with '--' for Pass - use 2-char chunking
        ctx_clean = ctx.replace(' ', '')
        bids = [ctx_clean[i:i+2] for i in range(0, len(ctx_clean), 2)]
    elif '-' in ctx:
        # New dash-separated format: "P-1N-P-3N-P-P-P"
        bids = [b.strip() for b in ctx.split('-') if b.strip()]
    elif ' ' in ctx and len(ctx.split()) > 1:
        # Could be space-separated individual bids or the old format
        parts = ctx.split()
        # If parts look like individual bids (1-2 chars each), treat as space-separated
        if all(len(p) <= 2 for p in parts):
            bids = parts
        else:
            # Fall back to 2-char chunking
            ctx_clean = ctx.replace(' ', '')
            bids = [ctx_clean[i:i+2] for i in range(0, len(ctx_clean), 2)]
    else:
        # Concatenated format - split into 2-character chunks
        bids = [ctx[i:i+2] for i in range(0, len(ctx), 2)]

    return bids

def parse_vuln(v):
    """
    Parse vulnerability from absolute format to [vuln_ns, vuln_ew].

    Accepted formats:
    - None, - (empty): No one vulnerable
    - NS, N-S: North-South vulnerable
    - EW, E-W: East-West vulnerable
    - All, Both: Both sides vulnerable

    Returns: [vuln_ns, vuln_ew] where each is True/False
    """
    if v is None:
        v = ''
    v_upper = v.upper().strip()
    if v_upper not in ('', 'NONE', '-', 'NS', 'N-S', 'EW', 'E-W', 'BOTH', 'ALL'):
        # A value we do not know must not be played as "nobody vulnerable"
        raise ValueError(f"Unknown vul '{v}'. Use None, NS, EW or All")
    vuln_ns = v_upper in ['NS', 'N-S', 'BOTH', 'ALL']
    vuln_ew = v_upper in ['EW', 'E-W', 'BOTH', 'ALL']
    return [vuln_ns, vuln_ew]

def hand_problem(hand):
    # Why the text is not a hand of 13 cards, or None. Checked before the hand reaches the
    # bidder or the sampler: with EPBot switched off nothing else looks at it, a 12-card hand
    # was bid as if it were whole, and on /lead the sampler never finished dealing the other
    # three hands, which stopped the whole server.
    suits = hand.split('.')
    if len(suits) != 4:
        return f"{hand} should have 4 suits delimited by ."
    count = 0
    for suit, holding in zip("SHDC", suits):
        for rank in holding:
            if rank not in "AKQJT98765432":
                return f"{suit}{rank} is not a card"
            if holding.count(rank) > 1:
                return f"{suit}{rank} is there twice"
        count += len(holding)
    if count != 13:
        return f"{hand} has {count} cards, not 13"
    return None

def deal_problem(hand_str, dummy_str, cards):
    # Why the hand, dummy and played cards cannot be one deal, or None. Checked before
    # anything reaches DDS, which rejects a duplicated card with an error the caller
    # would only see as a failed solve.
    holder = {}
    for who, hand in (("hand", hand_str), ("dummy", dummy_str)):
        suits = hand.split('.')
        if len(suits) != 4:
            return f"{who} {hand} should have 4 suits"
        for suit, holding in zip("SHDC", suits):
            for rank in holding.upper():
                card = suit + rank
                if card in holder:
                    where = f"twice in {who}" if holder[card] == who else f"in both {holder[card]} and {who}"
                    return f"{card} is {where}"
                holder[card] = who
    upper = [card.upper() for card in cards]
    for card in set(upper):
        if upper.count(card) > 1:
            return f"{card} is played twice"
    return None


def parse_matchtype(args):
    """
    Read the scoring from the request: True for matchpoints, False for IMPs,
    None when the request does not say.

    `matchtype` is the Seat Robot API's name for it; `tournament` is the name
    BEN has always read and `scoring` is Lia's, and both are still accepted.
    When more than one is given, `matchtype` wins.

    Matchpoints: MP, matchpoint, matchpoints, pairs (case-insensitive).
    Anything else is IMPs.
    """
    value = args.get("matchtype") or args.get("tournament") or args.get("scoring")
    if not value:
        return None
    return value.strip().lower() in ['mp', 'matchpoint', 'matchpoints', 'pairs']
