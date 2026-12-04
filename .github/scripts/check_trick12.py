"""Trick-12 regression check for the play API (gameapi.py /play).

Daily IMP 2026-10-10 board 2 (aalborgdata.dk dailies): BEN declares 3S and dummy is left with the last club
(C8) and the D9 at trick 12. Every card is known, and the club wins an overtrick on every layout. In 0.8.8.7
the Linux build's PIMC scored this fully determined ending impossibly (C8 0.33 1.17 0.17). With poor samples,
PIMC is weighted 50% against BEN's own double-dummy result, so BEN led D9 and threw the overtrick away. The
Windows build of the same version was exact, which is why this runs against the Linux container.

Passes when BEN plays C8 and, for each candidate, the PIMC figures in `msg` equal the BEN DD figures. A `msg`
without both blocks (a format change) is judged on the card alone, so a new format cannot fail it by itself.

With --card-only the figures are printed but only the card is judged. The workflow uses it on runners with fewer
than 8 cores: BGA hands out DDS thread indices 0-7 from a fixed pool, DDS rejects indices >= the core count, and
those solves are scored as 0 tricks, so PIMC's figures are wrong there whatever BEN does (a BGA bug, to be fixed).

Usage: python3 check_trick12.py [--card-only] [base-url]    (default http://localhost:8085). Exit 0 = pass, 1 = fail.
"""
import json
import sys
import urllib.parse
import urllib.request

PARAMS = {
    "user": "smoketest",
    "hand": "K9865.53.K32.Q97",
    "dummy": "AQT4.Q.A94.85432",
    "dealer": "E",
    "seat": "S",
    "ctx": "------1C1H1S2C2S3H3S------",
    "vul": "NS",
    "board": "2",
    "tournament": "IMP",
    "details": "true",
    "played": "HAHQH4H3S3SAS2S5S4SJSKS7H5H2STH6C5CAC7CTHKS6H8C2C9CKC3C6HTSQH7S8D4D5DKD8CQD6C4CJD3DJDAD7",
}
EXPECTED_CARD = "C8"


def pimc_and_dd(msg):
    """The PIMC and BEN DD figure blocks of a candidate's msg, or None when the msg does not hold both."""
    parts = [p.strip() for p in msg.split("|")]
    dd = next((i for i, p in enumerate(parts) if p.startswith("BEN DD")), -1)
    if dd < 1 or dd + 1 >= len(parts) or not any(p.startswith("PIMC") for p in parts[:dd]):
        return None
    return parts[dd - 1], parts[dd + 1]


def main():
    args = sys.argv[1:]
    card_only = "--card-only" in args
    args = [a for a in args if a != "--card-only"]
    base = (args[0] if args else "http://localhost:8085").rstrip("/")
    url = f"{base}/play?{urllib.parse.urlencode(PARAMS)}"
    with urllib.request.urlopen(url, timeout=120) as response:
        answer = json.load(response)

    ok = answer.get("card") == EXPECTED_CARD
    print(f"trick-12: played {answer.get('card')} (expected {EXPECTED_CARD})")
    for candidate in answer.get("candidates", []):
        figures = pimc_and_dd(str(candidate.get("msg", "")))
        if figures is None:
            print(f"  {candidate.get('card')}: no PIMC/BEN DD figures in msg, card only")
            continue
        pimc, dd = figures
        same = pimc == dd
        if not card_only:
            ok = ok and same
        print(f"  {candidate.get('card')}: PIMC {pimc} {'==' if same else '<>'} BEN DD {dd}")
    if card_only:
        print("trick-12: --card-only, PIMC figures not judged")
    print("trick-12: " + ("passes" if ok else "FAILS"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
