"""kantar.py --url <seat-api-server> [--pbn kantar.pbn] [--playout] [--kind play|defense] [--out r.json] [id ...]

Test a card-play engine on Eddie Kantar's "Test Your Play" (P1-P100) and "Test Your Defense"
(D1-D100) problems through the Seat Robot API: it asks the server's GET /play (GET /lead for an
opening-lead problem) for the card at Kantar's decision point.

The test positions come from the repo's annotations (data/annotations/), or with --pbn from the
published PBN alone: one game per decision point, with [Play] up to the decision and the tags
[Hero] [Answer] [Goal] [Need]. Verdicts per decision point:

  KEY   the engine's card is one of Kantar's answer cards, or equivalent to one (same hand and suit,
        no outstanding card between them).
  DD    whether the card still keeps the goal double dummy on the actual deal -- information only:
        Kantar plays for the odds, and an odds line can lose double dummy on the actual layout.

--playout: the engine then plays the hero's side to the end (declarer and dummy, or both
defenders), the other side plays double dummy. PLAY made/defeated or FAILED. "unwinnable" = the
goal is already lost double dummy; not counted. Only from a problem's first decision point.

DD and --playout need BEN's dds3 extension: found in BEN's bin/dds3-<platform> when this script sits
in BEN's Challenges/Kantar, or set DDS3_PATH. Without it only KEY is scored. Outside the Brill repo
the test positions are read from kantar-public.pbn beside this script.

Requests follow docs/SeatRobotApi.md: ctx in two-character tokens (1S--2H--Db), a card from dummy
asked of declarer (seat = declarer, hand = declarer's cards, dummy = dummy's cards), matchtype IMP or
MP. --objective make adds Brill.Service's `objective=make` (play only to make / defeat the
contract, as in Bridge Master); other servers do not know it. EXTRA_Q="k=v&..." adds any parameter.
PAR = problems asked in parallel (default 4).
"""
import argparse, concurrent.futures as cf, json, os, sys, time, urllib.parse, urllib.request
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kantarlib import *  # noqa


def seat_api_ctx(auction):
    return "".join({"P": "--", "X": "Db", "XX": "Rd"}.get(c, c) for c in auction)


def ask(url, t, r: Replay, objective):
    """The engine's card for the seat to move, asked the Seat API way."""
    seat = r.seat
    decl, dummy = r.declarer, r.dummy
    lead = not r.played  # an opening-lead problem: /lead, no dummy yet
    if seat in (decl, dummy):  # the dummy convention: declarer is asked for dummy's cards too
        q = dict(seat=decl, hand=hand_str(r.H0[decl]))
    else:
        q = dict(seat=seat, hand=hand_str(r.H0[seat]))
    # The opponents' explanations of their calls (Seat API "meanings", index-aligned with ctx; our
    # side's entries blank): an explanation in the problem, e.g. P63's natural 2H over 1NT.
    order = "NESW"
    asked_ns = q["seat"] in "NS"
    meanings = [(t.get("explanations") or {}).get(i, "")
                if (order[(order.index(t["dealer"]) + i) % 4] in "NS") != asked_ns else ""
                for i in range(len(t["auction"]))]
    if any(meanings): q["meanings"] = json.dumps(meanings)
    q.update(ctx=seat_api_ctx(t["auction"]), dealer=t["dealer"], vul=t["vul"],
             matchtype="MP" if t["scoring"] == "MP" else "IMP", board=str(t["board"]), event="Kantar")
    if not lead:
        q.update(dummy=hand_str(r.H0[dummy]), played="".join(r.played))
        if objective and t["goal"] in ("make", "defeat"): q["objective"] = objective
    q.update(urllib.parse.parse_qsl(os.environ.get("EXTRA_Q", "")))
    path = "/lead?" if lead else "/play?"
    err = None
    for _ in range(3):
        try:
            with urllib.request.urlopen(url + path + urllib.parse.urlencode(q), timeout=900) as resp:
                c = json.load(resp)["card"].upper().replace("10", "T")
            if c not in r.legal(seat): raise ValueError(f"{path[:-1]} answered {c}: not a legal card for {seat}")
            return c
        except urllib.error.HTTPError as e:
            err = ValueError(f"HTTP {e.code} {e.read()[:200]!r}")
            if e.code < 500: break
        except Exception as e:
            err = e
        time.sleep(1)
    raise err


def run(url, t, playout, objective):
    level, strain, dbl, decl = contract_of(t["auction"], t["dealer"])
    r = Replay(t["deal"], decl, strain, t["played"])
    side = r.side(t["hero"])
    need_left = t["need"] - r.won[side]
    out = {"id": t["id"], "board": t["board"], "kind": t["kind"], "title": t["title"],
           "contract": f"{t['contract']} {decl}", "seat": r.seat, "trick": len(r.tricks) + 1, "answer": t["answer"]}
    sc = dd_scores(r) if have_dds() else None
    card = ask(url, t, r, objective)
    out["card"] = card
    if t["answer"]:
        eq = set().union(*(r.equivalents(c) for c in t["answer"]))
        out["key"] = "PASS" if card in eq else "MISS"
    else:
        out["key"] = "-"
    if sc is None:
        out["dd"] = "-"
        return out
    best = max(sc.values())
    out["dd"] = "keeps" if sc.get(card, -1) >= need_left else ("lost" if best < need_left else "LOSES")
    if playout and t["first"]:
        if best < need_left:
            out["play"] = "unwinnable"
        else:
            r.play(card)
            while len(r.played) < 52:
                r.play(ask(url, t, r, objective) if r.side(r.seat) == side else dd_card(r))
            out["tricks"] = r.won[side]
            ok = out["tricks"] >= t["need"]
            out["play"] = ("made" if side == r.side(decl) else "defeated") if ok else "FAILED"
            out["line"] = " ".join(r.played)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("ids", nargs="*", help="problem ids, e.g. P1 D23a (a decision point: D45.2)")
    ap.add_argument("--url", default=os.environ.get("BRILL_URL", ""), help="the Seat API server (or BRILL_URL)")
    ap.add_argument("--pbn", help="read the test positions from this PBN (export.py's) instead of data/")
    ap.add_argument("--playout", action="store_true")
    ap.add_argument("--kind", choices=["play", "defense"])
    ap.add_argument("--objective", choices=["make"], help="send Brill.Service's objective=make")
    ap.add_argument("--out")
    args = ap.parse_args()
    if not args.url: sys.exit("Give --url (or BRILL_URL): your own Seat API server, e.g. http://localhost:7320")
    if args.playout and not have_dds(): sys.exit(f"--playout needs BEN's dds3 extension; not found (set DDS3_PATH)")
    if not args.pbn and not os.path.exists(PROBLEMS):  # outside the Brill repo: the PBN beside this script
        args.pbn = os.path.join(HERE, "kantar-public.pbn")
    tests = load_test_pbn(args.pbn) if args.pbn else load_test_repo()
    want = set(args.ids)
    tests = [t for t in tests if (not want or t["id"] in want or t["id"].split(".")[0] in want)
             and (not args.kind or t["kind"] == args.kind)]
    res = []
    with cf.ThreadPoolExecutor(int(os.environ.get("PAR", "4"))) as ex:
        futs = [ex.submit(run, args.url.rstrip("/"), t, args.playout, args.objective) for t in tests]
        for t, f in zip(tests, futs):
            try:
                o = f.result()
            except Exception as e:
                o = {"id": t["id"], "kind": t["kind"], "error": f"{type(e).__name__}: {e}"}
            res.append(o)
            if "error" in o:
                print(f"{o['id']:6} ERROR {o['error']}", flush=True); continue
            print(f"{o['id']:6} {o['kind']:7} {o['title'][:28]:28} {o['contract']:6} T{o['trick']:<2} {o['seat']} "
                  f"plays {o['card']}  KEY {o['key']:4} (Kantar {' '.join(o['answer']) or '-'})  DD {o['dd']:5}"
                  + (f"  PLAY {o['play']}" + (f" ({o['tricks']})" if 'tricks' in o else "") if 'play' in o else ""), flush=True)
    for kind in ("play", "defense"):
        rs = [o for o in res if o.get("kind") == kind and "error" not in o]
        if not rs: continue
        keyed = [o for o in rs if o["key"] != "-"]
        line = f"{kind:7}: {len(rs)} decision points, KEY {sum(o['key'] == 'PASS' for o in keyed)}/{len(keyed)}"
        if have_dds():
            line += f", DD keeps {sum(o['dd'] == 'keeps' for o in rs)}/{sum(o['dd'] != 'lost' for o in rs)}"
        played = [o for o in rs if o.get("play") not in (None, "unwinnable")]
        if played: line += f", PLAY {sum(o['play'] != 'FAILED' for o in played)}/{len(played)}"
        print(line)
    errs = sum("error" in o for o in res)
    if errs: print(f"{errs} errors")
    if args.out:
        json.dump(res, open(args.out, "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
