# Kantar's 200 play and defence problems: a test set for card-playing robots

For years Eddie Kantar kept two columns on his website, kantarbridge.com: **Test Your Play** and
**Test Your Defense**, 100 problems each. Each one is a real hand. It gives the auction, the
opening lead and a few tricks of play, then asks the question every player knows: *plan the
play*, or *what now?* His solutions are short and clear, and they are about the things that
decide hands at the table: counting, card reading, safety plays, entries, when to shift and when
to wait.

The website is gone, but the Wayback Machine kept a copy from September 2019. Eamon Galligan
had already turned the site's 200 deals into a PBN file, and Luc Bellicaud had the idea of using
them to test robots. From those I have made a test set that any card-playing robot can be run
against. You'll find it in this
folder:

| File | What it is |
|---|---|
| `kantar-public.pbn` | 254 test positions from 194 of the problems |
| `kantar.py`, `kantarlib.py` | A small Python tool that asks your robot for its card at each position and scores it |

## Why these problems

Most of the ways we measure robots are statistical: thousands of random boards, double-dummy par,
IMPs against another robot. They show how much a robot loses, but seldom where or why.

A Kantar problem is the opposite: one position, one right answer, and an explanation written by
one of the game's great teachers. Each problem names a specific skill:
- **defence:** third hand high (or not), the switch partner needs, cashing out or waiting;
- **declarer play:** the safety play, the entry that must be kept, the count that places the
  missing king.

If your robot misses a problem, you know which skill to look at.

## What a test position looks like

Each position is one game in standard PBN, with the deal, auction and contract. `[Play]` holds the
cards played so far, and the next card belongs to the side being tested. A few extra tags say what
is being tested:

```
[KantarId "D47"]
[KantarTitle "Something You Should Know"]
[Source "https://web.archive.org/web/2019/http://www.kantarbridge.com/test_your_defense-50.htm"]
[Contract "4H"]
[Declarer "S"]
[Hero "E"]
[DecisionPoint "1"]
[Answer "CT"]
[Goal "defeat"]
[Need "4"]
[Auction "S"]
1H P 2H P
4H P P P
[Play "W"]
S2 S9 SK S4
*
{Kantar's line, in brief: Attack clubs at once before a spade can be set up for a club discard, leading the CT (a surrounding play) through declarer's AJx.}
```

- **`[Hero]`** is the seat whose decision is tested. On a play problem it is declarer: the next
  card may come from dummy, but declarer chooses it. On a defence problem it is the defender Kantar
  calls "you".
- **`[Answer]`** lists the card or cards Kantar's solution plays at this point. "A low club" lists
  every low club. A card that is **equivalent** to an answer card also counts: in the same hand and
  suit, with no outstanding card between them.
- **`[Goal]`** and **`[Need]`** say what the hero's side is playing for: `make` or `defeat`, and
  the tricks needed over the whole hand.
- **`[DecisionPoint]`** numbers the positions of one problem. Often the first decision is
  routine, such as winning trick one, and Kantar's real point comes a trick later. Those problems
  have a second or later position, numbered 2, 3 or 4. 53 problems have one.
- **`[Source]`** links Kantar's archived page. **His explanations are not in the file.** They are
  his writing, so read them there. The comment gives the line in one sentence, in my words.

There are 127 positions for declarer and 127 for defence. Four problems are left out:
- two are stories with no decision in them: P100, and "You be the judge", Kantar's defence #76;
- in two (P42, P59), the deal does not match Kantar's text.

D10b and D18 test the same deal at different points.

## How it was made

1. **The deals** come from Eamon Galligan's PBN of the 200 problems, made from the site with
   BridgeComposer. Its deals
   correct several of Kantar's misprints, so I took them as the truth. Its dealer and vulnerability
   tags were not reliable, so those come from Kantar's text.
2. **The text** comes from the 20 archived pages. Some articles hold two deals and some (the lead,
   bidding and counting quizzes) none. So I found the problems by their hand diagrams, and paired
   each diagram with the PBN deal whose hands it shows.
3. **The positions.** Kantar describes the early play in prose: "East wins the ace and returns the
   nine, West following." I turned each problem into exact cards, with an AI model doing the
   first draft. Where the text names no card, I used the lowest, or the card that sends the
   signal the text describes. Where it names a card that the seat does not hold (a misprint), I
   used the card that plays the same role. Every such choice is listed in the game's
   `Annotation:` comment.
4. **The checks.** A script replays every position against its deal. It checks that the auction
   is legal and gives the contract, that every card is held and follows suit, that the right seat
   is on play, and that every answer card is legal there. All 254 positions pass. It also checks
   each answer double dummy. Kantar's card keeps the goal in 243 positions. The other 11 are no
   surprise: Kantar plays for the odds, and the odds sometimes lose on the actual layout.

The positions have not yet been checked card by card by an expert. **If you think one is wrong,
please tell me its `KantarId` and why, and I will correct it.** Known compromises:
- **No auction given.** For P10, P28, P33, P57, P61, P72, P85–P88 and P96, the auction is a
  plausible one that reaches Kantar's contract.
- **Scoring and vulnerability** are set to IMPs and None where Kantar doesn't give them.
- **Carding.** Where the answer depends on the carding method, it assumes standard carding (D93,
  D100).

## Trying it

You need Python 3 and a robot that answers the **Seat Robot API**'s `GET /play` and `GET /lead`:
the hand, dummy, cards played, seat, dealer, vulnerability and auction go in, and a card comes
out. BEN's own API does this, so with BEN there is nothing else to install. Start BEN's API from
`src/` and run the tool from this folder:

```
python gameapi.py                                   # in src/, listens on localhost:8085
python kantar.py --url http://localhost:8085        # in Challenges/Kantar/
```

The tool needs nothing beyond Python's standard library. It asks the standard way:
- the auction in two-character tokens (`1S--2H--Db`);
- a card from dummy asked of declarer: `seat` is declarer, `hand` is declarer's cards, `dummy` is
  dummy's cards.

It prints one line per position:

```
D47    defense Something You Should Know    4H S   T2  E plays CT  KEY PASS (Kantar CT)  DD keeps  PLAY defeated (4)
D45    defense Wake Up Call                 3N S   T2  E plays D3  KEY MISS (Kantar DA)  DD keeps  PLAY defeated (5)
```

- **KEY** is the test itself: did your robot play Kantar's card, or one equivalent to it?
- **DD** says whether your robot's card still reaches the goal double dummy on the actual deal.
  It shows whether a miss actually costs anything on this layout.
- **PLAY** (with `--playout`): your robot plays its side to the end, the other side plays double
  dummy, and the line says whether the contract made or was defeated. Double-dummy opponents are
  harder than real ones, especially a declarer who can see every card against a defence that
  relies on hiding them. Read PLAY as a floor.

DD and PLAY use BEN's `dds3` extension. In a BEN checkout the tool finds it in `bin/` by itself;
anywhere else, point `DDS3_PATH` at it. Without it you get KEY only. Other options:
- `--kind play` or `--kind defense` runs one half;
- `D45 D45.2` runs chosen positions;
- `--out results.json` saves the results;
- `PAR=4` asks four positions at a time.

## A first result

The robots were asked through the Seat Robot API on 10 December 2026, with no settings changed:

| Robot | Declarer play (127) | Defence (127) |
|---|---|---|
| Brill | 92 | 78 |
| BEN | 87 | 77 |
| BEN with cardbot | 95 | 79 |

"BEN with cardbot" is the same BEN server, asked with `playEngine=BENCB`
(`EXTRA_Q="playEngine=BENCB"`), so that cardbot chooses every card. Against BEN's own card play it
finds 12 declarer positions that BEN misses and misses 4 that BEN finds. In defence the numbers are
7 and 5. It also gives up the goal double dummy less often as declarer: in 7 positions against
BEN's 12.

With `--playout`, each engine also played the hand out from each problem's first decision point
against double-dummy opponents. The tool counts only problems where the goal could still be
reached double dummy: 92 as declarer and 93 in defence.

| Robot | Declarer play (92) | Defence (93) |
|---|---|---|
| BEN | 51 | 58 |
| BEN with cardbot | 60 | 57 |

Cardbot's gain as declarer holds up when the hand is played out: it brings home 19 contracts that
BEN fails in, and BEN brings home 10 that cardbot fails in. In defence the two are level, at 8
and 9. Finding Kantar's card is not the same as defeating the contract: in 11 defence positions
cardbot found Kantar's card and still let the contract make, where BEN did that in 7.

Brill and BEN are close, but they do not miss the same problems. BEN finds 26 positions that Brill
misses, and Brill finds 32 that BEN misses. 58 positions beat both robots: 22 as declarer and 36 in
defence.

For Brill, the defensive misses that matter are those where Brill's card gives up a defeat that double dummy
says was there. They fall into three groups:
- third-hand play at trick one;
- cashing an ace too early, where Kantar keeps the tempo or partner's entry;
- not finding the shift that partner needs.

All three are skills human defenders learn from exactly these problems.

I would like to see how other robots do. If you run it, I would be glad to hear your numbers, and
which problems your robot finds hard.
