Explains every call of an auction in the draft robot standard, reads CardBot v6's new system
with its own networks, and adds a limit on TensorFlow's CPU threads.

**If you use `/explain`, it has changed and existing callers must be updated** - see below.

## Bid explanations

- **Explanations follow the draft robot standard**
  (<https://brill.aalborgdata.dk/explanation-standard.html>): `<ranges> :: <readable text>`, e.g.
  `S=0+,H=5+,D=0-6,C=0-6,HCP=0+,Total=0+,ART,TRF,F1 :: Transfer`. The ranges are for robots and
  describe the bidder's whole hand as shown so far; the text is for people. `/bid`, `/explain`
  and the Table Manager client send the same text. If you show explanations to people, show the
  part after ` :: `. The ranges hold, in this order:
  - length in each suit, `HCP` and `Total` points
  - WBF flags: `ART` when BBA alerts the call, `FG` / `F1` for forcing to game / one round, `BAL`,
    and `TRF`, `SPL`, `CUE`, `NEG`, `PEN`, `T/O`, `INV`, `PRE`, `S/O`, `ASK`, `(R)`, `PUP` from
    BBA's meaning of the call
  - stoppers, `Stop_H=1`
  - answers to an ace or keycard ask, e.g. `TQ=0,KC=2 OR KC=5 :: 2 or 5 keycards, no trump queen`
  - `C=5+ OR D=5+` for a Michaels cue bid whose minor is not known yet
- **The bidder reads forcing and game forcing from the flags**, and still understands the older
  `Forcing` / `GF` texts.
- **`/explain` explains every call of an auction, without a hand.** Each side's calls are read in
  that side's system (`ourSystem`, `theirSystem`). **Breaking change:** `seat` and `dealer` are
  required, and the answer is `{"calls": [{"explanation": "...", "alert": false}, ...]}`, one
  entry per call, instead of a single `explanation` and `Alert`. An illegal auction, a missing
  seat or dealer, or an unknown system is a `400`. `GET /` says `"explain": true`.
- **Table Manager client**: an alerted call is sent with `Alert.` and the whole explanation. With
  `--sendinfo True` every other call gets `Infos.` and its explanation, also when it repeats the
  previous one. Incoming markers are read in any case and without a
  space after them, as WBridge5 sends them.

## TensorFlow threads

- **`[models] tf_max_threads`** limits the CPU threads TensorFlow uses for a model call. The
  default, 0, uses all cores as before. The environment variable `TF_NUM_INTRAOP_THREADS`
  overrides it. ONNX models are not affected.
- **Set it when several BEN servers share a machine.** BEN against BEN on 16 boards at two tables,
  on an 8-core i9-9900K, the same bids and cards every time:

| Setup | Time per board | CPU time |
|---|---|---|
| One server for both tables | 39.2 s | 3277 s |
| One server per table | 31.4 s | 4435 s |
| One server per table, 4 threads each | **30.4 s** | **2850 s** |

## Playing against CardBot

- **CardBot v6 plays a new artificial system** (1H shows spades). BEN has networks trained on
  CardBot's own self-play auctions and its auctions against 2/1, and a new convention card,
  `CardBot-RL.bbsa`.
- **`config/opponent/CardBot-RL.conf`** makes BEN read CardBot's bidding and leads; the API knows
  the system as `CardBot-RL`.
- EPBot cannot read CardBot's transfer openings, so the *explanation* of CardBot's 1H still says
  hearts. BEN's sampling uses the networks and is not affected.
- `Brill-21GF.bbsa` is updated from Brill's own card.

## Fixes

- **PBN boards with blank lines inside `{ }` comments** are no longer cut short, which lost the
  auction and could crash `--playonly` (#215).
- **PIMC in defence**: partner's constraints are now also cleared in a suit when declarer has
  shown out of it, and declarer's shape limits for LHO use LHO's own length (reported by Jay).

## Other

- The models in `models/` are covered by the same GPLv3 license as the code; the README now says so.
- `Challenges/Kantar`: cardbot's results, and one more accepted answer for problem D12a.
