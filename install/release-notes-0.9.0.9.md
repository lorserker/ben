Explains every call of an auction in the draft robot standard, reads CardBot v6's new system
with its own networks, and adds a limit on TensorFlow's CPU threads.

**If you use `/explain`, it has changed and existing callers must be updated** - see below.

## Bid explanations

- **Explanations follow the draft robot standard**
  (<https://brill.aalborgdata.dk/explanation-standard.html>): `<ranges> :: <readable text>`, e.g.
  `S=0+,H=5+,D=0-6,C=0-6,HCP=0+,Total=0+,ART,TRF,F1 :: Transfer`. The ranges are for robots and
  describe the bidder's whole hand as shown so far; the text is for people. `/bid`, `/explain`
  and the Table Manager client send the same text. If you show explanations to people, show the
  part after ` :: `.
- **`/explain` explains every call of an auction, without a hand.** Each side's calls are read in
  that side's system (`ourSystem`, `theirSystem`). **Breaking change:** `seat` and `dealer` are
  required, and the answer is `{"calls": [{"explanation": "...", "alert": false}, ...]}`, one
  entry per call, instead of a single `explanation` and `Alert`. An illegal auction, a missing
  seat or dealer, or an unknown system is a `400`. `GET /` says `"explain": true`.
- **Table Manager client**: the whole explanation is sent after `Alert.` or `Infos.` on each call,
  also when it repeats the previous one. Incoming markers are read in any case and without a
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
