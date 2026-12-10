Makes cardbot v3 (Jonas, #214) BEN's cardbot, and gives the slim `ben-cardbot` image BEN's
lead conventions, IMP/MP scoring for declarer play and an arm64 build. Also has the fixes from
issue #213.

## Cardbot v3

- **New models** (`models/onnx/cardbot_v3_*.onnx`, from bridge-bot v3.0, Apache-2.0): a
  DualQGRU FastPolicy that also reads the play so far, and a 3-seat BeliefNet retrained on
  human games, other robots' games and more BEN games. The v2 and v1 models still ship; swap
  the prefix in the four `[cardbot]` paths to use them.
- **Opening lead from more worlds**: cardbot draws 200 x 20 = 4,000 layouts guided by the
  BeliefNet (`lead_pool = 20`, `lead_belief_temp = 2.0`) and keeps the 200 BEN's bidder
  rates most likely. Later tricks still draw 200 x 6.
- **`pip_pool = max`**: cardbot's policy scores for the small cards are combined onto BEN's
  32-card `x` slot as their maximum instead of their sum (BEN breaks ties with this score).
- **Two new ways to read the hidden hands**, on in the v3 configurations and off in code:
  - `fourth_hand_logic`: a hidden player in fourth seat who followed low and lost the
    trick is unlikely to hold a higher card in that suit.
  - `lead_weight`: each layout is weighed by how well LHO's hand fits the actual opening
    lead, with BEN's lead network.
- **`[cardbot] play_reward_threshold_NN`** overrides `[cardplay]`'s value when cardbot picks
  the card, so a server running BEN and BENCB side by side keeps stock BEN's threshold.
  The configurations set -1 for cardbot: with 0.8 a card the v3 policy scored above 0.8
  got up to 2 IMPs on top of its double-dummy score.
- **`BENCB.conf`, `default_api.conf` and the cardbot configurations use v3.**

Matches on 400 boards, the same deals each time, card play only (the same contract at both
tables on every board):

| v3 against | Scoring | Result | t |
|---|---|---|---|
| v2 (v3 with threshold -1, both new settings on) | MP | **53.5%** | 2.42 |
| v2 (v3 with threshold 0.8) | MP | 53.1% | 2.15 |
| v2 (v3 with threshold 0.8) | IMP | -11 IMPs (level) | -0.16 |
| stock BEN (PIMC) | MP | **53.9%** | 2.63 |
| stock BEN (PIMC) | IMP | **+0.28 IMPs/board** | 1.49 |

v3 gains over v2 on the opening lead and in defence; as declarer it is level with v2. Against
stock BEN most of the gain is in declarer play.

## Cardbot image

- **`ben-cardbot` plays cardbot v3.**
- **Published for `linux/arm64` as well as `linux/amd64`** under one version tag. On arm64 it
  uses the bridge-solver library in the image. The arm64 build must answer one `/lead` under
  QEMU before anything is published.
- **`DDS_MAX_THREADS`** sets the solver's thread count without a conf file of your own. Set it
  on a small host: inside a container every host core counts, even when `--cpus` caps it.
- **BEN's lead conventions** (`[cardbot] lead_carding = True`): cardbot picks the suit of the
  opening lead and BEN's conventions pick the card, as BENCB leads: `[lead]`
  `lead_from_pips_nt` / `lead_from_pips_suit` for a small card, the top of a touching sequence
  for an honour. `False` gives cardbot's own card, chosen double dummy.

  **This changes what your opening lead's card means.** If your robot plays in Brill's
  dailies, tell Brill which one you chose so that your partner reads your leads correctly.
- **IMP/MP scoring, per side**: with `own_pick_declaring = False` BEN scores cardbot's worlds as
  IMPs or matchpoints, as BENCB does, from the request's `matchtype` (else `[models]
  matchpoint`). With `own_pick_defending = True` the lead and defence stay cardbot's own raw-score
  pick. Those are the defaults: in a 399-board A/B at IMPs (v2 models) scoring gained 17 tricks
  as declarer and nothing on the lead or in defence. A conf with the older single `own_pick`
  sets both sides.
- **It is still lighter than BENCB.** It has no TensorFlow, so it cannot weigh cardbot's worlds
  by the cards already played or by the opening lead with BEN's networks. It reads every seat's
  bidding with BEN-21GF's networks, and has no SuitC or claim check for declarer.

## Card play

- **`src/cardscoring.py`**: BEN's IMP/MP scoring of double-dummy results, its opening-lead
  preferences and cardbot's lead scoring, without TensorFlow. `botcardplayer`, `botopeninglead`
  and the cardbot image all use it, so cardbot's worlds are scored the same way everywhere.

## Fixes

From issue #213 (Jay Patel):
- **`bidding.get_level` returns 0 for every call that is not a contract** (PASS, PAD_START);
  the "5NT pick a slam" check raised ValueError when PASS was a candidate.
- **The opponent network no longer overwrites the bidder** in `Systems.load` when both have
  the same path.
- **No training files from a server**: deals with an invalid network continuation go to
  `training.ben` only with the new `[models] save_invalid_continuations` (off by default).
- **BBA no longer stops the whole server** when EPBot or a convention card fails to load: it
  raises an error, so one request fails. The error for our card names the card file.
- **`BEN_TEMP_DIR`**, when set, is used as the temporary folder without probing any drive.
