Adds cardbot as a second card-play engine (#209, #210), names every bidding
system after its convention card, and makes BEN-21GF the API server's
default. Also adds Acol and fixes two declarer-play errors in the last tricks.

## Cardbot as a play engine (#209, #210)

From frigoow ([bridge-bot](https://github.com/frigoow/bridge-bot), Apache-2.0):

- **Cardbot** is a card-play engine beside PIMC and ACE. It samples its own
  layouts with a belief network, solves them double dummy, and BEN scores
  the result as IMPs or matchpoints. It can play the opening lead too: cardbot
  picks the suit, and BEN's lead conventions pick the card.
- The v2.0 models ship as `models/onnx/cardbot_v2_*.onnx`, with the v1.0
  models beside them. The `[cardbot]` section of a configuration turns it on
  for declaring, defending and the lead.
- **`config/BENCB.conf`** is the API server with cardbot playing every card:
  GIB-BBO bidding (GIB 2/1 as on BBO), and cardbot for the lead and the
  play, with PIMC off. Its answers name the engine `BENCB`.
- Cardbot's layouts are now also checked against the cards played so far,
  with BEN's play networks, as BEN's own samples are. A layout where a
  defender would have played very differently counts for less.

## gameapi

- **BEN-21GF is the default system** of `default_api.conf`, for us and for
  the opponents. It was GIB-BBO. GIB-BBO and every other system stay
  available per request.
- **Systems are named after their BBA convention card** (`BBA/CC/<name>.bbsa`),
  the names Brill's matches send. BEN plays `BEN-21GF`, `GIB-BBO`, `SAYC` and
  `Acol`, and reads `Brill-21GF`, `GIB-21GF`, `MortyAI`, `Jethro`, `Tenace`,
  `BBA-21GF`, `BBA-ZBridge`, `BBA-Sayc`, `LIA-21GF`, `WBridge5-21GF`,
  `BRL-Sayc`, `Meadowlark`, `QPlus-21GF`, `Shark-Sayc`, `MicroBridge`,
  `Robo-Sayc`, `Natural` and `BlueChip-Sayc`. A robot without a network of
  its own is read with the nearest one.
- **The old names still work** for this release: `21GF-GIB`, `21GF`,
  `BEN:...`, `<ENGINE>:OWN` and `Pidgin`. `GET /` lists them under
  `aliases`. Names are compared without regard to case.
- **`playEngine=BEN|BENCB`** chooses the card-play engine for one request.
  `GET /` lists `playEngines`, and `[cardbot] cardbot_default = False` loads
  cardbot without making it the default.
- **Every `/bid`, `/lead` and `/play` answer carries `model`**: the engine,
  the version and the system played, e.g. `BEN 0.9.0.6 BEN-21GF`. `GET /`
  reports `default_model`.
- **`GET /cc?system=<name>`** returns the BBA convention card of a system BEN
  plays, and **`GET /carding?carding=<name>`** its leads and signals as JSON,
  for the caller to compare with its own files.
- `README-api.md` describes all of these.

## Systems

- **Acol** (weak notrump, 4-card majors): `config/BEN-Acol.conf`, with
  networks trained on BBA's Acol card.
- **Brill**: `config/Robots/Brill-21GF.conf` bids as Brill, with the
  networks trained on Brill's auctions. `config/opponent/Brill-21GF.conf`
  reads Brill as an opponent, and `config/opponent/BBA-21GF.conf` reads BBA.
- **GIB 6.2** is read with its own GIB-21GF networks again; they had been
  dropped in 0.8.7.0.
- New convention cards: `Brill-21GF`, `MortyAI`, `Jethro`, `Tenace`,
  `BBA-ZBridge`, `BRL-Sayc` and `Natural`. `GIB-BBO.bbsa` is updated.
- `config/Robots/Robo-Sayc.conf` pointed at networks that no longer exist;
  it now uses the 8730 ones.

## Card play

- **Layouts that contradict the bidding are dropped late in the hand.** When
  BEN can list every possible layout of the unseen cards (always from trick
  11), the real deal is among them, so if any layout fits the bidding the
  others are impossible. They used to be kept and counted equally. On a 3NT
  board where East had opened 1H, only 1 of 70 layouts at trick 10 fitted,
  and BEN cashed hearts instead of driving out East's club ace.
- **Declarer gives up a trick that must be lost while still holding the
  stoppers.** When the best cards tie double dummy, BEN now prefers the card
  that loses the trick at once, from trick 9 on (`[cardplay]
  lose_trick_early_from_trick`). The networks prefer to cash winners first,
  which keeps the same double-dummy count but can leave a later guess.

## Packages and Docker

- The install packages carry the new configurations and every network and
  card they refer to. BENAPI's server would otherwise have stopped at start
  on a missing network.
- BBA ships `Robots/Q-Plus-21GF.conf`, which the build script had asked for
  under the wrong name.
- The Docker image includes cardbot, and its smoke test also plays a
  fully determined trick-12 ending that the Linux PIMC once scored wrongly
  (0.8.8.7). An image that fails is not pushed.
