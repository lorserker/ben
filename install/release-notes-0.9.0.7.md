Gives every robot BEN reads a bidding network trained on its current convention
card, adds Ray's Bridge Game, Rusty, Bridge Baron, Pidgin and Creole, and gives Q-Plus
and WBridge5 a SAYC and a 2/1 system each. Also adds a slim cardbot-only
Docker image, `GET /samples`, and the session's preferred systems in `GET /`.

## Opponent networks

- **Every robot's network is retrained** with EPBot 8744 on the robot's
  current BBA card, 1.26M deals each. On 20,000 of those boards the new
  networks reproduce the whole auction about 60% of the time. Most of the
  networks they replace managed 16-30% on the same cards (Meadowlark, which
  borrowed WBridge5's network, 16%). MicroBridge's, from November, managed 59%.
- **Own networks for robots that borrowed one**: Meadowlark, Natural, WJ,
  Meckwell, BRL-Sayc, Jethro and Tenace. WJ and Meckwell keep their own
  bidding-info networks.
- **Retrained**: Shark-Sayc (also PowerShark), Robo-Sayc, MicroBridge,
  LIA-21GF, BlueChip-Sayc, WBridge5-Sayc, QPlus and GIB-21GF (from its 2024
  network).
- **Read with GIB-BBO 8744**: MortyAI and Creole. On their cards GIB-BBO 8744
  does as well as a network of their own would.
- **BBA-Sayc and BEN's SAYC** are read with a new BEN-SAYC network when they are the
  opponents. BEN's own SAYC bidding (`[SAYC]`, `BEN-Sayc.conf`) still uses
  the April 2025 network.
- **New Acol network** (`Acol-8744`, 61% against 42%). It ships, but
  `BEN-Acol.conf` keeps the December network until a match decides.

## Systems

- **New systems**:
  - `Rays-Sayc`: Ray's Bridge Game's own beginner SAYC, with leads 24/24.
  - `Rusty`: GIB-BBO with weak jumps in competition, Walsh and a non-forcing 1NT.
  - `BridgeBaron`: GIB-BBO plus Bridge Baron's own settings.
  - `Pidgin`: Natural plus Pidgin's settings. `Pidgin` was an alias of
    `Natural` and is now a system of its own; `PIDGIN:OWN` moves with it.
    Its opponent conf is `opponent/Pidgin-BBA.conf` (`pidgin.conf` is the
    older Pidgin robot configuration).

  Each has its own card and network, a `systems.conf` section and an opponent conf.
- **`Creole`**: Creole now plays GIB 2/1 as on BBO, so it has its own card
  (`Creole.bbsa`, GIB-BBO's settings) and is read with GIB-BBO 8744.
- **Q-Plus and WBridge5 in two systems each**:
  - `QPlus-Sayc` is Q-Plus as it plays by default. It is the former
    `QPlus-21GF` card, and the alias `QPLUS:OWN` moves to it.
  - `QPlus-21GF` is now that card played 2/1 game forcing: System type 0,
    forcing 1NT and fourth suit game forcing.
  - `WBridge5-Sayc` stays as it was (SEF).
  - `WBridge5-21GF` is back as WBridge5-Sayc played 2/1 game forcing, the
    same way.
- **Withdrawn names**: `WBRIDGE5:OWN` and `BEN:WBRIDGE5-SAYC`.
- **Convention cards updated** to the robots' probed behaviour: Shark-Sayc,
  BlueChip-Sayc, GIB-21GF, QPlus, Robo-Sayc, MicroBridge, MortyAI, Tenace,
  Jethro, Meadowlark (the author's card), Rays-Sayc, BRL-Sayc, LIA-21GF
  (its author's answers), WBridge5-Sayc and DownTwo-21GF (signals).
- **Every card except WJ and Meckwell is in BBA's newer layout** and states every setting. Before, a
  setting a card left out was played at EPBot's default, and several defaults
  were on. EPBot holds the same bidding settings as before on every card; only
  the signal settings of 7 cards changed. Every card also has the new lines
  `Walsh 1NT rebid denies a major` and `1N-4C/4D South African Texas`, which
  EPBot does not read yet.
- **Paths whose case did not match the files** are fixed:
  `opponent/BEN-Sayc.conf` (card) and `opponent/Lia-21GF.conf` (network).
  They worked on Windows only.
- **Opponent confs for WJ, Meckwell and BRL** read the opponents' HCP and
  shape with their own bidding-info networks. `opponent/BRL-StrongPass.conf`
  describes BRL, which plays a strong pass system.

## gameapi

- **`GET /samples`** returns up to 500 of the deals BEN's sampler would use
  for a bid, the opening lead or a card, each with its weight. Nothing is
  played. See `README-api.md`.
- **`GET /?eventType=...&opponents=...`** adds `preferred`: the systems and
  cardings BEN would like for that session. `config/preferred.conf` sets
  them per opponent or per event type.
- **`GET /` states the Seat Robot API parts BEN does not implement** as
  `"players": false`, `"manualAlerts": false`, `"dummyProgress": false` and
  `"match": false`, instead of leaving them out. The cardbot server states these
  and `samples`, `cc` and `carding` as false.

## Cardbot image

- **`ben-cardbot`**, a new Docker image built on every `v*` tag, serves
  `/lead`, `/play` and `GET /` with cardbot alone (`src/cardbot_api.py`,
  `Dockerfile.cardbot`).
- It needs no TensorFlow: the auction is read with BEN-21GF's networks in
  ONNX (`models/onnx/BEN-21GF-8744*.onnx`).
- Cardbot picks each card itself, not on IMPs or matchpoints as `BENCB` in
  gameapi does.
- CI plays one board through it to the end before publishing.

## Card play

- **BGA 0.9.9.4: PIMC no longer scores solves as 0 tricks on machines with
  fewer than 8 cores.** BGA used DDS thread indices 0-7, and the Linux DDS
  library rejects any index at or above the core count. On a 4-core machine
  half of PIMC's samples counted as 0 tricks. BGA now uses only the indices
  the library accepts. The ben-play CI checks trick 12 strictly again.

## Fixes

- **BEN started from a path with another `src` folder in it could not find
  its models** (#212). `C:\Temp\src\ben-main\src` was read as
  `C:\Temp\ben-main`: start-up removed every `\src` in the path, not only
  the last folder. gameapi, game, gameserver and table_manager_client now
  drop just the final `src` folder.

## Training

- `Boards/train_bba_model.sh` now evaluates opponent cards: it finds the
  current network in `config/opponent/<card>.conf` and no longer stops when
  a card has no configuration.
- A trainer that crashes while shutting down, after saving its last epoch,
  no longer makes the run count as failed.

## Packages

- BENAPI, MvsM and BBA ship every network and card the configurations name.
  Networks no configuration uses any more are left out, and the Docker
  images skip them too (`.dockerignore`).
