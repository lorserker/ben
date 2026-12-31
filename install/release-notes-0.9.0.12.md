Cardbot v4, a native C++ engine by @frigoow, now plays the cards in BENCB and Muppet (#217). It beat v3
in both matchpoint matches played.

## Card play

- **Cardbot v4** (#217, thanks to @frigoow): new networks, and the engine is now a C++ library
  (`bin/cardbot`) with its source in `src/cardbot/cpp` (Apache-2.0). It is included for Windows x64,
  Linux x64 and arm64, and macOS on Apple Silicon and Intel.
- At matchpoints it scored **55.4% ± 2.6 against v3** over 400 boards, with the same contracts at both
  tables (81 boards won, 281 tied, 38 lost). @frigoow measured 52.7% ± 2.6 over another 500 boards.
  It takes a little longer per card: 491 ms against 433 ms.
- On in `BENCB.conf`, `Muppet.conf` and `default_api.conf` (for requests with `playEngine=BENCB`).
  Requests that BEN plays itself are not affected.
- If the library can't be loaded, or the processor has no AVX2, BEN writes a warning and plays v3.
  To choose v3 yourself, use the `[cardbot]` section of `BENCB.conf` from 0.9.0.11.
- `cardbot_api.conf` and the `ben-cardbot` image still play v3.

## Bidding

- **`BRL-StrongPass` on a server that bids with BBA's rollout** (`use_bba_rollout`): asking for it with
  `ourSystem` gave an error. BBA has no card for a strong pass, so BEN now bids without the rollout.

## Other

- **The `ben` Docker image starts again.** Since 0.9.0.6 it lacked `src/cardbot`, and stopped with
  "No module named 'cardbot'". The `ben-play` and `ben-cardbot` images were not affected.
- The double dummy printout can show hands with x cards.
