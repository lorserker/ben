Corrects the defender PIMC's expected tricks (BGA 0.9.9.5), and finds samples faster for auctions
like Michaels. New `[sampling]` settings: `shape_pattern` and, for an experimental belief network,
`belief_*` and `shape_honours`.

## Robots

- **Muppet** (`config/Muppet.conf`), a new robot: BRL's strong pass bidding with cardbot for the lead and
  every card. A pass can be strong and 1C is weak. It has its own bidding network,
  `bidding-brl_2026-11-19-E30`. BBA has no card for a strong pass, so its calls are not explained.
- **`BRL-StrongPass`** in `systems.conf`: a system gameapi can play and read. `cc` is now optional there.
- **Lundi** as an opponent: it plays Pidgin's system, so it is read with Pidgin's networks and card
  (`config/opponent/Lundi.conf`, and as a name in `systems.conf`).

## Card play

- **Defender PIMC showed too many tricks** (#216, thanks to @jarekczek): BGA weighted each layout by
  its trick count instead of 1, so layouts with 0 tricks were dropped and good ones counted more.
  Expected tricks and the chance of setting the contract were too high; in the reported position
  2.95 tricks and 68% instead of 2.31 and 46%. Fixed in BGA 0.9.9.5.
- With `use_real_imp_or_mp = True`, as in the configurations we ship, the IMP/MP score was already
  right, so few cards change. With `False`, the wrong numbers could pick the wrong card.

## Bidding and sampling

- **`[sampling] shape_pattern`**: from the second sampling round on, half of the deals
  (`shape_pattern_share`) copy the suit lengths of deals already accepted. The bidding info network
  gives average lengths only, which can't describe "5 spades and 5 in one minor" (Michaels), so few
  deals fitted such auctions. On in `default.conf` and `BENCB.conf`, off in the other configurations.
- In a 1000-board match an earlier version of this gave the same results (-24 IMPs, t -0.33) with
  bidding 20% faster. The way honours are dealt was changed after that match.
- **Belief network (experimental, no model included)**: a bidding info network that also gives a
  distribution over the 560 hand shapes and over the HCP of each hidden hand. The TF2 and ONNX
  loaders recognise it, and the sampler can deal from it (`belief_share`, `belief_weighting`,
  `belief_defensive`, `belief_weight_quantile`). It showed no gain in a 200-board match, so it is
  not used by default. Nothing changes with the current models.
- **`[sampling] shape_honours`** sets how these deals get their honours; the default `guided` works
  like the normal dealing.

## Other

- Training script for the belief network: `scripts/training/bidding_info/belief_nn_keras.py`.
- `config/opponent/CardBot-RL.conf`: corrected the description of CardBot's 1NT.
