Reads CardBot v7's changed system with new networks, handles auctions too long for EPBot, solves
all opening leads in one batch, and gives every gameapi request its own sampler. Two new
`[sampling]` settings: `shared_cache_mb` and `max_sampling_seconds`.

## Playing against CardBot

- **CardBot v7.0.0 plays a changed system**: 1C is a catch-all, 1NT is balanced with a wide range
  and 1D shows five cards. BEN's `CardBot-RL` networks are retrained on its published auctions as
  **v7b** and replace v6b. `CardBot-RL.bbsa` is updated to the v7 card.
- The networks are trained on CardBot's auctions against 2/1 and on its uncontested self-play only.
  Its defensive bidding depends on the opponents' system, so contested self-play made them worse.
- They pick CardBot's call in **88.7%** of 613 calls from match auctions they were not trained on
  (v6b: 64.8%).
- No clear gain in match play yet: on the same 62 boards BEN lost 80-232 with v7b and 62-232 with
  v6b. One board accounts for 25 IMPs of the difference; without it v7b is 7 IMPs better.
- `systems.conf` and `config/opponent/CardBot-RL.conf` point to v7b.

## Bidding

- **Auctions longer than EPBot can hold**: EPBot has room for 53 calls and failed on the next one
  ("Index was outside the bounds of the array"). BBA now ends the auction there. If one side has
  been running from doubles, the last contract is played doubled, so they can't escape with passes
  alone.
- **Running from doubles**: when the opponents have run from two of our doubles and are about to
  play undoubled, double is added as a choice and the simulation decides between pass and double,
  even when the samples are bad - the network has never seen an auction like this.

## Speed and sampling

- **Opening lead**: all candidate leads are solved in one DDS batch instead of one batch per lead,
  so every solver thread stays busy.
- **gameapi gives every request its own copy of the sampler**, so concurrent requests can't change
  or clear each other's settings or per-board cache.
- **`[sampling] shared_cache_mb`** (default 32, 0 turns it off): bidding and opening lead scores of
  sampled hands are kept between requests, so the hands sampled at the previous card are not scored
  again. Requests for other systems never share scores.
- **`[sampling] max_sampling_seconds`** (default 0 = no limit): a time limit for finding samples
  for one bid or opening lead, retries included. When it runs out, the best samples found so far
  are used. With a limit, the same request can get other samples on a slower or busier machine.

## Fixes

- **`/cuebid`** called `explain_auction` with one argument too many, returned `artificial` as a
  string instead of a bool, and failed when there was no BBA bot to explain with.
- **API test page**: "Explain last bid" showed "Meaning: undefined" in 0.9.0.9, because the page
  still read the old `/explain` answer. It now shows the last call's explanation and says if the
  call is alerted.

## Other

- `DDSRecorder` and `ddsreplay.py` record and replay the batched opening leads.
- New tests: `src/test_long_auction.py` and `src/test_sampling_time_limit.py`.
