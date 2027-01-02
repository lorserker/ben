BEN now gives the same answer every time it is asked the same question, and `GET /samples` returns
correct deals during the play.

## Card play

- **The claim check no longer draws its layouts at random.** The same `/play` request could get a
  different claim, or a different card. The draws now depend only on the position, like every other draw
  in BEN.
- Removed a branch for poor samples that could never run. The cards played are the same.

## API

- **`GET /samples` in the play returns whole 13-card deals.** From trick two on, the hands held the
  played cards twice, and a small card in the current trick was shown as `x`.
- **When CardBot plays the card** (BENCB and Muppet), the samples are now CardBot's own layouts, the most
  likely first. Two of the hands used to be empty.

## Configuration

- Two comments corrected, no settings changed: `use_biddingquality_in_eval` applies to the opening lead
  only, and CardBot's lead layouts are drawn by weight.
