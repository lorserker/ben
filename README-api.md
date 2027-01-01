# BEN API Documentation

BEN (Bridge Engine Neural) provides a REST API for bridge bidding, card play, and analysis. This document describes all available endpoints.

## Starting the Server

```bash
python gameapi.py
```

The API uses `default_api.conf` as configuration (override with `--config`).
Default port is 8085 (override with `--port`).

### Host Validation

The API validates the `Host` header on incoming requests. Only requests from allowed
hosts are accepted — all others are silently rejected with HTTP 444.

By default, only `localhost` and `127.0.0.1` are allowed. When running in Docker or
behind a reverse proxy, you must add your hostname(s):

```bash
# Allow specific hosts (comma-separated)
python gameapi.py --allowed-hosts "localhost,127.0.0.1,ben"

# Allow all hosts (useful in Docker / trusted networks)
python gameapi.py --allowed-hosts "*"
```

Use double quotes: they work in bash, Windows `cmd` and PowerShell alike. Windows `cmd`
does not remove single quotes, so older versions of gameapi saw `'*'` as a host name and
rejected every request with 444; gameapi now strips stray quotes itself.

> **Tip:** If you get HTTP 444 "No Response" on every request, this is almost certainly
> the cause. Check the logs for a "Rejected request from host" warning.

### Behind a Reverse Proxy

The web pages can reach the API through a reverse proxy or tunnel on the same origin as
the site, as `https://<host>/gameapi/8085/bid`; gameapi drops the `/gameapi/<port>` prefix
itself. Route that path to the API port unchanged.

Rate limits are kept per visitor address. Behind a proxy every request arrives from the
proxy's address, so name the proxy with `--trusted-proxies`; gameapi then takes the visitor
from `CF-Connecting-IP` (Cloudflare) or `X-Forwarded-For`:

```bash
# Proxy or tunnel on the same machine
python gameapi.py --allowed-hosts "*" --trusted-proxies "127.0.0.1,::1"

# Proxy in another container on a Docker network
python gameapi.py --allowed-hosts "*" --trusted-proxies "172.16.0.0/12"
```

The headers are believed only from those addresses. Without `--trusted-proxies` (the
default) they are ignored, because anyone reaching the port directly could send
`X-Forwarded-For: 127.0.0.1` and skip the limits. Name only the proxy, not a network the
visitors themselves can come from.

## Common Parameters

These parameters are used across multiple endpoints:

| Parameter | Description | Example |
|-----------|-------------|---------|
| `hand` | Hand in PBN format (dots or underscores as separators) | `AK97543.K.T3.AK7` or `AK97543_K_T3_AK7` |
| `seat` | Player position | `N`, `E`, `S`, `W` |
| `dealer` | Dealer position | `N`, `E`, `S`, `W` |
| `vul` | The table's vulnerability, the same whichever seat asks: `None` (or `-` or empty), `NS` (or `N-S`), `EW` (or `E-W`), `All` (or `Both`). Case does not matter. Any other value is answered 400 | `NS` |
| `ctx` | Bidding context as concatenated 2-char bids | `1C--1S` = 1C-Pass-1S |
| `dummy` | Dummy's hand in PBN format | `QJ87.A95.K63.T42` |
| `played` | Cards played as concatenated 2-char cards | `SJSQSKSA` |
| `matchtype` | Scoring type (the Seat Robot API name). `MP`, `matchpoint`, `matchpoints` or `pairs` is matchpoints, anything else IMPs. Absent: the server's start-up setting. It applies to this request only | `MP` or `IMP` |
| `tournament`, `scoring` | Other names for `matchtype` (BEN's older one and Lia's), still accepted; `matchtype` wins when more than one is sent | `mp` or `imps` |
| `ourSystem` | Bidding system for the side of `seat` (us and partner), from `playsSystems` in `GET /` | `SAYC` |
| `theirSystem` | Bidding system the opponents play, from `readsSystems` in `GET /` | `MortyAI` |
| `ourCarding` | Our opening-lead carding, from `cardings` in `GET /` (see below) | `STANDARD-35` |
| `theirCarding` | The opponents' carding. Accepted, but it changes nothing yet: BEN reads every lead with one rule table | `GIB-BBO` |
| `playEngine` | BEN's own parameter: the card-play engine, from `playEngines` in `GET /`. `BEN` is BEN's own play, `BENCB` cardbot's | `BENCB` |
| `board` | Board number, for the logs (`dealno` is the older name) | `7` |
| `details` | Include extended information | `true` |

The four system and carding parameters and `playEngine` apply to one request only; without them the
server plays what it was started with. They are accepted on `/bid`, `/lead`, `/play`, `/explain` and
`/explain_auction`. Names are compared without regard to case, and the old names listed under
`aliases` in `GET /` are still accepted. A name the server does not know is answered with `400` and
an `error` naming it.

| Carding | Opening-lead pips |
|---------|-------------------|
| `STANDARD` | Top of touching honours, 2nd highest from a weak suit, 4th best from an honour, against notrump and suit contracts |
| `STANDARD-35` | As `STANDARD` against notrump, 1st/3rd/5th best against suit contracts |
| a system name | The carding that goes with that system, which today is the start-up rule (`lead_from_pips_nt` / `lead_from_pips_suit`) |

### Bid Encoding in `ctx`

| Bid | Encoding |
|-----|----------|
| Pass | `--` or `Pa` |
| Double | `Db` |
| Redouble | `Rd` |
| 1C-7N | As-is: `1C`, `2H`, `3N`, etc. |

---

## Endpoints

### `/` - Server Capabilities

Returns the systems and cardings a request may name, and what the server plays without them
(the Seat Robot API's capability list). The names come from `src/config/systems.conf`.

```json
{
  "name": "BEN 21GF",
  "engine": "BEN", "version": "0.9.0.12",
  "default_model": "BEN 0.9.0.12 BEN-21GF",
  "cc": true, "carding": true,
  "playsSystems": ["BEN-21GF", "GIB-BBO", "SAYC"],
  "readsSystems": ["BEN-21GF", "GIB-BBO", "SAYC", "Brill", "GIB-21GF", "MortyAI", "Jethro", "Tenace",
                   "BBA-21GF", "BBA-ZBridge", "BBA-Sayc", "LIA-21GF", "WBridge5-Sayc", "BRL-Sayc",
                   "Meadowlark", "QPlus-21GF", "Shark-Sayc", "MicroBridge", "Robo-Sayc", "Natural", "BlueChip-Sayc"],
  "cardings": ["BEN-21GF", "GIB-BBO", "SAYC", "Brill", "...", "STANDARD", "STANDARD-35"],
  "defaults": {"ourSystem": "BEN-21GF", "theirSystem": "BEN-21GF", "ourCarding": "STANDARD-35",
               "theirCarding": "BEN-21GF", "playEngine": "BEN"},
  "aliases": {"21GF": "BEN-21GF", "21GF-GIB": "GIB-BBO", "BRILL:OWN": "Brill", "BEN:LIA-21GF": "LIA-21GF",
              "Pidgin": "Natural", "...": "..."},
  "playEngines": {"BEN": "BEN's own card play: ...", "BENCB": "cardbot (bridge-bot BeliefNet worlds) plays the cards, ..."}
}
```

A system is named after its BBA convention card (`BBA/CC/<name>.bbsa`), the names Brill's Match
Control sends for each opponent. Robots BEN has no network for are read with the nearest one
(`src/config/systems.conf` says which); BEN cannot play a system it only reads. `aliases` are the
old names (`21GF-GIB`, `21GF`, `BEN:...`, `<ENGINE>:OWN`), each with the name it stands for; they
are kept for one release.

`playEngines` lists the card-play engines a request may choose with `playEngine`. `BENCB` is listed
only when the server has loaded cardbot (`[cardbot]` in the configuration; `cardbot_default = False`
loads it but plays `BEN` unless a request asks for `BENCB`). Both bid the same way when given the same `ourSystem`; a request without one
gets the configuration's default (BEN-21GF for `default_api.conf`, GIB-BBO for `BENCB.conf`).
A server started with `--config config/BENCB.conf` plays `BENCB` by default: GIB-BBO bidding (GIB 2/1 as on BBO), and cardbot for the opening lead and every card, with PIMC off.

`default_model` is the `model` that `/bid`, `/lead` and `/play` answers carry: the play engine, BEN's
version and the system played, each the request's choice or else the default
(`BENCB 0.9.0.12 GIB-BBO` for `playEngine=BENCB&ourSystem=21GF-GIB`). `cc`, `carding` and `samples` say that the requests below are served.

**The session (`preferred`).** A caller may name the session it is about to play:
`/?eventType=daily|match&event=...&partner=...&opponents=...`. The answer is then the same, plus
`preferred`: the systems and cardings BEN would like for it (Seat Robot API section 4). By default
these are the server's own `ourSystem` and `ourCarding`, and for `theirSystem` and `theirCarding` the
system in `systems.conf` that the opponents' name names: the system itself (`MortyAI`) or the one
system starting with `<name>-` (`BEN` -> `BEN-21GF`). `config/preferred.conf` changes that: an
`[opponents]` section (opponent name = system) for robots whose card does not follow from their name,
and `[daily]` / `[match]` sections with names per parameter, which win. A name BEN does not list is
left out. A plain `/` has no `preferred`.

### `/cc` - Convention Card

`GET /cc?system=<name>` returns the BBA convention card (`.bbsa`, `text/plain`) of a system from
`playsSystems`; without `system`, the default `ourSystem`'s. The file is the `cc` of that system in
`src/config/systems.conf`. A system BEN does not play is a `404` with a JSON `error`.

### `/carding` - Leads and Signals

`GET /carding?carding=<name>` returns BEN's leads and signals as JSON, in the shape of the Seat Robot
API's carding files, for a name from `cardings` (default: the default `ourCarding`). `STANDARD` and
`STANDARD-35` describe their own pip rules; a system name describes the server's
`lead_from_pips_nt`/`lead_from_pips_suit`. The description is generated from the rules in
`carding.select_right_card`, so it follows a change to them. A field BEN has no rule for is `null`. An unknown
name is a `404` with a JSON `error`.

```json
{
  "carding": "STANDARD-35",
  "leads": {
    "suit":    {"fromAK": "ace", "touchingHonours": "top", "length": "thirdFifth", "fromDoubleton": "top", "...": "..."},
    "notrump": {"fromAK": null, "touchingHonours": "top", "length": "fourthBestFromHonours", "...": "..."}
  },
  "signals": {"onPartnersLead": {"suit": "none", "notrump": "none"}, "...": "..."},
  "reads": {"honourLeads": null, "lengthLeads": null, "attitude": false, "count": false}
}
```

### `/bid` - Get Bid Recommendation

Returns the recommended bid for a given hand and auction state.

**Parameters:**

| Parameter | Required | Description |
|-----------|----------|-------------|
| `hand` | Yes | Your hand in PBN format |
| `seat` | Yes | Your position (N/E/S/W) |
| `dealer` | Yes | Dealer position (N/E/S/W) |
| `vul` | Yes | Table vulnerability: `None`, `NS`, `EW` or `All` |
| `ctx` | Yes | Current auction (can be empty for opening) |
| `details` | No | Include candidates/samples if `true` |
| `matchtype` | No | `MP` for matchpoint scoring (`tournament` is accepted as an older name) |

**Example Request:**
```
GET /bid?hand=AK97543.K.T3.AK7&seat=S&dealer=N&vul=&ctx=----&matchtype=MP
```

**Response:**
```json
{
  "bid": "1S",
  "who": "NN",
  "quality": "Good",
  "candidates": [
    {"call": "1S", "insta_score": 0.998}
  ],
  "hcp": [9.2, 7.3, 6.5],
  "shape": [1.9, 4.0, 3.7, 3.3, ...]
}
```

---

### `/bids` - List All Possible Bids

Returns all possible bids for an auction context with their meanings from the bidding system.

**Parameters:**

| Parameter | Required | Description |
|-----------|----------|-------------|
| `ctx` | Yes | Current auction |
| `file_us` | No | Convention card file for our side |
| `file_them` | No | Convention card file for opponents |

**Example Request:**
```
GET /bids?ctx=1N--
```

**Response:**
```json
[
  {"bid": "2C", "description": "Stayman"},
  {"bid": "2D", "description": "Transfer to hearts"},
  {"bid": "2H", "description": "Transfer to spades"},
  ...
]
```

---

### `/lead` - Get Opening Lead

Returns the recommended opening lead after the auction.

**Parameters:**

| Parameter | Required | Description |
|-----------|----------|-------------|
| `hand` | Yes | Your hand in PBN format |
| `seat` | Yes | Your position (N/E/S/W) |
| `dealer` | Yes | Dealer position |
| `vul` | Yes | Table vulnerability: `None`, `NS`, `EW` or `All` |
| `ctx` | Yes | Complete auction |
| `details` | No | Include candidates/samples if `true` |

**Example Request:**
```
GET /lead?hand=KJ53.KJ7.AT92.K5&seat=E&dealer=N&vul=NS&ctx=1N--3N------&details=true
```

North opened 1NT and declares 3NT, so East is on lead. Without `details=true` only
`card`, `who` and `quality` are returned.

**Response:**
```json
{
  "card": "S3",
  "who": "Simulation (IMP)",
  "quality": "0.8635",
  "hcp": [8.8, 0.5, 15.4],
  "shape": [2.6, 2.9, 3.3, 4.2, 3.2, 3.7, 2.9, 3.2, 3.2, 3.4, 3.0, 3.4],
  "candidates": [
    {"card": "Sx", "insta_score": 0.415, "p_make_contract": 0.23, "expected_score_imp": 0.57, "msg": ""},
    {"card": "DT", "insta_score": 0.372, "p_make_contract": 0.22, "expected_score_imp": 0.19, "msg": ""},
    {"card": "Dx", "insta_score": 0.08, "p_make_contract": 0.2, "expected_score_imp": -0.13, "msg": ""},
    {"card": "Hx", "insta_score": 0.054, "p_make_contract": 0.18, "expected_score_imp": -0.64, "msg": ""}
  ],
  "samples": [...]
}
```

---

### `/play` - Get Card to Play

Returns the recommended card to play during the card play phase.

**Parameters:**

| Parameter | Required | Description |
|-----------|----------|-------------|
| `hand` | Yes | Your hand in PBN format |
| `dummy` | Yes | Dummy's hand in PBN format |
| `seat` | Yes | Your position (N/E/S/W) |
| `dealer` | Yes | Dealer position |
| `vul` | Yes | Table vulnerability: `None`, `NS`, `EW` or `All` |
| `ctx` | Yes | Complete auction |
| `played` | Yes | Cards played so far (concatenated) |
| `details` | No | Include candidates/samples if `true` |
| `format` | No | `true` if cards are in PBN trick format |

**Example Request:**
```
GET /play?hand=AK97543.K.T3.AK7&dummy=QJ8.A95.K652.T42&seat=S&dealer=S&vul=&ctx=1S--4S------&played=DQD2D4
```

South opens 1♠ and plays 4♠; West led the ♦Q, dummy and East followed, and South
plays to the trick. Hand, dummy and played cards must be one possible deal: a card
in both hand and dummy, or played twice, is answered with a 400 error.

**Response:**
```json
{
  "card": "D3",
  "who": "Simulation",
  "quality": "Good",
  "player": 3,
  "matchpoint": false,
  "candidates": [...],
  "samples": [...]
}
```

**Note:** The `player` field indicates the position relative to declarer:
- `0` = LHO (Left Hand Opponent)
- `1` = Dummy
- `2` = RHO (Right Hand Opponent)
- `3` = Declarer

---

### `/samples` - The Worlds the Sampler Deals

**URL**: `GET /samples`

The parameters of `/bid`, `/lead` or `/play` for the same seat, plus `count` (1 to 500). The
position follows from them: an open auction is a bid, a finished one with no card played the opening
lead, otherwise play (`dummy` required, asked on the seat's turn, as declarer when playing from dummy).
Answers up to `count` deals from BEN's sampler: its auction sampler for a bid or the lead, its play
sampler (as `/play` would roll out) for play. Where CardBot plays the card (`playEngine=BENCB`, or a config with
`[cardbot]` on) the play worlds are CardBot's own, the likeliest first, at most its `worlds` setting (200); for a
forced card, where CardBot draws none, they are BEN's. Nothing is played.

```json
{
  "position": "bid", "seat": "N", "requested": 20, "count": 20,
  "samples": [ { "deal": "N:AKQ5.KJ4.A73.K82 T98x.Q7x.Jxx.QJx ...", "weight": 0.97 } ],
  "model": "BEN 0.9.0.12 BEN-21GF"
}
```

Each `deal` is a PBN deal string with every hand's original 13 cards. Cards BEN does not tell apart
(7 and lower) are `x`, except the seat's own and dummy's cards and the cards already played. `weight`
is the auction's fit for the deal (BEN's bidding score). CardBot's worlds show every card, and their `weight` is the
world's share of all the worlds CardBot drew.

---

### `/claim` - Verify a Claim

Verifies whether a claim of a certain number of tricks is valid.

**Parameters:**

| Parameter | Required | Description |
|-----------|----------|-------------|
| `tricks` | Yes | Number of tricks claimed |
| `hand` | Yes | Your hand in PBN format |
| `dummy` | Yes | Dummy's hand in PBN format |
| `seat` | Yes | Your position (N/E/S/W) |
| `dealer` | Yes | Dealer position |
| `vul` | Yes | Table vulnerability: `None`, `NS`, `EW` or `All` |
| `ctx` | Yes | Complete auction |
| `played` | Yes | Cards played so far |

**Example Request:**
```
GET /claim?tricks=10&hand=AK97.K.T3.AK7&dummy=QJ87.A95.K63.T42&seat=S&dealer=N&vul=&ctx=4S------&played=...
```

**Response:**
```json
{
  "tricks": 10,
  "result": "Contract: 4S Accepted declarers claim of 10 tricks"
}
```

---

### `/autoplay` - Auto-Play Complete Board

Plays a complete board with BEN handling all 4 positions for bidding and card play.

**Parameters:**

| Parameter | Required | Description |
|-----------|----------|-------------|
| `deal` | Yes | PBN deal string (4 hands space-separated) |
| `board` | No | Board number 1-16 for dealer/vul (default: 1) |
| `dealer` | No | Override dealer (N/E/S/W) |
| `vul` | No | Override vulnerability: `None`, `NS`, `EW` or `All` (`Both` also accepted) |

**Example Request:**
```
GET /autoplay?deal=862.62.AQT52.A96 AQJT9.Q875.97.K7 7543.AT943.8.JT8 K.KJ.KJ643.Q5432&board=5
```

**Response:**
```json
{
  "deal": "862.62.AQT52.A96 AQJT9.Q875.97.K7 7543.AT943.8.JT8 K.KJ.KJ643.Q5432",
  "dealer": "N",
  "vulnerability": "N-S",
  "auction": ["1D", "1S", "2H", "PASS", "4H", "PASS", "PASS", "PASS"],
  "contract": "4H",
  "declarer": "S",
  "tricks": 10,
  "score": 420,
  "ns_score": 420,
  "play": ["S2", "SA", "S3", "SK", ...],
  "elapsed": 45.23
}
```

---

### `/contract` - Predict Contract

Predicts the likely contract given two hands (for partnership simulation).

**Parameters:**

| Parameter | Required | Description |
|-----------|----------|-------------|
| `hand` | Yes | First hand in PBN format |
| `dummy` | Yes | Second hand in PBN format |
| `seat` | Yes | Position of first hand |
| `vul` | Yes | Table vulnerability: `None`, `NS`, `EW` or `All` |

**Response:**
```json
{
  "3N": {
    "score": 0.85,
    "Tricks": [9, 10],
    "Percentage": [0.45, 0.35]
  },
  "4H": {
    "score": 0.12,
    "Tricks": [10],
    "Percentage": [0.80]
  }
}
```

---

### `/explain` - Explain an Auction Without a Hand

What each call of an auction means, each side's calls in that side's system (Seat Robot API
draft; `GET /` says `"explain": true`).

**Parameters:**

| Parameter | Required | Description |
|-----------|----------|-------------|
| `seat` | Yes | The seat whose side plays `ourSystem` (N, E, S, W) |
| `dealer` | Yes | Dealer (N, E, S, W) |
| `ctx` | No | The auction, as on `/bid` (`--` pass, `Db` double, `Rd` redouble); empty gives no calls |
| `vul` | No | Vulnerability, as on `/bid` |
| `ourSystem`, `theirSystem` | No | System names from `GET /`; the server's defaults if missing |

**Example Request:**
```
GET /explain?seat=E&dealer=N&vul=None&ctx=1NDb&ourSystem=SAYC&theirSystem=GIB-BBO
```

**Example Response:** one entry per call, in the order of the auction
```json
{ "calls": [
  { "explanation": "S=2-5,H=2-5,D=2-5,C=2-5,HCP=15-17,Total=15+,BAL :: NT style", "alert": false },
  { "explanation": "S=0+,H=0+,D=0+,C=0+,HCP=11+,Total=11+,ART :: Multi-Landy, 4M-5m", "alert": true }
] }
```

`explanation` is the same text `/bid` sends: the draft robot standard
(<https://brill.aalborgdata.dk/explanation-standard.html>), `<ranges> :: <readable text>`. The
ranges describe the bidder's whole hand as shown so far (all four suits, `HCP`, `Total`, then
WBF flags such as `ART`, `TRF`, `F1`, `FG`, `BAL`, and `Stop_H=1`, `KC=0 OR KC=3`); the readable
text is BBA's meaning of the call, left out with the ` :: ` when it has none. An illegal auction,
a missing seat or dealer, or an unknown system is a `400` with an `error`.

---

### `/explain_auction` - Explain Full Auction

Returns explanations for all bids in an auction.

**Parameters:**

| Parameter | Required | Description |
|-----------|----------|-------------|
| `ctx` | Yes | Complete auction to explain |

---

## Response Fields

### Common Response Fields

| Field | Description |
|-------|-------------|
| `bid` / `card` | The recommended action |
| `who` | Algorithm that made the decision (NN, Simulation, etc.) |
| `quality` | Confidence level (Good, Fair, etc.) |
| `candidates` | Alternative options with scores |
| `samples` | Sample hands generated for analysis. Only the first `sample_hands_for_review` of them (a config setting, 20 by default) are returned, so `len(samples)` is not the number of samples the decision was made on (that can be larger). Use `GET /samples` to ask the sampler for more deals |
| `hcp` | HCP distribution estimates |
| `shape` | Shape distribution estimates |
| `model` | `/bid`, `/lead` and `/play`: the play engine, build and system that answered (see `default_model` in `GET /`) |

### Candidate Fields

| Field | Description |
|-------|-------------|
| `call` / `card` | The bid or card |
| `insta_score` | Neural network score |
| `expected_tricks_sd` | Expected tricks from simulation |
| `p_make_contract` | Probability of making contract |
| `expected_score_sd` | Expected score from simulation |

---

## Error Handling

All endpoints return HTTP 400 with an error message on failure:

```json
{
  "error": "An error occurred: Invalid hand format"
}
```

Rate limiting is enforced (default: 10000/hour, 100/minute). When exceeded:

```json
{
  "error": "Rate limit exceeded. Please try again later.",
  "limit": "100 per 1 minute"
}
```

---

## Usage Examples

### Complete Bidding Sequence

```python
import requests

BASE = "http://localhost:8085"

# North opens
r = requests.get(f"{BASE}/bid", params={
    "hand": "AKQ.KQJ.AT98.KQ2",
    "seat": "N", "dealer": "N", "vul": "", "ctx": ""
})
print(r.json()["bid"])  # "2C" (strong)

# East passes
r = requests.get(f"{BASE}/bid", params={
    "hand": "432.432.432.6543",
    "seat": "E", "dealer": "N", "vul": "", "ctx": "2C"
})
print(r.json()["bid"])  # "PASS"
```

### Getting Opening Lead

```python
r = requests.get(f"{BASE}/lead", params={
    "hand": "KJ53.KJ7.AT92.K5",
    "seat": "E",
    "dealer": "N",
    "vul": "NS",
    "ctx": "2C--2D--2N--3N------"
})
print(r.json()["card"])  # e.g., "S3"
```

---

## Integration with Other Systems

The BEN API is designed to be stateless - you must provide all game state information with each request. This makes it easy to integrate with:

- Online bridge platforms (as a robot player)
- Training tools (hint systems)
- Analysis tools (post-game review)
- Tournament directors (claim verification)

