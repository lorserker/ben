"""
Per-request bidding systems and carding for the API (the Seat Robot API's
ourSystem / theirSystem / ourCarding / theirCarding parameters).

A server plays what it was started with. These parameters override that for one
request only, so one gameapi process can sit at tables with different opponents.
The overrides are applied to a shallow copy of the shared Models, never to the
shared object, because the API serves several requests at once.

What can change per request:
- ourSystem: the bidding and bidding-info networks used for us and partner, and
  our BBA convention card.
- theirSystem: the network used to model the opponents' bidding, and their BBA card.
- ourCarding: the rule for which pip BEN leads (see carding.select_right_card).
- theirCarding: accepted, but BEN reads every opening lead with one fixed table
  (openinglead.validate_lead) and has no signalling logic, so it changes nothing yet.
- playEngine: BEN's own card play, or cardbot's (see ENGINES). BEN's own parameter, not
  the Seat Robot API's.

Names are compared without regard to case, and old names are accepted as aliases.
"""
import copy
import os
from configparser import ConfigParser

from nn.models_tf2 import Bidder, BidInfo
from nn.model_path_provider import IsolatedModelPathProvider, find_best_temp_drive

# Opening-lead pip rules (lead_from_pips_nt, lead_from_pips_suit) for each carding name
CARDINGS = {
    "STANDARD": ("24", "24"),       # 4th best from an honour, 2nd highest from a weak suit
    "STANDARD-35": ("24", "135"),   # as STANDARD, but 3rd/5th best against suit contracts
}

PARAMETERS = ("ourSystem", "theirSystem", "ourCarding", "theirCarding")

# Card-play engines a request may choose with playEngine. Both bid alike; they differ in the play.
ENGINES = {
    "BEN": "BEN's own card play: neural network and double dummy, with PIMC/ACE as configured",
    "BENCB": "cardbot (bridge-bot BeliefNet worlds) plays the cards, scored by BEN, as [cardbot] says",
}


def play_engines(models):
    """The engines this server can play: BENCB only when cardbot is loaded."""
    return [name for name in ENGINES if name == "BEN" or getattr(models, "cardbot", None) is not None]


def default_engine(models):
    return "BENCB" if getattr(models, "use_cardbot", False) else "BEN"


def apply_play_engine(models, name):
    """Switch a request's copy of models to the engine named (None: the server's default). Returns
    the engine's name. Raises UnknownName for an engine this server cannot play."""
    name = (name or "").strip().upper() or default_engine(models)
    if name not in play_engines(models):
        raise UnknownName(f"Unknown playEngine '{name}'. This server plays: {', '.join(play_engines(models))}")
    if name == default_engine(models):
        return name
    sides = getattr(models, "cardbot_sides", {})
    for side in ("declaring", "defending", "lead"):
        on = name == "BENCB" and sides.get(side, False)
        setattr(models, f"cardbot_use_{side}", on)
        if on and side != "lead":
            # cardbot replaces PIMC/ACE on its sides
            setattr(models, f"pimc_use_{side}", False)
            setattr(models, f"ace_use_{side}", False)
    models.use_cardbot = name == "BENCB"
    return name

# The Seat Robot API's lead fields (GET /carding) for each pip rule of carding.select_right_card.
# The network picks the lead at 32-card resolution (AKQJT98x); these rules choose the small card.
LEAD_RULES = {
    # lead_pip_24: Tx -> T, Hx -> top, three cards -> top if the top two touch, else the second,
    # four or more -> the second without an honour, the fourth best with one
    "24": {"length": "fourthBestFromHonours", "secondFromNothing": True, "fromDoubleton": "top",
           "fromThreeSmall": "middle", "fromFourSmall": "second", "fromFiveSmall": "second", "fromHxx": "second"},
    # lead_pip_135: top from a doubleton, 3rd best from three or four cards, 5th best from five or more
    "135": {"length": "thirdFifth", "secondFromNothing": False, "fromDoubleton": "top",
            "fromThreeSmall": "lowest", "fromFourSmall": "asLength", "fromFiveSmall": "asLength", "fromHxx": "lowest"},
    # Notrump only: top from a doubleton, the second highest without an honour (Q or better), else lowest
    "attitude": {"length": "attitude", "secondFromNothing": True, "fromDoubleton": "top",
                 "fromThreeSmall": "middle", "fromFourSmall": "second", "fromFiveSmall": "second", "fromHxx": "lowest"},
}


def carding_description(name, lead_from_pips_nt, lead_from_pips_suit):
    """GET /carding: BEN's leads and signals in the Seat Robot API's shape, from the pip rules
    BEN actually applies. A field BEN has no rule for is None ("not said")."""
    def leads(rule, suit_contract):
        fields = dict(LEAD_RULES.get(rule) or {"length": "arbitrary"})
        if rule == "attitude" and suit_contract:
            # select_right_card has no attitude rule against a suit: the pip is random
            fields = {"length": "arbitrary"}
        fields["touchingHonours"] = "top"
        fields["fromAK"] = "ace" if suit_contract else None
        return fields
    no_signal = {"suit": "none", "notrump": "none"}
    return {
        "carding": name,
        "leads": {"suit": leads(lead_from_pips_suit, True), "notrump": leads(lead_from_pips_nt, False)},
        "signals": {
            "onPartnersLead": no_signal, "onDeclarersLead": no_signal, "discards": no_signal,
            "attitude": None, "count": None, "trumpSignal": "none",
            "countOnKingQueenLead": False, "suitPreferenceOnAceLead": False, "suitPreferenceWhenGivingRuff": False,
        },
        "reads": {"honourLeads": None, "lengthLeads": None, "attitude": False, "count": False},
        "source": "BEN src/carding.py select_right_card, with lead_from_pips_nt = "
                  f"{lead_from_pips_nt} and lead_from_pips_suit = {lead_from_pips_suit}",
        "notes": [
            "The network chooses the lead at 32-card resolution (AKQJT98x); the pip rules choose the "
            "card only when it picks a small one, and an honour is led from the top of its sequence.",
            "A trump lead is the lowest pip. BEN plays no signals: its other cards are chosen by the "
            "play engine, and it reads no signals from partner.",
        ],
    }


class UnknownName(ValueError):
    """A request named a system or carding this server does not know (answered with 400)."""


class System:
    def __init__(self, name, cc, plays, bidder_model, info_model, aliases=()):
        self.name = name        # as systems.conf spells it; looked up in upper case
        self.aliases = aliases
        self.cc = cc
        self.plays = plays
        self.bidder_model = bidder_model
        self.info_model = info_model


class Systems:
    def __init__(self, systems, defaults):
        self.systems = systems      # by upper-case name
        self.defaults = defaults
        self.aliases = {}           # upper-case old name -> upper-case name
        for key, system in systems.items():
            for alias in system.aliases:
                if alias.upper() in systems or alias.upper() in self.aliases or alias.upper() in CARDINGS:
                    raise ValueError(f"System {system.name}: alias {alias} is already a name")
                self.aliases[alias.upper()] = key

    def resolve(self, name):
        """The upper-case key of a system name or alias ("" for none)."""
        name = (name or "").strip().upper()
        return self.aliases.get(name, name)

    def display_name(self, name):
        """A system name or alias as GET / lists it (the name unchanged if unknown)."""
        system = self.systems.get(self.resolve(name))
        return system.name if system is not None else (name or "").strip().upper()

    @classmethod
    def load(cls, filename, configuration, models, base_path, verbose=False):
        """Load every system in filename. Networks the startup models already use are
        shared rather than loaded twice."""
        def key(path):
            return os.path.normcase(os.path.normpath(os.path.join(base_path, path)))

        bidder_path = configuration.get('bidding', 'bidder')
        opponent_path = configuration.get('bidding', 'opponent', fallback='none')
        if opponent_path == 'none':
            opponent_path = bidder_path
        loaded = {
            key(bidder_path): models.bidder_model,
            key(configuration.get('bidding', 'info')): models.binfo_model,
        }
        # Only a different path adds an opponent entry: with the same path the startup
        # models share one network, and the bidder entry must not be overwritten
        loaded.setdefault(key(opponent_path), models.opponent_model)
        opponent_info_path = configuration.get('bidding', 'opponent_info', fallback=None)
        if opponent_info_path and getattr(models, 'opponent_binfo_model', None) is not None:
            loaded[key(opponent_info_path)] = models.opponent_binfo_model
        alert_supported = configuration.getboolean('bidding', 'alert_supported', fallback=False)
        path_provider = IsolatedModelPathProvider(
            base_temp_storage_path=find_best_temp_drive(temp_subdir_name="BEN_model_temp_storage"))

        def load_model(path, make):
            if key(path) not in loaded:
                loaded[key(path)] = make(path_provider.get_path(os.path.join(base_path, path)))
            return loaded[key(path)]

        conf = ConfigParser()
        if not conf.read(filename):
            raise FileNotFoundError(f"System list not found: {filename}")
        systems = {}
        for name in conf.sections():
            section = conf[name]
            # A system BBA has no card for (a strong pass) has no cc: its calls are not explained
            cc = os.path.join(base_path, section['cc']) if section.get('cc') else None
            if cc and not os.path.isfile(cc):
                raise FileNotFoundError(f"System {name}: convention card not found: {cc}")
            plays = section.getboolean('plays', fallback=False)
            bidder_model = load_model(section['bidder'], lambda p: Bidder('bidder', p, alert_supported=alert_supported))
            # A system we only read can still have an info network: sampling uses it for the opponents
            info_model = load_model(section['info'], BidInfo) if 'info' in section else None
            if plays and info_model is None:
                raise ValueError(f"System {name}: a system BEN plays needs an info network")
            aliases = tuple(a.strip() for a in section.get('aliases', '').split(',') if a.strip())
            systems[name.upper()] = System(name, cc, plays, bidder_model, info_model, aliases)
        path_provider.release()     # every network is loaded: the temporary copies can go

        # The names of what the server plays when a request does not say
        def find(path, cc):
            for system in systems.values():
                if system.bidder_model is loaded.get(key(path)) and key(system.cc or '') == key(cc or ''):
                    return system.name
            return None
        defaults = {
            "ourSystem": find(bidder_path, configuration.get('models', 'bba_our_cc', fallback=None)),
            "theirSystem": find(opponent_path, configuration.get('models', 'bba_their_cc', fallback=None)),
        }
        pips = (models.lead_from_pips_nt, models.lead_from_pips_suit)
        defaults["ourCarding"] = next((name for name, rule in CARDINGS.items() if rule == pips), defaults["ourSystem"])
        defaults["theirCarding"] = defaults["theirSystem"]
        defaults = {k: v for k, v in defaults.items() if v is not None}
        if verbose:
            print(f"Loaded {len(systems)} systems, defaults {defaults}")
        return cls(systems, defaults)

    def capabilities(self):
        """The GET / body: the names a caller may send, and what is played without them."""
        return {
            "playsSystems": [s.name for s in self.systems.values() if s.plays],
            "readsSystems": [s.name for s in self.systems.values()],
            "cardings": [s.name for s in self.systems.values()] + list(CARDINGS),
            "defaults": self.defaults,
            "aliases": {alias: self.systems[key].name for key, system in self.systems.items() for alias in system.aliases},
        }

    def opponents_card(self, opponents):
        """The system the opponents' name names: the system itself or its alias ("MortyAI",
        "Pidgin"), else the one system whose name starts with "<name>-" ("BEN" -> BEN-21GF).
        None when there is none, or several."""
        name = (opponents or "").strip()
        if not name:
            return None
        if self.resolve(name) in self.systems:
            return self.display_name(name)
        prefixed = [s.name for s in self.systems.values() if s.name.upper().startswith(name.upper() + "-")]
        return prefixed[0] if len(prefixed) == 1 else None

    def preferred(self, event_type, opponents, conf=None):
        """GET / `preferred` for a session (Seat Robot API section 4, "The session you are asked
        about"): what this server would like to play and read the opponents with. Built up in order,
        a later step winning: our own defaults (ourSystem, ourCarding); theirSystem and theirCarding
        the system the opponents' name names (opponents_card); the [<event_type>] section of
        preferred.conf; its [opponents] section, opponent name = system. A name this server does
        not list for its parameter is dropped, so `preferred` never names one a request would be
        refused for."""
        result = {k: v for k, v in self.defaults.items() if k in ("ourSystem", "ourCarding")}
        card = self.opponents_card(opponents)
        if conf is not None and opponents and conf.has_section("opponents"):
            for name, value in conf.items("opponents"):
                if name.strip().upper() == opponents.strip().upper() and value.strip():
                    card = value.strip()
        if card:
            result["theirSystem"] = card
            result["theirCarding"] = card
        if conf is not None and event_type and conf.has_section(event_type.strip().lower()):
            for key, value in conf.items(event_type.strip().lower()):
                match = next((p for p in PARAMETERS if p.lower() == key.strip().lower()), None)
                if match and value.strip():
                    result[match] = value.strip()

        capabilities = self.capabilities()
        listed = {
            "ourSystem": capabilities["playsSystems"],
            "theirSystem": capabilities["readsSystems"],
            "ourCarding": capabilities["cardings"],
            "theirCarding": capabilities["cardings"],
        }
        answer = {}
        for key in PARAMETERS:
            if key not in result:
                continue
            spelled = self.display_name(result[key]) if self.resolve(result[key]) in self.systems else result[key].upper()
            if any(spelled.upper() == name.upper() for name in listed[key]):
                answer[key] = next(name for name in listed[key] if name.upper() == spelled.upper())
        return answer

    def carding(self, name, models):
        """GET /carding for one of the names capabilities() lists as cardings (default: ourCarding).
        None for a name this server does not know. A system name keeps the server's own pip rules,
        as for_request does."""
        name = self.resolve(name or self.defaults.get("ourCarding", ""))
        if name in CARDINGS:
            return carding_description(name, *CARDINGS[name])
        if name in self.systems:
            return carding_description(self.systems[name].name, models.lead_from_pips_nt, models.lead_from_pips_suit)
        return None

    def convention_card(self, name):
        """GET /cc: the path of the BBA card of a system BEN plays (default: ourSystem), or None."""
        system = self.systems.get(self.resolve(name or self.defaults.get("ourSystem", "")))
        return system.cc if system is not None and system.plays else None

    def for_request(self, models, args):
        """A copy of models with this request's systems and carding. Raises UnknownName,
        naming the parameter, for a name this server does not know."""
        requested = {p: self.resolve(args.get(p, "")) for p in PARAMETERS}
        if not any(requested.values()):
            return copy.copy(models)
        request_models = copy.copy(models)

        if requested["ourSystem"]:
            system = self._system("ourSystem", requested["ourSystem"], must_play=True)
            request_models.bidder_model = system.bidder_model
            request_models.binfo_model = system.info_model
            request_models.bba_our_cc = system.cc
            if not system.cc:
                # No card for our calls, so BBA can't take part
                request_models.use_bba = False
                request_models.consult_bba = False
                request_models.use_bba_rollout = False
                request_models.use_bba_to_count_aces = False
        if requested["theirSystem"]:
            system = self._system("theirSystem", requested["theirSystem"], must_play=False)
            request_models.opponent_model = system.bidder_model
            request_models.opponent_binfo_model = system.info_model
            if system.cc:   # else BBA keeps reading them with the server's own card
                request_models.bba_their_cc = system.cc
        for parameter in ("ourCarding", "theirCarding"):
            name = requested[parameter]
            if name and name not in CARDINGS and name not in self.systems:
                raise UnknownName(f"Unknown {parameter} '{args.get(parameter)}'. This server knows: {', '.join(self.capabilities()['cardings'])}")
        if requested["ourCarding"] in CARDINGS:
            request_models.lead_from_pips_nt, request_models.lead_from_pips_suit = CARDINGS[requested["ourCarding"]]
        return request_models

    def _system(self, parameter, name, must_play):
        system = self.systems.get(name)
        if system is None or (must_play and not system.plays):
            names = [s.name for s in self.systems.values() if s.plays or not must_play]
            raise UnknownName(f"Unknown {parameter} '{name}'. This server {'plays' if must_play else 'reads'}: {', '.join(names)}")
        return system
