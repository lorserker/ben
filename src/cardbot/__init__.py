"""Pure Python + ONNX card-play backend from bridge-bot / cardbot-framework.

Source & training code (Apache-2.0):
  - https://github.com/frigoow/bridge-bot
  - https://github.com/frigoow/cardbot-framework

Combines a distilled FastPolicy MLP (1.7 MB/strain) and a play-history GRU
BeliefNet (7.4 MB/strain) with exact dynamic-programming hidden-hand sampling
(bdraw + multiplicity-preserving deduplication), BEN's bidder/bidinfo models,
and BEN's double-dummy solver. Zero C++ compilation required.

cardbot_role is importable without onnxruntime; the engine loads on first use.
"""

from cardbot.role import cardbot_role

__all__ = ["CardbotConfig", "CardbotEngine", "cardbot_role"]


def __getattr__(name):
    if name in ("CardbotConfig", "CardbotEngine"):
        from cardbot import engine
        return getattr(engine, name)
    raise AttributeError(name)
