"""The 560 hand shapes (suit lengths spades, hearts, diamonds, clubs adding up to 13), in one
fixed order, for the shape-pattern head of the belief network (trained by
scripts/training/bidding_info/belief_nn_keras.py) and for the sampler that reads it.

The order is part of the trained model: index i of the head is SHAPE_PATTERNS[i]. Never change it.
"""
import numpy as np

N_SUIT_LENGTHS = 14   # 0..13 cards in a suit


def _all_patterns():
    rows = [(s, h, d, 13 - s - h - d)
            for s in range(14) for h in range(14 - s) for d in range(14 - s - h)]
    return np.array(rows, dtype=np.int8)


SHAPE_PATTERNS = _all_patterns()
N_PATTERNS = len(SHAPE_PATTERNS)
assert N_PATTERNS == 560

# lengths (s, h, d, c) -> pattern index, through the key ((s*14 + h)*14 + d)*14 + c
_INDEX = np.full(N_SUIT_LENGTHS ** 4, -1, dtype=np.int16)
_INDEX[((SHAPE_PATTERNS[:, 0].astype(np.int32) * 14 + SHAPE_PATTERNS[:, 1]) * 14 + SHAPE_PATTERNS[:, 2]) * 14
       + SHAPE_PATTERNS[:, 3]] = np.arange(N_PATTERNS, dtype=np.int16)


def pattern_index(lengths):
    """lengths: integer array (..., 4) of suit lengths adding up to 13. Returns the pattern
    indexes (...) as int16; raises when a row is not a 13-card shape."""
    lengths = np.asarray(lengths).astype(np.int32)
    if lengths.shape[-1] != 4:
        raise ValueError(f"pattern_index wants (..., 4) suit lengths, got shape {lengths.shape}")
    key = ((lengths[..., 0] * 14 + lengths[..., 1]) * 14 + lengths[..., 2]) * 14 + lengths[..., 3]
    bad = (lengths < 0).any(axis=-1) | (lengths > 13).any(axis=-1)
    if bad.any():
        raise ValueError(f"suit lengths out of range in {int(bad.sum())} rows")
    index = _INDEX[key]
    if (index < 0).any():
        raise ValueError(f"{int((index < 0).sum())} rows do not add up to 13 cards")
    return index


# Last dimension of each output of a belief model, in the order belief_nn_keras.py builds
# them: hcp (3), shape (12), shape pattern logits (3 x 560), HCP distribution logits (3 x 38)
BELIEF_OUTPUT_DIMS = (3, 12, N_PATTERNS, 38)


def is_belief_dims(dims):
    """True if a model's output last dimensions are those of a belief model."""
    return tuple(dims) == BELIEF_OUTPUT_DIMS


def softmax(logits):
    """Probabilities over the last axis, in float32."""
    z = np.asarray(logits, dtype=np.float32)
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)
