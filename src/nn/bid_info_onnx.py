"""
ONNX Runtime based BidInfo model.
Drop-in replacement for bid_info_tf2.py with faster inference.
"""

import numpy as np
from nn.timing import ModelTimer
from nn.onnx_config import create_session
from nn.shape_patterns import BELIEF_OUTPUT_DIMS, is_belief_dims, softmax


class BidInfo:
    """ONNX-based bidding info model - API compatible with bid_info_tf2.BidInfo"""

    def __init__(self, model_path):
        self.model_path = model_path
        self.session = create_session(model_path)
        self.input_name = self.session.get_inputs()[0].name
        dims = [out.shape[-1] for out in self.session.get_outputs()]
        self.is_belief = is_belief_dims(dims)
        if not self.is_belief and len(dims) != 2:
            raise ValueError(f"{model_path}: a bidding info model has 2 outputs and a belief model "
                             f"4 with last dimensions {BELIEF_OUTPUT_DIMS}, this one has {dims}")

    def _predict(self, x, n_outputs):
        with ModelTimer.time_call('bidinfo'):
            x_input = np.asarray(x, dtype=np.float32)
            names = [out.name for out in self.session.get_outputs()[:n_outputs]]
            return self.session.run(names, {self.input_name: x_input})

    def pred_fun(self, x):
        """
        Run inference on the bid info model.

        Args:
            x: numpy array of shape [batch, seq_len, 193]

        Returns:
            out_hcp_seq: numpy array of shape [batch, seq_len, 3]
            out_shape_seq: numpy array of shape [batch, seq_len, 12]
        """
        results = self._predict(x, 2)
        return results[0], results[1]

    def pred_fun_belief(self, x):
        """As bid_info_tf2.BidInfo.pred_fun_belief."""
        if not self.is_belief:
            raise ValueError(f"{self.model_path} is not a belief model")
        hcp, shape, pattern_logits, hcp_logits = self._predict(x, 4)
        return hcp, shape, softmax(pattern_logits), softmax(hcp_logits)
