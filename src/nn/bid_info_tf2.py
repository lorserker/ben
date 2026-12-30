import numpy as np
import tensorflow as tf
from nn.keras_compat import load_model
from nn.timing import ModelTimer
from nn.tf_guard import tf_lock
from nn.batch_pad import padded_size, pad, unpad
from nn.shape_patterns import BELIEF_OUTPUT_DIMS, is_belief_dims, softmax


class BidInfo:
    """Bidding info model: mean HCP and suit lengths of the three hidden hands.

    A belief model (trained with belief_nn_keras.py) has the same two outputs first,
    plus a distribution over the 560 shapes and over 0-37 HCP for each hidden hand.
    pred_fun returns the first two outputs for both kinds, so a belief model can
    replace a binfo model anywhere; pred_fun_belief returns all four."""

    def __init__(self, model_path):
        self.model_path = model_path
        self.model = self.load_model()
        dims = [out.shape[-1] for out in self.model.outputs]
        self.is_belief = is_belief_dims(dims)
        if not self.is_belief and len(dims) != 2:
            raise ValueError(f"{model_path}: a bidding info model has 2 outputs and a belief model "
                             f"4 with last dimensions {BELIEF_OUTPUT_DIMS}, this one has {dims}")

    def load_model(self):
        return load_model(self.model_path, compile=False)

    @tf.function(input_signature=[tf.TensorSpec(shape=[None, None, None], dtype=tf.float16)])
    def pred_fun_tf(self,x):
        # Ensure that x is a tensor
        input_tensor = tf.convert_to_tensor(x, dtype=tf.float16)
        
        # Perform the model prediction (returns tensors)
        return self.model(input_tensor, training=False)  # Use model call instead of predict

    def _predict(self, x):
        n = len(x)
        with tf_lock:
            with ModelTimer.time_call('bidinfo'):
                outputs = unpad(self.pred_fun_tf(pad(x, padded_size(n))), n)  # Call the tf.function
            return [out.numpy() for out in outputs]  # Convert in this function

    def pred_fun(self, x):
        """out_hcp_seq [batch, seq_len, 3] and out_shape_seq [batch, seq_len, 12]."""
        outputs = self._predict(x)
        return outputs[0], outputs[1]

    def pred_fun_belief(self, x):
        """out_hcp_seq [batch, seq_len, 3], out_shape_seq [batch, seq_len, 12],
        pattern probabilities [batch, seq_len, 3, 560] (order in nn.shape_patterns) and
        HCP probabilities [batch, seq_len, 3, 38]; the hands are LHO, partner, RHO."""
        if not self.is_belief:
            raise ValueError(f"{self.model_path} is not a belief model")
        hcp, shape, pattern_logits, hcp_logits = self._predict(x)
        return hcp, shape, softmax(pattern_logits), softmax(hcp_logits)
