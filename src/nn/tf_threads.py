"""Limit the number of CPU threads TensorFlow uses for one model call.

By default TensorFlow spreads every call over all cores. That is fine for a
single BEN on a machine, but several servers on the same machine then compete
for the cores and burn CPU without getting faster.
"""

import os
import sys

import tensorflow as tf

ENV_NAME = 'TF_NUM_INTRAOP_THREADS'


def configure_tf_threads(configuration):
    """Apply tf_max_threads from [models]. 0 (or missing) keeps TensorFlow's default.

    Call it before the first model is loaded: TensorFlow creates its thread pool
    then, and refuses to change the size afterwards. The setting is for the whole
    process. If TF_NUM_INTRAOP_THREADS is set in the environment it wins, so one
    server can be given another limit without editing a shared config file.
    """
    if os.environ.get(ENV_NAME, '').strip():
        print(f"TensorFlow max threads {os.environ[ENV_NAME]} (from {ENV_NAME})")
        return
    max_threads = configuration.getint('models', 'tf_max_threads', fallback=0)
    if max_threads <= 0:
        return
    try:
        tf.config.threading.set_intra_op_parallelism_threads(max_threads)
    except RuntimeError as ex:
        # Only speed is affected, so carry on with the default
        sys.stderr.write(f"tf_max_threads = {max_threads} not applied: {ex}\n")
        return
    print(f"TensorFlow max threads {max_threads}")
