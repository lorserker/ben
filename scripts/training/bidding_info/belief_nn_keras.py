"""Belief network for the hidden hands during the auction: the bidding-info network
(binfo_nn_keras.py) with two distribution heads added.

Same input (x.npy) and the same targets as binfo, read from the same folder:
  hcp_output      (rounds, 3)          expected HCP of LHO, partner, RHO, as (hcp - 10) / 4   (as binfo)
  shape_output    (rounds, 12)         expected suit lengths, as (length - 3.25) / 1.75         (as binfo)
plus, derived from those targets (no new training data needed):
  pattern_output  (rounds, 3, 560)     logits over the 560 hand shapes of each hidden hand
                                       (nn/shape_patterns.SHAPE_PATTERNS gives the order)
  hcp_dist_output (rounds, 3, 38)      logits over 0..37 HCP of each hidden hand

The two old heads keep get_bidding_info and cardbot's bidinfo features working unchanged. The
pattern head is the point of the network: an average length per suit cannot describe an OR
(Michaels: 5 spades and 5 cards in ONE of the minors averages to 3.5/3.5 in the minors), a
distribution over whole shapes can. The heads say nothing about which shape goes with which
of the other hands: the sampler draws one shape per hand and its bidding check sorts out the rest.

The heads output logits; apply a softmax over the last axis when reading them. The softmax
does not know our own cards: at inference set the shapes that need more cards in a suit than
are unseen to zero before normalising (the sampler has to, the network only learns it).

Usage: python belief_nn_keras.py inputdirectory system [epochs=30] [gpu_data=1] [lstm_size=128]
                                 [n_layers=3] [pattern_weight=0.2] [hcp_dist_weight=0.2]
inputdirectory is the one bidding_binary_keras.py wrote (x.npy, HCP.npy, SHAPE.npy).
"""
import sys
import datetime
import os
os.environ['FOR_DISABLE_CONSOLE_CTRL_HANDLER'] = 'T'
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
os.environ['TF_NUMA_ENABLED'] = '0'
import numpy as np
import logging
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers, callbacks, initializers, losses, metrics
from tensorflow.keras.callbacks import Callback
from tensorflow.keras.models import load_model
import time
import psutil
try:
    import GPUtil          # only for the GPU line of the epoch report
except ImportError:
    GPUtil = None
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', 'src'))
import gpu_epochs
from nn.shape_patterns import N_PATTERNS, pattern_index

N_HCP = 38   # 0..37 HCP in the hidden hands

sys.stderr.write(f"Loading tensorflow {tf.__version__}\n")
sys.stderr.write(f"NumPy Version : {np.__version__}\n")
logging.getLogger('tensorflow').disabled = True

os.environ["OMP_NUM_THREADS"] = "32"
os.environ["MKL_NUM_THREADS"] = "32"
print("os.cpu_count()", os.cpu_count())
tf.config.threading.set_intra_op_parallelism_threads(32)
tf.config.threading.set_inter_op_parallelism_threads(32)

physical_devices = tf.config.list_physical_devices('GPU')
print("physical_devices", physical_devices)
if physical_devices:
    try:
        for device in physical_devices:
            tf.config.experimental.set_memory_growth(device, True)
        tf.config.set_visible_devices(physical_devices, 'GPU')
        print("Using GPU: ", physical_devices)
    except RuntimeError as e:
        print(e)
else:
    tf.config.set_visible_devices([], 'GPU')
    print("Using CPU only")

if len(sys.argv) < 2:
    print(__doc__)
    sys.exit(1)


def arg(name, default, cast):
    return cast(next((a.split('=', 1)[1] for a in sys.argv[3:] if a.startswith(name + '=')), default))


bin_dir = sys.argv[1]
system = sys.argv[2] if len(sys.argv) > 2 else "belief"
epochs = arg('epochs', 30, int)
lstm_size = arg('lstm_size', 128, int)
n_layers = arg('n_layers', 3, int)
pattern_weight = arg('pattern_weight', 0.2, float)
hcp_dist_weight = arg('hcp_dist_weight', 0.2, float)
use_gpu_data = bool(physical_devices) and bool(arg('gpu_data', 1, int))
print(sys.argv)

# ---------------------------------------------------------------- data
HCP_train = np.load(os.path.join(bin_dir, 'HCP.npy'))
SHAPE_train = np.load(os.path.join(bin_dir, 'SHAPE.npy'))
X_train = np.load(os.path.join(bin_dir, 'x.npy'), mmap_mode='r')
gpu_inputs = gpu_epochs.compact_inputs(X_train) if use_gpu_data else None
print("Training data on the GPU:", gpu_inputs is not None)
if gpu_inputs is None:
    X_train = np.load(os.path.join(bin_dir, 'x.npy'))

n_examples, n_sequence, n_ftrs = X_train.shape


def labels_per_hand(hcp, shape):
    """The targets of a hand are the same in every round: (examples, values) arrays for the
    four heads, the distribution labels decoded from binfo's scaled targets."""
    hcp_hand = gpu_epochs.compact_rounds(hcp)
    shape_hand = gpu_epochs.compact_rounds(shape)
    if hcp_hand is None or shape_hand is None:
        raise SystemExit("HCP.npy / SHAPE.npy differ between the rounds of a hand: not bidding_binary_keras.py output?")
    lengths = np.rint(shape_hand.astype(np.float32) * 1.75 + 3.25).astype(np.int8).reshape(-1, 3, 4)
    points = np.rint(hcp_hand.astype(np.float32) * 4 + 10).astype(np.int32)
    # The scaling must undo exactly (integers in, float16 out): check rather than trust it
    if np.abs((lengths.reshape(-1, 12) - 3.25) / 1.75 - shape_hand.astype(np.float32)).max() > 0.01:
        raise SystemExit("SHAPE.npy does not decode to whole suit lengths")
    if np.abs((points - 10) / 4 - hcp_hand.astype(np.float32)).max() > 0.01 or points.min() < 0 or points.max() >= N_HCP:
        raise SystemExit("HCP.npy does not decode to 0..37 HCP")
    patterns = pattern_index(lengths).astype(np.int32)   # raises on a hand that is not 13 cards
    return hcp_hand, shape_hand, patterns, points


t0 = time.time()
targets = labels_per_hand(HCP_train, SHAPE_train)
del HCP_train, SHAPE_train
print(f"Labels for {n_examples} hands in {time.time() - t0:.1f} s; "
      f"{len(np.unique(targets[2]))} of {N_PATTERNS} shapes occur")

batch_size = 256
learning_rate = 0.0005
keep = 0.8
steps_per_epoch = n_examples // batch_size
model_name = f'{system}_{datetime.datetime.now().strftime("%Y-%m-%d")}'

print("-------------------------")
print("Examples for training:   ", n_examples)
print("Model path:              ", model_name)
print("Size input hand:         ", n_ftrs)
print("Number of Sequences:     ", n_sequence)
print("Batch size:              ", batch_size, " steps_per_epoch", steps_per_epoch)
print("Learning rate:           ", learning_rate, " keep", keep)
print("lstm_size / n_layers:    ", lstm_size, "/", n_layers)
print("Loss weights:             hcp 1, shape 1, pattern", pattern_weight, ", hcp_dist", hcp_dist_weight)
print("-------------------------")


# ---------------------------------------------------------------- model
def build_model():
    inputs = tf.keras.Input(shape=(None, n_ftrs), dtype=tf.float16)
    x = inputs
    for _ in range(n_layers):
        x = layers.LSTM(lstm_size, return_sequences=True, kernel_initializer=initializers.GlorotUniform(seed=1337))(x)
        x = layers.Dropout(1 - keep)(x)
        x = layers.BatchNormalization()(x)

    # Dense works on the last axis of (batch, rounds, features) itself; no TimeDistributed (its
    # graph-mode trouble in Keras 3.15 is why nn/keras_compat.load_model exists)
    hcp = layers.Dense(3, name='hcp_output')(x)
    shape = layers.Dense(12, name='shape_output')(x)
    pattern = layers.Reshape((-1, 3, N_PATTERNS), name='pattern_output')(layers.Dense(3 * N_PATTERNS, name='pattern_logits')(x))
    hcp_dist = layers.Reshape((-1, 3, N_HCP), name='hcp_dist_output')(layers.Dense(3 * N_HCP, name='hcp_dist_logits')(x))

    model = models.Model(inputs=inputs, outputs=[hcp, shape, pattern, hcp_dist])
    compile_model(model)
    model.summary()
    return model


def compile_model(model):
    ce = losses.SparseCategoricalCrossentropy(from_logits=True)
    model.compile(optimizer=optimizers.Adam(learning_rate=learning_rate),
                  loss={'hcp_output': 'mean_absolute_error', 'shape_output': 'mean_absolute_error',
                        'pattern_output': ce, 'hcp_dist_output': ce},
                  loss_weights={'hcp_output': 1.0, 'shape_output': 1.0,
                                'pattern_output': pattern_weight, 'hcp_dist_output': hcp_dist_weight},
                  metrics={'pattern_output': [metrics.SparseCategoricalAccuracy(name='acc'),
                                              metrics.SparseTopKCategoricalAccuracy(k=5, name='top5')],
                           'hcp_dist_output': [metrics.SparseCategoricalAccuracy(name='acc')]})


def batch_generator():
    """Whole shuffled batches from memory, the per-hand targets repeated for every round."""
    while True:
        order = np.random.permutation(n_examples)
        for start in range(0, n_examples - batch_size + 1, batch_size):
            idx = np.sort(order[start:start + batch_size])
            yield X_train[idx], tuple(np.repeat(t[idx][:, None], n_sequence, axis=1) for t in targets)


def memory_dataset():
    signature = (tf.TensorSpec((batch_size, n_sequence, n_ftrs), X_train.dtype),
                 tuple(tf.TensorSpec((batch_size, n_sequence) + t.shape[1:], t.dtype) for t in targets))
    return tf.data.Dataset.from_generator(batch_generator, output_signature=signature).prefetch(tf.data.AUTOTUNE)


print("Building model")
model = build_model()

checkpoint_dir = "model"
os.makedirs(checkpoint_dir, exist_ok=True)
initial_epoch = 0
checkpoints = sorted(f for f in os.listdir(checkpoint_dir) if f.endswith('.keras') and f.startswith(system + '_'))
if checkpoints:
    model_path = os.path.join(checkpoint_dir, checkpoints[-1])
    initial_epoch = int(checkpoints[-1].split('-E')[1].split('.')[0])
    print(f"Loading saved model from {model_path}, starting at epoch {initial_epoch + 1}")
    model = load_model(model_path, compile=False)
    compile_model(model)
    epochs -= initial_epoch
if not epochs > 0:
    epochs = 0
    print("Model training complete after", initial_epoch, "epochs: only the report")
initial_epoch += 1

# LSTMs unrolled and the step compiled by XLA for training, as in binfo_nn_keras.py; switched
# back while saving so a saved model takes auctions of any length
lstm_layers = [layer for layer in model.layers if isinstance(layer, layers.LSTM)]


def set_unroll(value):
    for layer in lstm_layers:
        layer.unroll = value
        layer.supports_jit = value


def save_model(save_path):
    set_unroll(False)
    try:
        model.save(save_path)
    finally:
        set_unroll(True)


set_unroll(True)
model.jit_compile = True


class ResourceMonitor(Callback):
    def on_epoch_end(self, epoch, logs=None):
        print(f"Epoch {epoch + 1}: CPU {psutil.cpu_percent()}%  memory {psutil.virtual_memory().percent}%")
        for gpu in (GPUtil.getGPUs() if GPUtil else []):
            print(f"Epoch {epoch + 1}: GPU {gpu.id} usage {gpu.load * 100:.0f}%  memory {gpu.memoryUtil * 100:.1f}%")


class CustomModelCheckpoint(Callback):
    def __init__(self, save_path, initial_epoch=0, **kwargs):
        super().__init__(**kwargs)
        self.save_path = save_path
        self.initial_epoch = initial_epoch
        self.t_start = None

    def on_epoch_begin(self, epoch, logs=None):
        self.t_start = time.time()

    def on_epoch_end(self, epoch, logs=None):
        save_path = self.save_path.format(epoch=epoch + self.initial_epoch)
        print(f"\nSaving model to {save_path}")
        save_model(save_path)
        print(f'Epoch took {time.time() - self.t_start:0.4f} seconds')


training_callbacks = [
    CustomModelCheckpoint(os.path.join(checkpoint_dir, f"{model_name}-E{{epoch:02d}}.keras"), initial_epoch),
    callbacks.EarlyStopping(monitor='loss', patience=10, verbose=1),
    ResourceMonitor(),
]

if epochs > 0:
    print("Training started")
    if gpu_inputs is not None:
        gpu_epochs.fit(model, gpu_inputs, targets, batch_size, epochs, steps_per_epoch,
                       callbacks=training_callbacks, repeat_targets=True)
    else:
        model.fit(memory_dataset(), epochs=epochs, steps_per_epoch=steps_per_epoch, callbacks=training_callbacks)

    final_model_path = os.path.join(checkpoint_dir, f"{model_name}-E{initial_epoch + epochs - 1:02d}.keras")
    save_model(final_model_path)
    print("Saved model:", final_model_path)


# ---------------------------------------------------------------- report
# On training hands (all boards are training data: the aim is to reproduce the auctions). How
# sharp the distributions are, at the last round of each auction, against binfo's own heads.
def report(n=20000, chunk=2000):
    rng = np.random.default_rng(0)
    idx = np.sort(rng.choice(n_examples, min(n, n_examples), replace=False))
    set_unroll(False)
    nll, top1, top5, mae_mean, mae_dist = [], [], [], [], []
    for a in range(0, len(idx), chunk):
        part = idx[a:a + chunk]
        x = np.asarray(X_train[part]) if gpu_inputs is None else gpu_epochs.expand_inputs(gpu_inputs[0][part], gpu_inputs[1][part])
        # A plain call: predict() would compile the step with XLA, which has no cuDNN LSTM kernel
        p_hcp, _, p_pat, p_hd = [np.asarray(out) for out in model(x, training=False)]
        # the last round with a call (rounds after the auction ended are zero padding)
        last = np.maximum((np.abs(x[:, :, -160:]).sum(axis=2) > 0).sum(axis=1) - 1, 0)
        r = np.arange(len(part))
        logp = tf.nn.log_softmax(p_pat[r, last].astype(np.float32), axis=-1).numpy()   # (n, 3, 560)
        lab = targets[2][part]
        nll.append(-np.take_along_axis(logp, lab[..., None], axis=-1)[..., 0])
        order = np.argsort(-logp, axis=-1)
        top1.append(order[..., 0] == lab)
        top5.append((order[..., :5] == lab[..., None]).any(axis=-1))
        points = targets[3][part]
        mae_mean.append(np.abs(4 * p_hcp[r, last] + 10 - points))
        prob = tf.nn.softmax(p_hd[r, last].astype(np.float32), axis=-1).numpy()
        mae_dist.append(np.abs((prob * np.arange(N_HCP)).sum(axis=-1) - points))
    seats = ('LHO', 'partner', 'RHO')
    for name, values in (('shape NLL (nats)', nll), ('shape top-1', top1), ('shape top-5', top5),
                         ('HCP MAE, hcp_output', mae_mean), ('HCP MAE, mean of hcp_dist', mae_dist)):
        v = np.concatenate(values).astype(np.float64).mean(axis=0)
        print(f"{name:28s}" + "  ".join(f"{s} {x:.3f}" for s, x in zip(seats, v)))
    print(f"(a uniform guess over the shapes is {np.log(N_PATTERNS):.2f} nats)")


report()
