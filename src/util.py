import sys
import os
import numpy as np
import re
import hashlib
import json
import deck52

from typing import NamedTuple, List

from binary import get_cards_from_binary_hand, get_binary_hand_from_cards32, get_binary_hand_from_cards

symbols = 'AKQJT98765432'

def save_for_training(deal, auction):
    with open("training.ben", "a") as file:
        file.write(deal + " #" + auction + "\n")

def save_for_suitc(suits_north, suits_south, candidate_card1, candidate_card2, hand_str, dummy_str):
    with open("suitc.txt", "a") as file:
        file.write(suits_north + " " + suits_south + "\n")
        file.write(str(candidate_card1) + "\n" + str(candidate_card2) + "\n")
        file.write(hand_str + "\n")
        file.write(dummy_str + "\n")
        file.write("-------------------------------\n")

VULN = {
    'None': [False, False],
    'N-S': [True, False],
    'E-W': [False, True],
    'Both': [True, True]
}

def find_vuln_text(boolean_array):
    for text, array in VULN.items():
        if array == boolean_array:
            return text
    return None  # If no match is found

symbols = 'AKQJT98765432'

def hand_to_str(hand, n_cards=32):
    base_symbols = 'AKQJT98765432'
    cards_in_suit = n_cards // 4

    # Pad with 'x' if fewer cards are used
    symbols = base_symbols[:cards_in_suit - 1] + 'x' * (13 - (cards_in_suit - 1))

    x = hand.reshape((4, cards_in_suit))
    suits = []
    for i in range(4):
        s = ''
        for j in range(cards_in_suit):
            if x[i, j] > 0:
                s += symbols[j] * int(x[i, j])
        suits.append(s)
    return '.'.join(suits)

def rollout_worlds(rollout_states, weights, player_cards_played52, decl_i, trick_i, current_trick52=(), leader_i=0):
    """The sampled worlds of init_rollout_states as original hands N E S W: each seat's cards at the
    start of this trick (32-card form, x = a card 7 or lower) plus the cards it played before it.
    rollout_states are by declarer-relative player (0 lefty, 1 dummy, 2 righty, 3 declarer), then
    sample and trick: row 0 is the hand as dealt, row trick_i what is left of it. The cards on the table
    (current_trick52, from leader_i on) are still in that row, a small one as x: it is shown as itself."""
    order = "AKQJT98765432"
    worlds = []
    for k in range(rollout_states[0].shape[0]):
        hands = [None] * 4
        for p in range(4):
            held = hand_to_str(rollout_states[p][k, trick_i, :32].astype(int)).split(".")
            for card52 in player_cards_played52[p]:
                symbol = deck52.decode_card(card52)            # e.g. "SA"
                held["SHDC".index(symbol[0])] += symbol[1]
            for i, card52 in enumerate(current_trick52):
                symbol = deck52.decode_card(card52)
                suit_i = "SHDC".index(symbol[0])
                if (leader_i + i) % 4 == p and symbol[1] not in held[suit_i]:
                    held[suit_i] = held[suit_i].replace("x", symbol[1], 1)
            suits = ["".join(sorted(suit, key=lambda c: order.index(c) if c in order else len(order))) for suit in held]
            hands[(decl_i + p + 1) % 4] = ".".join(suits)
        worlds.append((hands, float(weights[k])))
    return worlds

def expected_tricks_sd(tricks_softmax):
    t_soft = tricks_softmax.reshape((-1, 14))
    result = np.zeros((t_soft.shape[0], 1))

    for i in range(t_soft.shape[1]):
        result = result + i * t_soft[:,i:i+1]
    return result

def p_defeat_contract(contract, tricks_softmax):
    level = int(contract[0])
    tricks_needed = level + 6

    declarerwins =  np.sum(tricks_softmax.reshape((-1, 14))[:,tricks_needed:], axis=1, keepdims=True)
    defeat = 1 - declarerwins
    return defeat

def view_samples(hand1, hand2):
    for i in range(min(5, hand1.shape[0])):
        h1str = hand_to_str(hand1[i].astype(int))
        h2str = hand_to_str(hand2[i].astype(int))

        print('%s\t%s' % (h1str, h2str))

def get_all_hidden_cards32(visible_cards):
    all_cards_hand = np.array([
        [1, 1, 1, 1, 1, 1, 1, 6],
        [1, 1, 1, 1, 1, 1, 1, 6],
        [1, 1, 1, 1, 1, 1, 1, 6],
        [1, 1, 1, 1, 1, 1, 1, 6],
    ]).reshape(32)

    return get_cards_from_binary_hand(all_cards_hand - get_binary_hand_from_cards32(visible_cards))

def get_all_hidden_cards(visible_cards):
    all_cards_hand = np.array([
        [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,],
        [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,],
        [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,],
        [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,],
    ]).reshape(52)

    return get_cards_from_binary_hand(all_cards_hand - get_binary_hand_from_cards(visible_cards))

def display_lin(lin):
    from IPython.core.display import HTML
    
    return HTML(f'<iframe width="800" height="600" src="http://bridgebase.com/tools/handviewer.html?lin={lin}" />')


SUIT_MASK = np.array([
    [1] * 8 + [0] * 24,
    [0] * 8 + [1] * 8 + [0] * 16,
    [0] * 16 + [1] * 8 + [0] * 8,
    [0] * 24 + [1] * 8,
])

def follow_suit(cards_softmax, own_cards, trick_suit, n_cards=32):
    assert cards_softmax.shape[1] == n_cards
    assert own_cards.shape[1] == n_cards
    assert trick_suit.shape[1] == 4
    assert trick_suit.shape[0] == cards_softmax.shape[0]
    assert cards_softmax.shape[0] == own_cards.shape[0]

    suit_defined = np.max(trick_suit, axis=1) > 0
    trick_suit_i = np.argmax(trick_suit, axis=1)

    mask = (own_cards > 0).astype(np.int32)

    has_cards_of_suit = np.sum(mask * SUIT_MASK[trick_suit_i], axis=1) > 1e-9

    mask[suit_defined & has_cards_of_suit] *= SUIT_MASK[trick_suit_i[suit_defined & has_cards_of_suit]]

    legal_cards_softmax = cards_softmax * mask

    s = np.sum(legal_cards_softmax, axis=1, keepdims=True)
    s[s < 1e-9] = 1
    return legal_cards_softmax / s

def calculate_seed(input):
    # Calculate the SHA-256 hash
    hash_object = hashlib.sha256(input.encode())
    hash_bytes = hash_object.digest()

    # Convert the first 4 bytes of the hash to an integer and take modulus
    hash_integer = int.from_bytes(hash_bytes[:4], byteorder='big') % (2**32 - 1)
    return hash_integer

def sample_keys(states):
    """A bytes key per sample: its four hands at the first trick (states[k][i, 0, :32])."""
    hands = np.concatenate([np.ascontiguousarray(s[:, 0, :32]) for s in states], axis=1)
    return hands.view(np.dtype((np.void, hands.shape[1] * hands.itemsize))).ravel().tolist()

def convert_to_probability_with_weight(bidding_score, states, counts, logical_scores, discard_scores, quality):
    """Compute weighted softmax values for each set of scores in x using counts."""
    
    # Calculate weights based on counts (keys as in sample.py get_unique_samples)
    weights = np.array([counts.get(key, 0) for key in sample_keys(states)], dtype=np.float64)
    weights = weights.reshape(states[0].shape[0])

    # Apply weights to x before calculating probabilities
    if quality > 0.5:
        weighted_x = bidding_score * weights * logical_scores * discard_scores
    else:
        weighted_x = weights * logical_scores * discard_scores


    sum_of_proba = np.sum(weighted_x, axis=0) 

    # Avoid division by zero if sum_of_proba contains zeros
    Y = np.divide(weighted_x, sum_of_proba, out=np.zeros_like(weighted_x), where=sum_of_proba != 0)

    return Y

def convert_to_probability(x):
    """Compute softmax values for each sets of scores in x."""
    sum_of_proba = np.sum(x, axis=0)
    x =  np.divide(x, sum_of_proba)
    return x

class Board(NamedTuple):
    dealer: str
    vuln: List[bool]
    hands: List[str]
    auction: List[str]
    play: List[str]

def parse_lin(lin):
    rx_bid = r'mb\|([0-9a-zA-Z]+?)!?\|'
    rx_card = r'pc\|([C,D,H,S,c,d,h,s][2-9A,K,Q,J,T])\|'
    rx_hand = r'S(?P<S>[2-9A,K,Q,J,T]*?)H(?P<H>[2-9A,K,Q,J,T]*?)D(?P<D>[2-9A,K,Q,J,T]*?)C(?P<C>[2-9A,K,Q,J,T]*?)$'

    bid_trans = {
        'P': 'PASS',
        'D': 'X',
        'R': 'XX'
    }

    play = [card.upper() for card in re.findall(rx_card, lin)]
    auction = []
    for bid in re.findall(rx_bid, lin):
        bid = bid.upper()
        auction.append(bid_trans.get(bid, bid))
    
    vuln = [False, False]
    lin_vuln = re.findall(r'sv\|(.)\|', lin)[0]
    if lin_vuln == 'n':
        vuln = [True, False]
    elif lin_vuln == 'e':
        vuln = [False, True]
    elif lin_vuln == 'b':
        vuln = [True, True]

    lin_deal = re.findall(r'(?<=md\|)(.*?)(?=\|)', lin)[0]
    dealer = {'1': 'S', '2': 'W', '3': 'N', '4': 'E'}[lin_deal[0]]
    lin_hands = lin_deal[1:].split(',')

    hd_south = re.search(rx_hand, lin_hands[0]).groupdict()
    hd_west = re.search(rx_hand, lin_hands[1]).groupdict()
    hd_north = re.search(rx_hand, lin_hands[2]).groupdict()

    def seen_cards(suit):
        return set(hd_south[suit]) | set(hd_west[suit]) | set(hd_north[suit])

    hd_east = {suit: set('23456789TJQKA') - seen_cards(suit) for suit in 'SHDC'}

    def to_pbn(hd):
        return '.'.join([''.join(list(reversed(list(hd[suit])))) for suit in 'SHDC'])

    hands = [to_pbn(hd) for hd in [hd_north, hd_east, hd_south, hd_west]]

    return Board(dealer, vuln, hands, auction, play)

def get_play_status(hand, current_trick, strain):
    suits = np.array(hand).reshape((4, -1))
    shape = suits.sum(axis=1)
    if current_trick == [] or len(current_trick) == 4:
        return "Lead"
    suitlead = current_trick[0] // 13
    if shape[suitlead] == 0:
        if strain == 0:
            return "Discard"
        else:
            if shape[strain-1] == 0:
                return "Discard"
            else:
                return "Ruff"
    elif shape[suitlead] == 1:
        return "Forced"
    else:
        return "Follow"

def get_singleton(hand, current_trick):
    suits = np.array(hand).reshape((4, -1))
    suitlead = current_trick[0] // 13
    card = np.argmax(suits[suitlead])
    card52 = card + 13 * suitlead
    return card52

def check_sequence(arr, suitlead):
    # Get the indices where the array has 1's
    indices_of_ones = np.where(arr == 1)[0]

    if len(indices_of_ones) == 0:
        return -1, 0  # No 1's in the array

    # Check if the difference between consecutive indices is 1
    if np.all(np.diff(indices_of_ones) == 1):
        first_index = indices_of_ones[0]
        count_of_ones = len(indices_of_ones)
        high_card =  first_index + 13 * suitlead
        low_card =  first_index + count_of_ones - 1 + 13 * suitlead

        return high_card, low_card
    else:
        return -1, 0  # Not in sequence

def get_possible_cards(hand, current_trick):
    suits = np.array(hand).reshape((4, -1))
    suitlead = current_trick[0] // 13
    cards = suits[suitlead]
    result = check_sequence(cards, suitlead)
    return result

def check_file_blocked(file_path):
    blocked_path = file_path + ":Zone.Identifier"
    if os.path.exists(blocked_path):
        print(f"The file {file_path} is blocked.")
        sys.exit(1)


def check_file_access(file_path):
    try:
        # Check if the file exists
        if not os.path.exists(file_path):
            print(f"The file {file_path} does not exist.")
            sys.exit(1)
        check_file_blocked(file_path)

    except Exception as e:
        print(f"Error checking file access: {e}")
        return False
    
_dotnet_runtime_selected = False

def _ensure_dotnet_runtime():
    """Pick pythonnet's CLR runtime once per process.

    On Windows we let pythonnet use its default (.NET Framework). On Linux/macOS
    pythonnet would otherwise default to Mono (which BEN does not ship), so we
    select the installed CoreCLR runtime instead - this must happen before the
    first `import clr`. Set DOTNET_ROOT if the runtime isn't auto-discovered.
    """
    global _dotnet_runtime_selected
    if _dotnet_runtime_selected or sys.platform == "win32":
        return
    from pythonnet import set_runtime
    from clr_loader import get_coreclr
    set_runtime(get_coreclr())
    _dotnet_runtime_selected = True

def load_dotnet_framework_assembly(assembly_path, verbose = False):
    """
    Parameters:
        assembly_path (str): The path to the .NET assembly without the `.dll` extension.

    Returns:
        The loaded assembly reference or raises an exception on failure.
    """
    check_file_access(assembly_path + '.dll')
    try:
        # On non-Windows, select CoreCLR before clr is first imported.
        _ensure_dotnet_runtime()
        import clr
        if verbose:
            print(f"Loading {assembly_path}")
        # Pythonnet < 3.x or Anaconda version
        try:
            clr.AddReference(assembly_path)
        except Exception:
            print("Failed to load .NET assembly using clr.AddReference - trying with full path")
            clr.AddReference(assembly_path + '.dll')
        if verbose:
            print("Loaded .NET assembly using clr.AddReference")
        return None  # Assembly types can be imported directly in this mode
    except Exception as e:
        print(f"Failed to load .NET assembly '{assembly_path}': {e}")
        raise RuntimeError(f"Failed to load .NET assembly '{assembly_path}': {e}")

def get_pythonnet_version():
    try:
        import pkg_resources
        return pkg_resources.get_distribution("pythonnet").version
    except Exception:
        # Fall back to runtime version if pip metadata is missing
        try:
            import Python.Runtime
            return Python.Runtime.PythonEngine.Version
        except ImportError:
            return None

def setup_clr():
    try:
        import clr
        # Detect if AddReference is available
        if hasattr(clr, "AddReference"):
            print("Using AddReference for Pythonnet < 3.0.0 or Anaconda version")
            clr.AddReference("System")
        else:
            print("Using clr-loader for Pythonnet >= 3.0.0")
            from clr_loader import get_coreclr
            from pythonnet import set_runtime
            runtime = get_coreclr()
            set_runtime(runtime)
    except ImportError:
        print("Pythonnet is not installed.")
        sys.exit(1)



def check_dotnet_version():
    try:
        # Open the registry key
        import winreg
        reg_path = r"SOFTWARE\Microsoft\NET Framework Setup\NDP\v4\Full"
        key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, reg_path)
        release, _ = winreg.QueryValueEx(key, "Release")
        
        # Mapping release numbers to versions
        version_map = {
            528040: "4.8",
            461808: "4.7.2",
            394802: "4.6.2",
        }
        for rel, ver in version_map.items():
            if release >= rel:
                return f".NET Framework {ver} is installed."
        return "A version of .NET Framework is installed but could not be determined."
    except FileNotFoundError:
        return ".NET Framework is not installed."


def is_pyinstaller_executable():
    # Check for _MEIPASS attribute (specific to PyInstaller)
    if hasattr(sys, '_MEIPASS'):
        return True
    
    # Check if the current executable is the main PyInstaller executable
    if getattr(sys, 'frozen', False) and os.path.exists(sys.executable):
        return True

    return False

def ben_home(path):
    """BEN's home folder, which holds models/ and BBA/: the parent of path when path is BEN's src
    folder, else path itself (a package runs from its home). Only the last folder is dropped, so a
    'src' higher up the path stays (issue #212: C:/Temp/src/ben-main/src)."""
    path = os.path.normpath(path)
    return os.path.dirname(path) if os.path.basename(path).lower() == "src" else path
