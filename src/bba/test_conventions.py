"""Standalone EPBot 8744 check (Python 3, no packages needed): load a BBA card (.bbsa) into EPBot the way BEN
does, print what EPBot RETURNS for every setting, and bid one position. Two EPBot drivers run it and diff the output.

    python3 test_conventions.py                                   # BBA-ZBridge.bbsa on both sides, board 3
    python3 test_conventions.py --card BBA-21GF.bbsa
    python3 test_conventions.py --lib /path/to/your/libEPBot.so   # your own EPBot build instead of ours
    python3 test_conventions.py --trace                           # also print every EPBot call made
    python3 test_conventions.py --out report.txt

The EPBot library is windows-x64/EPBot.dll or linux-x64/libEPBot.so beside this script, else BEN's bin/BBA
(when the script sits in ben/src/bba), unless --lib names one.

Report:
  1. EPBot version, system names, scoring.
  2. CARD: every card line in file order -- the value sent, EPBot's index for the name (-1 = EPBot does not know
     it), and the value EPBot returns for our side and theirs. MISMATCH = EPBot holds something else.
  3. ENGINE: every convention in EPBot's own table and the value it holds per side, read on the bidder's
     instance after new_hand and the auction -- what the engine actually bids with.
  4. LISTS: the three lists (on / off / held) for a name-by-name diff.
  5. BID: the call, and the meaning and min/max lengths (C,D,H,S) of every legal call.

Setup order (BEN, src/bba/BBA.py): set_system_type(we), set_system_type(they), set_conventions(side, name, value)
for every line of each card in file order (zeros included), set_scoring; then new_hand, set_bid per call, get_bid.
Hands go to EPBot as clubs, diamonds, hearts, spades joined by newlines. Calls: pass 0, X 1, XX 2, 1C 5 ... 7N 39.
"""
import argparse
import ctypes
import os
import sys
from ctypes import POINTER, c_char_p, c_int, c_void_p

HERE = os.path.dirname(os.path.abspath(__file__))
SEATS = 'NESW'
C_NS, C_WE, C_INTERPRETED = 0, 1, 13
VUL = {'None': 0, 'EW': 1, 'NS': 2, 'All': 3, 'Both': 3}
ERR_BUFFER_TOO_SMALL = -3
TRACE = False


def call_id(call):
    c = call.upper().replace('NT', 'N')
    special = {'P': 0, 'PASS': 0, 'X': 1, 'D': 1, 'XX': 2, 'R': 2}
    if c in special:
        return special[c]
    return 5 + (int(c[0]) - 1) * 5 + 'CDHSN'.index(c[1])


def call_name(i):
    return ['PASS', 'X', 'XX', '?', '?'][i] if i < 5 else f'{(i - 5) // 5 + 1}{"CDHSN"[(i - 5) % 5]}'


class EPBot:
    def __init__(self, lib):
        d = self.dll = ctypes.CDLL(lib)
        def sig(name, res, args):
            f = getattr(d, name); f.restype = res; f.argtypes = args
        sig('epbot_create', c_void_p, []); sig('epbot_get_last_error', c_char_p, [])
        sig('epbot_version', c_int, [c_void_p])
        sig('epbot_set_system_type', c_int, [c_void_p, c_int, c_int])
        sig('epbot_set_conventions', c_int, [c_void_p, c_int, c_char_p, c_int])
        sig('epbot_get_conventions', c_int, [c_void_p, c_int, c_char_p])
        sig('epbot_convention_index', c_int, [c_void_p, c_char_p])
        sig('epbot_convention_name', c_int, [c_void_p, c_int, c_char_p, c_int])
        sig('epbot_system_name', c_int, [c_void_p, c_int, c_char_p, c_int])
        sig('epbot_set_scoring', c_int, [c_void_p, c_int]); sig('epbot_get_scoring', c_int, [c_void_p])
        sig('epbot_new_hand', c_int, [c_void_p, c_int, c_char_p, c_int, c_int, c_int, c_int])
        sig('epbot_set_bid', c_int, [c_void_p, c_int, c_int, c_char_p])
        sig('epbot_get_bid', c_int, [c_void_p]); sig('epbot_interpret_bid', c_int, [c_void_p, c_int])
        sig('epbot_get_info_meaning', c_int, [c_void_p, c_int, c_char_p, c_int])
        for n in ('min_length', 'max_length'):
            sig('epbot_get_info_' + n, c_int, [c_void_p, c_int, c_void_p, c_int, POINTER(c_int)])
        self.h = d.epbot_create()

    def _ok(self, ret, what):
        if ret is not None and ret < 0:
            raise RuntimeError(f'EPBot {what} failed ({ret}): {self.dll.epbot_get_last_error()}')
        return ret

    def _call(self, name, *args, trace=True):
        if TRACE and trace:
            print(f'  > {name}({", ".join(repr(a.decode() if isinstance(a, bytes) else a) for a in args)})')
        return self._ok(getattr(self.dll, name)(self.h, *args), name)

    def _str(self, name, *args):
        size = 1 << 14
        while True:
            buf = ctypes.create_string_buffer(size)
            r = getattr(self.dll, name)(self.h, *args, buf, size)
            if r == ERR_BUFFER_TOO_SMALL:
                size *= 4; continue
            self._ok(r, name)
            return buf.value.decode('utf-8', 'replace')

    def _ints(self, name, *args):
        arr, n = (c_int * 64)(), c_int(0)
        self._ok(getattr(self.dll, name)(self.h, *args, arr, 64 * 4, ctypes.byref(n)), name)
        return [arr[i] for i in range(n.value)]

    version = lambda s: s._call('epbot_version', trace=False)
    set_system_type = lambda s, side, t: s._call('epbot_set_system_type', side, t)
    set_conventions = lambda s, side, n, v: s._call('epbot_set_conventions', side, n.encode(), v, trace=False)
    get_conventions = lambda s, side, n: s._call('epbot_get_conventions', side, n.encode(), trace=False)
    convention_index = lambda s, n: s.dll.epbot_convention_index(s.h, n.encode())   # -1 = unknown name, not an error
    convention_name = lambda s, i: s._str('epbot_convention_name', i)
    system_name = lambda s, side: s._str('epbot_system_name', side)
    set_scoring = lambda s, v: s._call('epbot_set_scoring', v)
    get_scoring = lambda s: s._call('epbot_get_scoring', trace=False)
    new_hand = lambda s, pos, hand, dealer, vul: s._call('epbot_new_hand', pos, '\n'.join(hand).encode(), dealer, vul, 0, 0)
    set_bid = lambda s, seat, b: s._call('epbot_set_bid', seat, b, None)
    get_bid = lambda s: s._call('epbot_get_bid')
    interpret_bid = lambda s, b: s._call('epbot_interpret_bid', b, trace=False)
    meaning = lambda s: s._str('epbot_get_info_meaning', C_INTERPRETED)
    min_length = lambda s: s._ints('epbot_get_info_min_length', C_INTERPRETED)
    max_length = lambda s: s._ints('epbot_get_info_max_length', C_INTERPRETED)


def find_lib():
    """Beside this script (the zip), else BEN's bin/BBA (this script in ben/src/bba)."""
    name = ('windows-x64', 'EPBot.dll') if sys.platform == 'win32' else ('linux-x64', 'libEPBot.so')
    for path in (os.path.join(HERE, *name),
                 os.path.join(HERE, '..', '..', 'bin', 'BBA', name[0].split('-')[0], 'x64', name[1])):
        if os.path.exists(path):
            return os.path.abspath(path)
    sys.exit(f'No EPBot library found beside the script or in BEN\'s bin/BBA; pass --lib.')


def default_card():
    for path in (os.path.join(HERE, 'BBA-ZBridge.bbsa'),
                 r'D:\Source\Repos\BrillSolution\Brill.TMClient\robots\BBA\BBA-ZBridge.bbsa'):
        if os.path.exists(path):
            return path
    return 'BBA-ZBridge.bbsa'


def read_card(path):
    out = []
    with open(path, 'r', encoding='utf-8-sig') as f:
        for raw in f:
            line = raw.strip()
            if line:
                name, value = line.rsplit(' = ', 1)
                out.append((name, int(value)))
    return out


def main():
    global TRACE
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8')   # the lists use '·'; Windows would print its code page
    ap =argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--card', default=default_card(), help="our side's .bbsa")
    ap.add_argument('--they-card', help="the opponents' .bbsa (default: same as --card)")
    ap.add_argument('--lib', help='EPBot library (default: the one beside this script for this OS)')
    ap.add_argument('--hand', default='K5.AJT632.74.KT6', help="bidder's hand, S.H.D.C")
    ap.add_argument('--seat', default='E')
    ap.add_argument('--dealer', default='S')
    ap.add_argument('--vul', default='EW', choices=list(VUL))
    ap.add_argument('--auction', default='P 1D P 1H P 1N P', help='calls from the dealer, space separated')
    ap.add_argument('--imp', type=int, default=1, help='scoring: 1 = IMP, 0 = MP')
    ap.add_argument('--trace', action='store_true', help='print every EPBot call (set_conventions is summarised)')
    ap.add_argument('--out', help='also write the report to this file')
    a = ap.parse_args()
    TRACE = a.trace
    lib = a.lib or find_lib()

    rows = []
    def out(s=''):
        print(s); rows.append(s)

    our, their = read_card(a.card), read_card(a.they_card or a.card)
    position, dealer = SEATS.index(a.seat), SEATS.index(a.dealer)
    we, they = (C_NS, C_WE) if position % 2 == 0 else (C_WE, C_NS)
    side = {C_NS: 'NS', C_WE: 'EW'}

    p = EPBot(lib)
    p.set_system_type(we, our[0][1])
    p.set_system_type(they, their[0][1])
    for n, v in our[1:]:
        p.set_conventions(we, n, v)
    for n, v in their[1:]:
        p.set_conventions(they, n, v)
    if TRACE:
        print(f'  > epbot_set_conventions(...) x {len(our) - 1} for {side[we]}, x {len(their) - 1} for {side[they]}, file order')
    p.set_scoring(a.imp)
    hand = list(reversed(a.hand.split('.')))          # S.H.D.C -> C, D, H, S
    p.new_hand(position, hand, dealer, VUL[a.vul])
    calls = a.auction.split()
    for k, c in enumerate(calls):
        p.set_bid((dealer + k) % 4, call_id(c))
    bid = p.get_bid()

    out('== 1. ENGINE')
    out(f'library            : {lib}')
    out(f'EPBot version      : {p.version()}')
    out(f'our card ({side[we]})     : {os.path.basename(a.card)}')
    out(f'their card ({side[they]})   : {os.path.basename(a.they_card or a.card)}')
    out(f'system type we/they: {our[0][1]} / {their[0][1]}')
    out(f'system_name we     : {p.system_name(we)}')
    out(f'system_name they   : {p.system_name(they)}')
    out(f'scoring            : {p.get_scoring()} (1 = IMP, 0 = MP)')

    out()
    out(f'== 2. CARD as sent (file order), read back on {a.seat} after new_hand and the auction')
    out(f'{"line":>4}  {"idx":>4}  sent  {side[we]}  {side[they]}  name')
    tmap = dict(their[1:])
    unknown = mismatch = 0
    for i, (n, v) in enumerate(our[1:], start=2):
        idx = p.convention_index(n)
        gw, gt = p.get_conventions(we, n), p.get_conventions(they, n)
        flag = ''
        if idx < 0:
            flag = '  UNKNOWN NAME (ignored by EPBot)'; unknown += 1
        elif n != 'Not defined' and (gw != v or gt != tmap.get(n, v)):
            flag = '  MISMATCH'; mismatch += 1
        out(f'{i:>4}  {idx:>4}  {v:>4}  {gw:>2}  {gt:>2}  {n}{flag}')
    on = [n for n, v in our[1:] if v == 1]
    off = [n for n, v in our[1:] if v == 0 and n != 'Not defined' and p.convention_index(n) >= 0]
    nd = sum(1 for n, _ in our[1:] if n == 'Not defined')
    out(f'card lines: {len(our)} (System type + {len(on)} on + {len(our) - 1 - len(on) - nd} off + {nd} "Not defined"); '
        f'unknown names: {unknown}; mismatches: {mismatch}')

    out()
    out(f'== 3. ENGINE table: every EPBot convention and the value it holds ({side[we]} / {side[they]})')
    held = []
    for i in range(1000):
        n = p.convention_name(i)
        if not n:
            break
        if n == 'Not defined':
            continue
        gw, gt = p.get_conventions(we, n), p.get_conventions(they, n)
        if gw:
            held.append(n)
        out(f'{i:>4}  {gw}  {gt}  {n}')
    out(f'on: {side[we]} {len(held)}')

    out()
    out('== 4. LISTS')
    out(f'1. Names the card loads -- {len(on)} (file order)')
    out(' · '.join(on))
    out(f'2. Names the card switches off -- {len(off)} (EPBot-known names only)')
    out(' · '.join(off))
    extra = [n for n in held if n not in on]
    out(f'3. What EPBot holds after loading -- {len(held)} = the {len(on)} above plus {len(extra)} it adds itself, marked +: '
        + ' · '.join('+' + n for n in extra))
    out(f'   New Minor Forcing {p.get_conventions(we, "New Minor Forcing")}, Checkback {p.get_conventions(we, "Checkback")}')

    out()
    out(f'== 5. BID  {a.seat}  hand {a.hand}  dealer {a.dealer}  vul {a.vul}  auction: {a.auction}')
    p.interpret_bid(bid)
    out(f'EPBot bids: {call_name(bid)} (id {bid})  ({p.meaning()})')
    out('candidates (meaning, min/max length C,D,H,S):')
    last = max([call_id(c) for c in calls if call_id(c) >= 5], default=0)
    for b in [0] + list(range(last + 1 if last else 5, 40)):
        p.interpret_bid(b)
        m = p.meaning()
        if m:
            out(f'  {call_name(b):4} {m:35} min {p.min_length()} max {p.max_length()}')

    if a.out:
        with open(a.out, 'w', encoding='utf-8') as f:
            f.write('\n'.join(rows) + '\n')


if __name__ == '__main__':
    main()
