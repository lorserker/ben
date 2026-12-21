"""max_sampling_seconds in Sample.generate_samples_iterative, with the networks replaced by a slow fake.

Run from src: python -m unittest test_sampling_time_limit
"""
import time
import unittest

import numpy as np

from sample import Sample

STEP_SECONDS = 0.02
LONG = ['PAD_START', 'PAD_START', '1C', 'X', 'XX', 'PASS', '1H', 'X', 'XX', 'PASS', '2D', 'PASS', '2H', 'PASS',
        '3C', 'PASS', '3D', 'X', 'XX', 'PASS', '3H', 'X']


def sampler(limit, found_per_step):
    s = Sample.__new__(Sample)
    s.max_sampling_seconds = limit
    s.increase_for_bid_count = 6
    s.sample_boards_for_auction_step = 2000
    s._min_sample_hands_auction = 15
    s.bid_accept_threshold_bidding = 0.5
    s.sample_previous_round_if_needed = True
    s.verbose = False
    s.calls = []

    def fake(auction, turn, hand, vuln, n, rng, models, hcp, shp, aceking, extend, verbose):
        time.sleep(STEP_SECONDS)
        s.calls.append((len(auction), extend))
        found = found_per_step(auction, extend)
        return np.zeros((found, 3, 32)), np.full(found, 0.1), None, None, 0.1 if found else -1
    s.sample_cards_auction = fake
    return s


def run(s, auction=LONG):
    start = time.monotonic()
    result = s.generate_samples_iterative(list(auction), 0, 30000, 200, None, '', None, None, [], {})
    return time.monotonic() - start, result


class SamplingTimeLimit(unittest.TestCase):
    def test_no_fit_stops_at_the_limit(self):
        free = sampler(0, lambda a, e: 0)
        unlimited, _ = run(free)
        limited, _ = run(sampler(0.4, lambda a, e: 0))
        self.assertGreater(unlimited, 1.5)
        # The step as it was, not STEP_SECONDS: a short sleep on Windows can take up to a timer tick longer
        self.assertLess(limited, 0.4 + 12 * unlimited / len(free.calls))

    def test_the_shorter_auction_still_gets_its_turn(self):
        s = sampler(0.4, lambda a, e: 20 if len(a) <= len(LONG) - 4 else 0)
        _, result = run(s)
        self.assertGreaterEqual(len(result[0]), 15)

    def test_last_step_extends_to_get_the_minimum(self):
        s = sampler(0.4, lambda a, e: 15 if e else 0)
        _, result = run(s)
        self.assertGreaterEqual(len(result[0]), 15)

    def test_no_limit_and_an_unreached_limit_sample_the_same(self):
        a, b = sampler(0, lambda a, e: 3), sampler(600, lambda a, e: 3)
        run(a), run(b)
        self.assertEqual(a.calls, b.calls)


if __name__ == '__main__':
    unittest.main()
