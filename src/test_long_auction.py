"""Auctions longer than EPBot can hold. Run from src: python -m unittest test_long_auction"""
import unittest

from bba.BBA import BBABotBid
from bidding import bidding
from botbidder import BotBid

PAD = ['PAD_START', 'PAD_START']
RUN = ['1N', '2H', 'X', 'PASS', 'PASS', '3C']


class CloseLongAuction(unittest.TestCase):
    close = staticmethod(BBABotBid.close_long_auction)

    def check(self, auction, contract):
        closed = self.close(auction)
        self.assertTrue(bidding.auction_over(closed), closed)
        self.assertEqual(bidding.get_contract(closed)[:3].rstrip('NESW'), contract, closed)

    def test_running_from_a_double_ends_doubled(self):
        for passes in range(3):
            self.check(PAD + RUN + ['PASS'] * passes, '3CX')

    def test_a_redouble_does_not_stay_in(self):
        self.check(PAD + RUN + ['X', 'PASS', 'PASS', 'XX'], '3CX')
        self.check(PAD + RUN + ['X', 'XX', 'PASS'], '3CX')

    def test_never_doubled_stays_undoubled(self):
        self.check(PAD + ['1N', 'PASS', '2C', 'PASS', '2D'], '2D')


class TheyEscapeUndoubled(unittest.TestCase):
    def check(self, auction, expected):
        self.assertEqual(BotBid.they_escape_undoubled(PAD + auction), expected, auction)

    def test_ran_from_two_doubles(self):
        ran = ['1N', '2C', 'X', '2D', 'X', '2H']
        self.check(ran + ['PASS', 'PASS'], True)
        self.check(ran + ['PASS'], False)                       # partner can still double
        self.check(ran + ['X', 'PASS', 'PASS'], False)          # already doubled
        self.check(['1N', '2C', 'X', 'XX', 'PASS', '2D', 'X', 'PASS', 'PASS', 'XX', 'PASS', '2S', 'PASS', 'PASS'], True)

    def test_ordinary_auctions(self):
        self.check(['1N', '2C', 'X', '2D', 'PASS', 'PASS'], False)      # one double only
        self.check(['1H', 'X', '2H', 'X', '3H', 'PASS', 'PASS'], False) # they raised, they did not run
        self.check(['1N', 'PASS', '3N', 'PASS', 'PASS'], False)
        self.check(['1N', '2C', 'X', '2D', 'X', '2H', '3N', 'PASS', 'PASS'], False)  # our contract
        self.check(['PASS', 'PASS'], False)


if __name__ == '__main__':
    unittest.main()
