import sys
import re
from collections import deque
from typing import NamedTuple

class Deal(NamedTuple):
    dealer: str
    vulnerable: str
    hands: str


def load(fin):
    boards = [] 
    scores = []
    auction_lines = []
    inside_auction_section = False
    inside_scoring_section = False
    dealer, vulnerable = None, None
    hands_nesw = None
    recommendation = None
    scoring_lines = []
    open_comment = False
    for line in fin:
        # Track { } commentary (e.g. a hand diagram), which may span several
        # lines and contain blank lines: those must not end the board.
        # PBN comments do not nest; a tag line closes an unterminated one.
        if line.startswith('['):
            open_comment = False
        in_comment = open_comment or line.lstrip().startswith('{')
        if '{' in line or '}' in line:
            open_comment = line.rfind('{') > line.rfind('}')
        if line.startswith("% PBN") or (line == "\n" and not in_comment):
            if dealer != None:
                board = {
                    'deal': ' '.join(hands_nesw),      
                    'auction': dealer + " " + vulnerable + " " + ' '.join(auction_lines),
                    'recommendation': recommendation
                }
                boards.append(board)            
                if len(scoring_lines) > 0:
                    score = re.sub(r'(?<! )\n(?! )', ' ', ''.join(scoring_lines))
                    score = score.replace('{','').replace('}','').upper()
                    scores.append(score.split())
                auction_lines = []
                scoring_lines = []
                dealer= None
                recommendation = None
        if inside_auction_section:
            if line.startswith('[') or line == "\n" or in_comment:  # Next tag, end of board or commentary
                inside_auction_section = False
            else:
                # Convert bids
                line = line.strip().replace('.','').upper().replace("NT","N").replace("PASS","P").replace("DOUBLE","X").replace("REDOUBLE","XX").replace('AP','P P P')
                # Remove extra spaces
                line = re.sub(r'\s+', ' ', line)
                # update alerts
                line = re.sub(r' =\d{1,2}=', '*', line)
                auction_lines.append(line)  

        if inside_scoring_section:
            if line.startswith('[') :  # Check if it's the start of the next tag
                inside_scoring_section = False
            else:
                scoring_lines.append(line)  

        # A PBN comment can carry the recommended (facit) auction, e.g.
        # { RP 1F29 "Beginner Review I" #1 -- recommended auction: 1N P 2N P P }
        if not inside_auction_section and not inside_scoring_section:
            match = re.search(r'recommended auction:\s*(.*?)\s*\}?\s*$', line, re.IGNORECASE)
            if match:
                recommendation = re.sub(r'\s+', ' ', match.group(1)).upper().replace("NT", "N").replace("PASS", "P")

        if line.startswith('[Dealer'):
            dealer = extract_value(line)
        if line.startswith('[Scoring'):
            inside_scoring_section = True
            continue
            
        if line.startswith('[Vulnerable'):
            vuln_str = extract_value(line)
            vulnerable = {'NS': 'N-S', 'EW': 'E-W', 'All': 'Both'}.get(vuln_str, vuln_str)
        if line.startswith('[Deal '):
            hands_pbn = extract_value(line)
            [seat, hands] = hands_pbn.split(':')
            hands_nesw = [''] * 4
            first_i = 'NESW'.index(seat)
            for hand_i, hand in enumerate(hands.split()):
                hands_nesw[(first_i + hand_i) % 4] = hand
        if line.startswith('[Auction'):
            inside_auction_section = True
            continue  
    
    if dealer != None:
        board = {
            'deal': ' '.join(hands_nesw),      
            'auction': dealer + " " + vulnerable + " " + ' '.join(auction_lines),
            'recommendation': recommendation
        }
        boards.append(board)      
        if len(scoring_lines) > 0:
            score = re.sub(r'(?<! )\n(?! )', ' ', ''.join(scoring_lines))
            score = score.replace('{','').replace('}','')
            scores.append(score.split())
    return boards, scores

def extract_value(s: str) -> str:
    return s[s.index('"') + 1 : s.rindex('"')]

if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("Usage: python pbn2ben.py input_file.pbn")
        sys.exit(1)
    
    input_file = sys.argv[1]
    try:
        with open(input_file, "r", encoding='utf-8') as file:  # Open the input file with UTF-8 encoding
            lines = file.readlines()
        
        with open('input.ben', 'w', encoding='utf-8') as file:  # Open the output file with UTF-8 encoding
            boards, score = load(lines)
            for board in boards:
                file.write(board['deal'] + "\n" + board['auction'] + "\n")
            print("File input.ben generated")
    except Exception as ex:
        print('Error:', ex)
        raise ex
