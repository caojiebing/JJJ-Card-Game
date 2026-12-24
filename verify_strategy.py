from engine import cards, suggest, remaining_cards, DECK, safe_finish
from collections import Counter
from unittest.mock import patch

def choose(hand, bar, left=''):
    return suggest(cards(hand),cards(left),[],0,bar=bar)

# Three remaining low singles. K is unbeatable and the consecutive pairs finish.
low=(0,0,0,0,0,0,0,0,0,0,0,1,1,1)
assert choose('334455K',low)=='K'
assert choose('334455K',low,'6')=='K'
assert choose('34567AA',low)=='A A'
assert choose('34567',low)=='3 4 5 6 7'
assert choose('33',low,'44')=='要不起'
assert choose('34567DX',None)=='小王 大王'
assert choose('345679999',low)=='9 9 9 9'
# Either a rocket or a hidden bomb prevents claiming control.
for unseen in ['XD','8888','A']:
    assert safe_finish(cards('334455K'),[cards('K')],Counter(cards(unseen)),None) is None
assert remaining_cards(DECK,(1,2,3,4,1))[30]==1
assert remaining_cards(DECK,(0,2,3,4,1))[30]==0
assert remaining_cards(DECK,(0,5,0,0,0))==DECK
# Allow the model to pass even if a non-bomb reply has a similar score.
import numpy as np
with patch('engine.scores',return_value=np.array([0.,.005])):
    assert choose('345',None,'4')=='不出'
print('Strategy OK')
