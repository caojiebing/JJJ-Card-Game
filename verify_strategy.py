from engine import cards, suggest, remaining_cards, DECK, safe_finish
from collections import Counter
from unittest.mock import patch

def choose(hand, bar, left=''):
    return suggest(cards(hand),cards(left),[],0,bar=bar)

# A policy preference must survive a previously forced safe lead.
import numpy as np
def prefer_three(info,bottom):
    result=np.zeros(len(info.legal_actions))
    result[info.legal_actions.index([3])]=1.
    return result

low=(0,0,0,0,0,0,0,0,0,0,0,1,1,1)
with patch('engine.fpdou_policy.scores',side_effect=prefer_three) as policy:
    assert choose('334455K',low)=='3'
    assert policy.called
    assert choose('34567DX',None)=='3'
    assert choose('345679999',low)=='3'
assert choose('34567',low)=='3 4 5 6 7'
assert choose('33',low,'44')=='要不起'
# Either a rocket or a hidden bomb prevents claiming control.
for unseen in ['XD','8888','A']:
    assert safe_finish(cards('334455K'),[cards('K')],Counter(cards(unseen)),None) is None
assert remaining_cards(DECK,(1,2,3,4,1))[30]==1
assert remaining_cards(DECK,(0,2,3,4,1))[30]==0
assert remaining_cards(DECK,(0,5,0,0,0))==DECK
# Allow the model to pass even if a non-bomb reply has a similar score.
with patch('engine.fpdou_policy.scores',return_value=np.array([0.,.005])):
    assert choose('345',None,'4')=='不出'
print('Strategy OK')
