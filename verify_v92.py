"""Team outcomes and live decision thresholds, without capture or API calls."""
from threading import Event
from time import perf_counter
from unittest.mock import patch

import engine as e
from verify_endgame import counts
from verify_v80 import replay


def team_outcomes():
    for seat in range(3):
        plans=[]
        e.suggest(e.cards('37'),[],[],seat,bar=counts([3,8]),remaining=(1,1),plan=plans)
        info=plans[0][0]
        def play(move,right,left):
            return e.rollout(info,seat,move,right,left,12,perf_counter()+2,Event())
        # Swap the hidden cards. The same lead now lets the other seat finish.
        assert play([7],[8],[3])==(1 if seat==1 else -1)
        assert play([7],[3],[8])==(1 if seat==2 else -1)
        assert play([7],[6],[5])==1


def feed_partner():
    def check(seat,left,right,pool):
        trace={}
        move=e.suggest(e.cards('38QQ'),e.cards(left),e.cards(right),seat,
                       bar=counts(e.cards(pool)),remaining=(4,1),trace=trace,plan=[])
        return move,trace['reason']
    assert check(1,'','','45679')==('3','partner_finish')
    assert check(1,'4','','56789')==('不出','partner_finish')
    assert check(1,'','9','34567')==('不出','partner_finish')
    for seat in (0,2):
        assert check(seat,'','','45679')[1]!='partner_finish'
    assert check(1,'','','34567')[1]!='partner_finish'
    assert list(e.tactical_choices([[3],[8],[14]],2,(1,8),1,[0,1,0]))==[0]


def close_call():
    plan=replay('9QQA222X','A','',1,[('','33344478',''),('','66','JJ'),
                ('','','456789'),('','','K')],counts(e.cards('35556778899TTTTJJQQKKKAA2D')),
                (9,17),'33K')
    info,seat,pools,sizes,base,values=plan
    assert info.legal_actions[base]==[20]
    def trials(*args):
        choices=args[3]
        for i in range(576):
            # A small but consistent team advantage only after enough trials.
            yield ([],[],1),e.np.array([1. if not info.legal_actions[j] or i%48 else -1.
                                       for j in choices]),None
    trace={'clock_seconds':15}
    with patch.object(e,'_ordered_trials',side_effect=trials):
        move,_=e.deepen(plan,4,Event(),trace)
    assert move=='不出' and trace['reason']=='improved' and trace['trials']==576,trace


if __name__=='__main__':
    team_outcomes()
    feed_partner()
    close_call()
    print('V9.2 OK')
