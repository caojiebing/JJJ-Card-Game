"""Standard-mode short-horizon and public-information guardrails."""
from threading import Event
from unittest.mock import patch
import engine as e
from verify_endgame import counts


def verify():
    moves=[[],[13],[30],[9]*4]
    assert e.control_changes(moves,[0,3],0,0,(16,19),True)
    assert e.control_changes(moves,[1,2],1,1,(16,17),False)
    assert not e.control_changes(moves,[0,3],0,0,(16,19),False)
    assert not e.control_changes(moves,[0,1],0,0,(16,19),True)
    assert not e.control_changes(moves,[0,3],0,3,(16,19),True)
    assert not e.control_changes(moves,[0,3],0,0,(4,19),True)

    # Both policies pass on a teammate's single. A bomb is still allowed if
    # completed games, not just a short lead, support playing it.
    plans=[]
    hand=e.cards('333447889999TJJQQ')
    pool=sorted((e.DECK-e.Counter(hand+[11,8])).elements())
    def choose_pass(role,obs,**kw):
        v=e.np.zeros(len(obs['x_batch']))
        v[-1]=1.
        return v
    with patch.object(e,'scores',side_effect=choose_pass):
        e.suggest(hand,[11],[8],2,bar=counts(pool),remaining=(16,19),plan=plans)
    plan=plans[0]
    info,_,_,_,base,_=plan
    assert info.legal_actions[base]==[]
    for winning in (True,False,None):
        def outcomes(info,seat,move,right,left,depth,*args):
            if depth==8:
                return 1. if move==[9]*4 else -1.
            assert depth==3*(len(hand)+len(pool)) and move in ([],[9]*4)
            if winning is None:
                raise TimeoutError
            return 1. if (move==[9]*4)==winning else -1.
        with patch.object(e.resnet_policy,'propose',return_value=base),patch.object(e,'rollout',side_effect=outcomes):
            trace={}
            answer,_=e.deepen(plan,2,Event(),trace,sample_cap=24)
            assert trace['control_check'] and trace['finish_sample'] and trace['screen_trials']==24
            assert answer==('9 9 9 9' if winning else '不出')
            assert trace['reason']==('incomplete' if winning is None else 'improved' if winning else 'small_gain')
    with patch.object(e.resnet_policy,'propose',return_value=base),patch.object(e,'rollout',return_value=0.):
        trace={}
        e.deepen(plan,2,Event(),trace,sample_cap=24)
        assert not trace.get('control_check')

    for seat in (0,1,2):
        plans=[]
        with patch.object(e,'scores',side_effect=choose_pass):
            answer=e.suggest([3,4,9],[],[6],seat,bar=counts([5,7,8,10]),
                             remaining=(3,1),plan=plans,secure=True)
        if seat==1:
            assert answer=='不出'
        else:
            assert answer=='9' and e.deepen(plans[0],4,Event())[0]=='9'
    # The next landlord's last card is a known ace. Passing or playing
    # a small single loses immediately, but 2 and a joker both stop it.
    pool=e.cards('3456789TA')
    plans=[]
    e.suggest(e.cards('59K2X'),[4],[],2,bar=counts(pool),remaining=(8,1),
              bottom=[14],plan=plans,secure=True)
    filtered=e.secure_finish.take_control(plans[0])
    assert filtered[0].legal_actions==[[17],[20]]
    assert [] in plans[0][0].legal_actions
    # Without a known bottom card a lower enemy single is possible.
    plans[0][0].three_landlord_cards=[]
    assert e.secure_finish.take_control(plans[0]) is plans[0]
    plans=[]
    e.suggest([12,13,14],[],[],0,bar=counts([3,4,5,6]),remaining=(2,2),plan=plans)
    trace={}
    e.deepen(plans[0],4,Event(),trace)
    assert trace['proof_worlds']==6 and trace['reason']=='forced_finish'


if __name__=='__main__':
    verify()
    print('V10.9 OK')
