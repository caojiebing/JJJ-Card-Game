"""Offline checks for role selection, paired reports and search overrides."""
from threading import Event
from unittest.mock import patch

import benchmark as b
import engine as e


def profiles():
    assert [e.use_blend(e.ROLE_MODEL,i) for i in range(3)]==[True,False,False]
    assert all(e.use_blend(e.BLEND_MODEL,i) for i in range(3))
    rows=[]
    for seed in range(6):
        rows.append((seed,[(w,1,[.01],1,0,0,0,{'improved':1} if w else {}) for w in (0,1)]))
    result=list(b.paired_stats(rows,['old','new']))[-1]
    assert result['paired_p']==.03125 and result['gained']==6 and result['lost']==0
    assert result['changed_games']==result['changed_wins']==6


def pure_policy():
    from verify_endgame import counts

    # A deliberately suboptimal model must not be overridden, even by a
    # one-move finish, a guaranteed handoff or the near-tie heuristic.
    def choose_four(info,bottom):
        return e.np.array([1. if m==[4] else .995 for m in info.legal_actions])

    with patch.object(e.fpdou_policy,'scores',side_effect=choose_four), \
         patch.object(e,'blended_scores',side_effect=AssertionError('unexpected blend')):
        for hand,seat,pool,sizes in [('34567',0,'8877',(2,2)),('34Q',1,'789',(2,1))]:
            plans=[]
            assert e.suggest(e.cards(hand),[],[],seat,bar=counts(e.cards(pool)),remaining=sizes,
                             plan=plans,pure=True,secure=True,blend=True)=='4'
            assert not plans
        assert e.suggest([3],[4],[],1,pure=True)=='要不起'

    plans=[]
    e.suggest(e.cards('D34567'),[],[],0,bar=counts(e.cards('8899')),remaining=(2,2),plan=plans)
    info,seat,pools,sizes,_,values=plans[0]
    candidate=(info,seat,pools,sizes,info.legal_actions.index([3]),values)
    assert e.finish_only(candidate,Event())=='大王'
    assert e.finish_only(candidate,Event(),seconds=0)=='3'


def check_replies():
    plan=[]
    e.suggest(e.cards('22AKKTT998864'),[],[],0,bar=(0,2,3,2,2,2,0,1,1,0,2,3,1,0),
              remaining=(10,9),plan=plan)
    info,seat,pools,sizes,base,values=plan[0]
    challenger=next(j for j,m in enumerate(info.legal_actions) if j!=base and len(m)==2)
    original=e.show(info.legal_actions[base])
    target=info.legal_actions[challenger]
    def sample(info,seat,move,*args,**kwargs):
        return 1 if move==target else -1
    with patch.object(e.resnet_policy,'propose',return_value=challenger), \
         patch.object(e,'rollout',side_effect=sample):
        for confirmation,reason in [((0,0),'unverified'),((24,0),'unverified'),
                                    ((24,-2),'reply_conflict'),((24,4),'improved')]:
            report={}
            with patch.object(e,'confirm_change',return_value=confirmation):
                answer,_=e.deepen(plan[0],2,Event(),report,profile='verified',sample_cap=24)
            assert report['reason']==reason,report
            assert answer==(e.show(target) if reason=='improved' else original)


def feeds():
    from verify_endgame import counts

    def test(seat,hand,pool,sizes,bottom,left='',right=''):
        trace={}
        move=e.suggest(e.cards(hand),e.cards(left),e.cards(right),seat,
                       bar=counts(e.cards(pool)),remaining=sizes,bottom=e.cards(bottom),
                       trace=trace,plan=[])
        return move if trace['reason']=='partner_finish' else None

    assert test(1,'334K','447',(1,2),'7')=='3 3'
    assert test(1,'334K','457',(1,2),'7') is None
    assert test(2,'56K','39',(1,1),'3')=='5'
    assert test(2,'56K','39',(1,1),'9') is None
    assert test(2,'56K','39',(1,1),'') is None
    assert test(2,'56K','39',(1,1),'3','8')=='不出'
    assert test(2,'56K','39',(1,1),'3','','7') is None
    assert test(2,'56K','33339',(1,4),'333') is None


def verify_feed_outcomes():
    """Compare every claimed handoff in a small state space to minimax."""
    from collections import Counter
    from itertools import combinations_with_replacement
    from types import SimpleNamespace

    checked=hits=0
    hand=(4,6,6)
    for seat in (1,2):
        for pool in combinations_with_replacement((3,5,7,9),3):
            for left,right in (([],[]),([3],[]),([],[3]),([5],[3])):
                for sizes in ((1,2),(2,1)):
                    for known in ((),(pool[0],),(pool[-1],)):
                        if Counter(pool+hand+tuple(left+right))-e.DECK:
                            continue
                        checked+=1
                        moves=e.legal(hand,tuple(left or right))
                        info=SimpleNamespace(card_play_action_seq=[right,left],legal_actions=moves,three_landlord_cards=known)
                        feed=e.cooperation.finish_feed(info,seat,[pool],sizes)
                        if feed is not None:
                            hits+=1
                            wins,n=e.evaluate(hand,[feed],seat,left,right,[pool],sizes[1],known=known)
                            assert wins==[n],(seat,hand,pool,left,right,sizes,known,feed,wins,n)
    assert checked==960 and hits>=231


def counters():
    from verify_endgame import counts
    trace={}
    plan=[]
    hand=e.cards('47TQK2')
    e.suggest(hand,[],[],0,bar=counts(e.cards('4444')),remaining=(2,2),trace=trace,plan=plan)
    assert not plan and not trace['reliable'] and trace['counter_conflict']
    assert not e.late_pools(e.DECK,counts([3]),(None,1))
    seen=[]
    def score(info,bottom):
        seen.append(tuple(info.other_hand_cards))
        return e.np.full(len(info.legal_actions),float(30 in info.other_hand_cards))
    with patch.object(e.fpdou_policy,'scores',side_effect=score):
        e.suggest(hand,[],[],0,bar=counts(e.cards('X567')),remaining=(2,2),trace=trace,plan=plan)
        assert seen==[(5,6,7,20),(5,6,7,30)]
        assert trace['joker_ambiguous'] and all(v==.5 for _,v in trace['all_scores'])
        seen.clear()
        e.suggest(hand,[],[],1,bar=counts(e.cards('X567')),remaining=(2,2),
                  bottom=[20],trace=trace,plan=[])
        assert seen==[(5,6,7,20)] and not trace['joker_ambiguous']


def splits():
    from collections import Counter
    from itertools import combinations
    from endgame import deals
    for pool in [(),(3,3,4),(3,3,3,3,4,4,5,6,7),tuple(range(3,11))]:
        for n in range(len(pool)+1):
            expected=Counter(combinations(pool,n))
            actual=list(deals(pool,n))
            assert [(r,w) for r,l,w in actual]==list(expected.items())
            assert all(sorted(r+l)==list(pool) for r,l,w in actual)


def auctions():
    import bidding
    import evaluate_bids
    h=e.cards('DX22AAKKQQJJ99887')
    weak=e.cards('33445566778899TJK')
    with patch.object(bidding,'probability',return_value=.72):
        assert bidding.choose(h,3,'wp')==3
        assert bidding.choose(h,3,'guarded')==0
        assert bidding.choose(h,2,'guarded')==2
    with patch.object(bidding,'coefficients',side_effect=OSError):
        assert bidding.choose(h,2,'guarded')==e.bid_score(h,2)
    stats=evaluate_bids.compare([(h,3,[],4),(h,1,[],-2),(weak,3,[],16)])
    assert stats['legacy']==dict(eligible=3,calls=2,landlord=2,wins=1,net_units=6,loss_units=6)


def losses():
    import json
    from io import BytesIO
    from zipfile import ZipFile
    import train_loss_mix as train
    from verify_endgame import counts
    from collections import defaultdict

    row=dict(turn=1,seat=0,actual='Q',final='Q',matched=True,reliable=True,
             cards=['47TQK2','',''],history=[],used_counts=[counts(e.cards('345779A')),[3,4]],
             scores=[['2',0],['Q',1]],source='next_hand')
    game=dict(session='s',deal=1,deal_id='s1')
    with BytesIO() as data:
        with ZipFile(data,'w') as z:
            rows=[dict(game,event='deal_end',review=[row,dict(row,turn=2,gaps=True)]),
                  dict(game,event='outcome_mark',result='loss'),
                  dict(game,event='deal_end',deal_id='s2',review=[row],outcome={'result':'loss'})]
            z.writestr('decisions.jsonl','\n'.join(map(json.dumps,rows)))
        result=train.train(data)
        assert result['counts']==dict(malformed=0,manual_losses=1,labeled_turns=1),result
        assert result['roles']['landlord']['status']=='insufficient_data'
    samples=[defaultdict(list) for _ in range(3)]
    for i in range(100):
        samples[0][str(i)]=[[.7,.3,0,.1,.2]]*2
    fit=train.fit(samples)['landlord']
    assert fit['candidate_wp_weight']==.5 and fit['held_out_regret']==0
    assert fit['train_games']+fit['test_games']==100


if __name__=='__main__':
    profiles()
    pure_policy()
    check_replies()
    feeds()
    verify_feed_outcomes()
    counters()
    splits()
    auctions()
    losses()
    print('Policy checks OK')
