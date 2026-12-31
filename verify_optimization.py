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


if __name__=='__main__':
    profiles()
    check_replies()
    feeds()
    print('Policy checks OK')
