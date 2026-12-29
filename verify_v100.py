"""Offline regression checks for auction visibility, reuse and paired results."""
from unittest.mock import patch
from tempfile import TemporaryDirectory
from pathlib import Path
from threading import Event
import benchmark as b
import advisor
import bidding
import engine as e


def verify():
    h=e.cards('DX22AAKKQQJJ99887')
    w=bidding.coefficients()
    ps=[bidding.probability(h,i,w) for i in (1,2,3)]
    assert ps[0]>=ps[1]>=ps[2]
    for floor in (1,2,3):
        assert bidding.recommend(h,floor)==3
        assert bidding.recommend(e.cards('33445566778899TJK'),floor)==0
    with patch.object(bidding,'coefficients',side_effect=OSError()):
        assert bidding.recommend(h,1)==e.bid_score(h,1)
    with patch.object(advisor,'SEARCH_PROFILE','combined'):
        session=advisor.Advisor()
        frame=(('DX22AAKKQQJJ99887','',''),-1,'bid3')
        trace={}
        session.update(frame)
        assert session.update(frame,trace=trace)=='建议叫 3 分'
        assert trace['prior_high']==2 and trace['bid_wp']>.7
    with TemporaryDirectory() as tmp:
        path=Path(tmp)/'test.jsonl'
        assert not b.checkpoint(path,['classic'],24,2.6)
        with path.open('a') as out:
            print('[12, [1]]',file=out)
        assert b.checkpoint(path,['classic'],24,2.6)=={12:[1]}
        try:
            b.checkpoint(path,['combined'],24,2.6)
        except ValueError:
            pass
        else:
            raise AssertionError('mixed strategies')
    e._warm_models()
    plans=[]
    e.suggest(e.cards('2AAQQJJ843'),[12],[10],0,
              bar=(0,1,1,3,1,1,1,1,3,3,1,1,1,2),remaining=(10,10),plan=plans)
    info,seat,pools,sizes,base,_=plans[0]
    for right,left,_ in e.sampled_deals(pools,sizes,seat,(),5):
        for first in info.legal_actions[:3]:
            args=(info,seat,first,right,left,8,float('inf'),Event())
            prefix=[]
            ref=e.rollout(*args,prefix=prefix)
            assert e.rollout(*args,second=True,prefix=prefix,reference=ref)==e.rollout(*args,second=True)
    print('V10.0 OK')


if __name__=='__main__':
    verify()
