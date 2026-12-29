"""Local ResNet verification, no screenshots or player data required."""
import time
from unittest.mock import patch
import numpy as np
import engine as e
import resnet_policy as rp
from threading import Event
from pathlib import Path
from verify_endgame import counts


def verify():
    for role in e.ROLES:
        ref=Path('build/resnet')/(role+'.npz')
        if not ref.exists():
            continue
        with np.load(ref) as reference:
            y=rp.session(role).run(None,{'z':reference['z'],'x':reference['x']})[0]
            np.testing.assert_allclose(y,reference['y'],atol=2e-5,rtol=1e-4)
            print(role,'max abs error',abs(y-reference['y']).max())
    from collections import Counter
    def plan(hand,seat,left=(),right=()):
        plans=[]
        h=e.cards(hand)
        unseen=list((e.DECK-Counter(h+list(left)+list(right))).elements())
        sizes=(20-len(left) if seat==1 else 17-len(left),
               20-len(right) if seat==2 else 17-len(right))
        e.suggest(h,list(left),list(right),seat,bar=counts(unseen),remaining=sizes,plan=plans)
        return plans[0]

    down=plan('33445789TJJQKA22X',1,[6])
    up=plan('33445789TJJQKA22X',2,[],[6])
    lead=plan('334567788889TJJQKAAA',0)
    for p,history in [(lead,[]),(down,[[6]]),(up,[[6],[]])]:
        info=p[0]
        with patch.object(rp,'features',wraps=rp.features) as inputs:
            choice=rp.propose(info)
            assert inputs.call_args.args[1]==history
            assert 0<=choice<len(info.legal_actions)
        z=rp.features(info,history)
        assert z[1].sum()==3 and z[2].sum()==len(info.player_hand_cards)
        assert z[3].sum()==sum(p[3]) and np.all(z[8:40-len(history)]==-1)
    assert not rp.features(up[0],[[6],[]])[38].any()

    def run(win):
        trace={}
        def outcome(info,seat,m,*args):
            return float(win if m==[3] else 0)
        with patch.object(e,'rollout',side_effect=outcome),patch.object(
                e,'LEVELS',(*e.LEVELS[:4],('test',5.,7,16,32))):
            move=e.deepen(lead,4,Event(),trace)[0]
        return move,trace
    move,trace=run(1)
    assert trace['resnet_added'] and trace['resnet_move']==move=='3'
    assert trace['candidates'].count('3')==1
    base=e.show(lead[0].legal_actions[lead[4]])
    assert run(-1)[0]==base
    with patch.object(rp,'predict',side_effect=RuntimeError()):
        move,trace=run(1)
        assert move==base and trace['resnet_error']=='RuntimeError'
    with patch.object(rp,'predict') as predict:
        stopped=Event()
        stopped.set()
        assert e.deepen(lead,4,stopped)[0]==base
        predict.assert_not_called()

    rng=np.random.default_rng(723)
    durations=[]
    for _ in range(60):
        h=sorted(rng.permutation(e.AllEnvCard)[:20].tolist())
        p=plan(e.show(h),0)
        t=time.perf_counter()
        assert 0<=rp.propose(p[0])<len(p[0].legal_actions)
        durations.append((time.perf_counter()-t)*1000)
    print('60 leads ms (median, p95, max)',np.percentile(durations,[50,95,100]))


if __name__=='__main__':
    verify()
