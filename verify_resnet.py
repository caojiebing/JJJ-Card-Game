"""Local ResNet verification, no screenshots or player data required."""
import time
from unittest.mock import patch
import numpy as np
import engine as e
import resnet_policy as rp
from advisor import Advisor


def verify():
    for role in e.ROLES:
        with np.load('build/resnet/'+role+'.npz') as reference:
            y=rp.session(role).run(None,{'z':reference['z'],'x':reference['x']})[0]
            np.testing.assert_allclose(y,reference['y'],atol=2e-5,rtol=1e-4)
            print(role,'max abs error',abs(y-reference['y']).max())
    hand=e.cards('33445789TJJQKA22X')
    with patch('resnet_policy.features',wraps=rp.features) as inputs:
        e.suggest(hand,[6],[],1,resnet=True)
        info,seq=inputs.call_args.args
        assert seq==[[6]]
        z=rp.features(info,seq)
        assert z.shape==(40,54) and z[1].sum()==3
        assert z[2].sum()==17 and z[3].sum()==36 and z[5].sum()==1
        assert np.all(z[8:39]==-1) and z[39].sum()==1
        z=rp.features(info,[[6],[]])
        assert not z[38].any() and z[39].sum()==1
    frame=(('33445789TJJQKA22X','6',''),1,'play')
    app=Advisor()
    app.resnet=True
    app.update(frame)
    with patch('resnet_policy.predict',side_effect=RuntimeError('failure')):
        message=app.update(frame)
    assert app.fallback and not app.resnet and message and not app.history
    app.resnet=True
    app.fallback=False
    with patch('resnet_policy.predict',wraps=rp.predict) as predict:
        app.update(frame)
        assert predict.call_count==1 and not app.fallback
    rng=np.random.default_rng(723)
    durations=[]
    for i in range(300):
        h=sorted(rng.permutation(e.AllEnvCard)[:17 if i%3 else 20].tolist())
        t=time.perf_counter()
        move=e.suggest(h,[],[],i%3,resnet=True)
        durations.append((time.perf_counter()-t)*1000)
        assert e.cards(move)
    print('300 leads ms (median, p95, max)',np.percentile(durations,[50,95,100]))


if __name__=='__main__':
    verify()
