"""Fixed WP self-play labels. Split by seed before fitting the bid model."""
import benchmark as b
import bidding
import numpy as np
import json
from pathlib import Path

DATA=Path('build/bid100.jsonl')


def label(seed):
    # WP plays all positions. Convert the rotating evaluator's win to landlord win.
    win=b.simulate(seed,'wp',24,2.6)[0]
    return seed,int(bool(win)==(seed%3==0))


def generate():
    DATA.parent.mkdir(exist_ok=True)
    done=dict(json.loads(line) for line in DATA.read_text().splitlines()) if DATA.exists() else {}
    with DATA.open('a') as out,b.ProcessPoolExecutor(4) as pool:
        for row in pool.map(label,(s for s in range(100000,110000) if s not in done),chunksize=8):
            print(json.dumps(row),file=out,flush=True)
            if row[0]%1000==999:
                print(row[0]+1-100000,flush=True)


def examples(labels=None):
    if labels is None:
        labels=dict(json.loads(line) for line in DATA.read_text().splitlines())
        if set(labels)!=set(range(100000,110000)):
            raise ValueError('Incomplete training set')
    for seed in sorted(labels):
        deck=list(b.e.DECK.elements())
        b.random.Random(seed).shuffle(deck)
        # Simulate seats before us using the old bidding rule. A 3 ends bidding.
        high=0
        for start in (20,37)[:seed%3]:
            high=max(high,b.e.bid_score(deck[start:start+17],high+1))
            if high==3:
                break
        if high<3:
            yield seed,deck[:17],high+1,labels[seed]


def fit():
    rows=list(examples())
    x=np.array([bidding.features(h,m) for _,h,m,_ in rows],float)
    y=np.array([win for *_,win in rows])
    train=np.array([seed<108000 for seed,*_ in rows])
    a=x[train]
    w=np.zeros(a.shape[1])
    for _ in range(12):
        p=1/(1+np.exp(-a@w))
        hessian=(a.T*(p*(1-p)))@a+np.eye(len(w))*2
        w-=np.linalg.solve(hessian,a.T@(p-y[train])+2*w)
    # More competition cannot be treated as a reason to raise.
    w[-2:]=np.minimum(w[-2:],0.)
    print('train/test',train.sum(),(~train).sum(),'auction coefficients',w[-2:])
    test=y[~train]
    p=1/(1+np.exp(-x[~train]@w))
    old=np.array([b.e.bid_score(h,m) for s,h,m,_ in rows if s>=108000])
    minimum=np.array([m for s,h,m,_ in rows if s>=108000])
    new=np.digitize(p,[.52,.60,.70])
    new[new<minimum]=0
    for name,scores in [('legacy',old),('model',new)]:
        print(name,'bids',sum(scores>0),'wins',sum(test[scores>0]),
              'signed bid units',sum(scores*(2*test-1)))
    print('Brier',np.mean((p-test)**2),'constant',np.mean((y[train].mean()-test)**2))
    target=b.e.DATA/'bid100.json'
    if target.exists():
        if not np.allclose(json.loads(target.read_text()),w):
            raise ValueError('重新训练的参数与现有模型不同，保留原文件')
    else:
        with target.open('x') as out:
            json.dump(w.tolist(),out)


if __name__=='__main__':
    generate()
    fit()
