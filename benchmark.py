"""Paired games against fixed DouZero opponents. Run from repo root with V6.9 available."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
from functools import lru_cache
import random
import sys
import engine as e


@lru_cache(None)
def baseline(version="6.9"):
    from PyInstaller.archive.readers import CArchiveReader
    archive=CArchiveReader(f'dist/JJAdvisor-v{version}.exe').open_embedded_archive('PYZ.pyz')
    old={'__file__':e.__file__}
    search={}
    exec(archive.extract('endgame'),search)
    exec(archive.extract('engine'),old)
    old['evaluate']=search['evaluate']
    return old['suggest']


def play(seed):
    seat=seed%3
    deck=list(e.AllEnvCard)
    random.Random(seed).shuffle(deck)
    initial=[sorted(deck[:20]),sorted(deck[20:37]),sorted(deck[37:])]
    prefix=[]
    def game(new):
        hands=[h.copy() for h in initial]
        seq=[[],[]]
        shared=True
        for turn in range(180):
            p=turn%3
            h=hands[p]
            left,right=hands[p-1],hands[(p+1)%3]
            r,l=seq[-2:]
            hist=list(zip(seq[p:-2:3],seq[p+1:-2:3],seq[p+2:-2:3]))
            if new and shared and p!=seat:
                move=prefix[turn]
            else:
                policy=baseline()
                kwargs={}
                mode=sys.argv[2] if len(sys.argv)>2 else 'standard'
                if p==seat and (mode!='late' or turn>=15):
                    if new or mode=='resnet':
                        policy=e.suggest
                    pool=Counter(left+right)
                    bar=(pool[20]+pool[30],)+tuple(pool[x] for x in e.BAR_RANKS)
                    kwargs=dict(bar=bar,remaining=(len(left),len(right)))
                    if mode=='v85':
                        policy=e.suggest if new else baseline('8.4')
                        kwargs['resnet']=True
                    if mode=='resnet':
                        kwargs['resnet']=new
                    if mode=='deep' and new:
                        kwargs['deep']=True
                    if mode=='late':
                        # Joined after five rounds. Counters stabilize one
                        # frame after the hand on each subsequent turn.
                        hist=hist[5:]
                        if not new:
                            kwargs={}
                answer=policy(h,l,r,p,hist,**kwargs)
                move=[] if answer in ('要不起','不出') else e.cards(answer)
                if new and shared and move!=prefix[turn]:
                    shared=False
            if not new:
                prefix.append(move)
            assert move or l or r
            seq.append(move)
            for c in move:
                h.remove(c)
            if not h:
                return int((p==0)==(seat==0))
        raise RuntimeError(seed)
    return seat,game(False),game(True)


if __name__=='__main__':
    if len(sys.argv)>2 and sys.argv[2] not in ('standard','deep','late','resnet','v85'):
        raise SystemExit('Choose standard, deep, late, resnet or v85')
    start=int(sys.argv[3]) if len(sys.argv)>3 else 0
    counts=[Counter() for _ in range(3)]
    with ProcessPoolExecutor(5) as workers:
        for i,(seat,a,b) in enumerate(workers.map(play,range(start,start+int(sys.argv[1]))),1):
            counts[seat][a,b]+=1
            if i%150==0:
                print(i,counts,flush=True)
    print(counts)
