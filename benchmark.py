"""Paired games against fixed DouZero opponents. Only legacy standard/late modes require V6.9."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
from functools import lru_cache
import math
import random
import sys
import json
from pathlib import Path
from hashlib import sha256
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
                    if new:
                        policy=e.suggest
                    pool=Counter(left+right)
                    bar=(pool[20]+pool[30],)+tuple(pool[x] for x in e.BAR_RANKS)
                    kwargs=dict(bar=bar,remaining=(len(left),len(right)))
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


def resolve_policy(profile,seat):
    if profile=='role':
        return 'blend' if e.use_blend(e.ROLE_MODEL,seat) else 'fpdou'
    return profile


def simulate(seed,profile,cap,seconds,level=2):
    profile=resolve_policy(profile,seed%3)
    blend=profile=='blend-classic'
    if profile in ('role-classic','role-verified','role-initial'):
        blend=e.use_blend(e.ROLE_MODEL,seed%3)
        profile=profile.removeprefix('role-')
    elif blend:
        profile='classic'
    from threading import Event
    from time import perf_counter
    seat=seed%3
    deck=list(e.DECK.elements())
    random.Random(seed).shuffle(deck)
    bottom=sorted(deck[17:20])
    game=e.GameEnv(None)
    game.card_play_init(dict(landlord=sorted(deck[:20]),landlord_down=sorted(deck[20:37]),
                             landlord_up=sorted(deck[37:]),three_landlord_cards=bottom.copy()))
    times=[]
    searches=slow=insufficient=errors=0
    changes=Counter()
    while not game.game_over:
        info=game.game_infoset
        role=info.player_position
        moves=info.legal_actions
        measured=role==e.ROLES[seat] and len(moves)>1
        if measured:
            start=perf_counter()
        if len(moves)==1:
            move=moves[0]
        elif role!=e.ROLES[seat] or profile=='wp':
            move=moves[int(e.np.argmax(e.scores(role,e.get_obs(info))))]
        elif profile in ('fpdou','blend'):
            scorer=e.blended_scores if profile=='blend' else e.fpdou_policy.scores
            move=moves[int(e.np.argmax(scorer(info)))]
        elif profile=='resnet-only':
            move=moves[e.resnet_policy.propose(info)]
        else:
            seq=[[],[]]+info.card_play_action_seq
            right,left=seq[-2:]
            hist=list(zip(seq[seat:-2:3],seq[seat+1:-2:3],seq[seat+2:-2:3]))
            unseen=Counter(info.other_hand_cards)
            bar=(unseen[20]+unseen[30],)+tuple(unseen[x] for x in e.BAR_RANKS)
            sizes=tuple(info.num_cards_left_dict[e.ROLES[i]] for i in (seat-1,(seat+1)%3))
            plans=[]
            answer=e.suggest(info.player_hand_cards,left,right,seat,hist,bar,sizes,
                             bottom=bottom,plan=plans,blend=blend,secure=profile in ('initial','finish','classic','verified','secure','legacy1013','legacy1014'))
            # The budget is end-to-end. Keep a small scheduling margin and
            # never score an override that missed the simulated deadline.
            remaining=seconds-(perf_counter()-start)-min(.05,.05*seconds)
            if plans and profile=='finish':
                initial=answer
                answer=e.finish_only(plans[0],Event(),seconds=min(.08,max(0.,remaining)))
                if answer!=initial:
                    changes['forced_finish']+=1
            if plans and profile not in ('fast','initial','finish') and remaining>0:
                report={}
                searches+=1
                initial=answer
                answer,_=e.deepen(plans[0],level,Event(),report,remaining,profile=profile,sample_cap=cap)
                if perf_counter()-start>seconds:
                    answer=initial
                insufficient+=report.get('mode')=='sample' and report['trials']<24
                errors+='resnet_error' in report
                if answer!=initial:
                    changes[report.get('criterion') or report.get('reason','unknown')]+=1
            move=[] if answer in ('不出','要不起') else e.cards(answer)
            if move not in moves:
                raise ValueError((seed,role,answer,moves))
        if measured:
            times.append(perf_counter()-start)
            slow+=times[-1]>seconds
        game.players=[role]
        game.step(None,move)
    win=int((game.winner=='landlord')==(seat==0))
    score=(2*win-1)*(2 if seat==0 else 1)*(2**game.bomb_num)
    return win,score,times,searches,slow,insufficient,errors,dict(changes)


def pair(args):
    seed,profiles,*settings=args
    # The role policy is exactly one of the two pure-policy paths. Reuse
    # identical deterministic games only, never timed search results.
    results=[]
    cache={}
    for p in profiles:
        p=resolve_policy(p,seed%3)
        if p not in cache:
            result=simulate(seed,p,*settings)
            if p in ('fpdou','blend'):
                cache[p]=result
        else:
            result=cache[p]
        results.append(result)
    return seed,results


def checkpoint(path,profiles,cap,seconds,level=2):
    # Never mix results from different strategies, weights or budgets.
    files=[*sorted((Path(__file__).parent/"upstream/douzero/env").glob("*.py")),Path(__file__),Path(e.secure_finish.__file__),Path(e.cooperation.__file__),Path(e.tempo.__file__),Path(e.hand_plan.__file__),Path(e.control.__file__),Path(e.__file__),Path(e.resnet_policy.__file__),
           Path(e.fpdou_policy.__file__),*sorted(e.DATA.glob('fpdou_*.onnx')),
           Path(e.evaluate.__code__.co_filename),*sorted(e.DATA.glob('resnet_*.onnx')),
           *(e.DATA/(role+'.npz') for role in e.ROLES)]
    signature=[profiles,cap,seconds,level,[sha256(f.read_bytes()).hexdigest() for f in files]]
    path.parent.mkdir(parents=True,exist_ok=True)
    if not path.exists():
        with path.open('x') as out:
            print(json.dumps(signature),file=out)
    done={}
    with path.open() as src:
        if json.loads(src.readline())!=signature:
            raise ValueError('评测参数、代码或模型已变化，请使用新的记录文件')
        for line in src:
            seed,values=json.loads(line)
            done[seed]=values
    return done


def paired_stats(rows, profiles):
    """Pair by seed. Report exact two-sided McNemar p against the first policy."""
    for seat,role in enumerate([*e.ROLES,'all']):
        group=[r for seed,r in rows if seat==3 or seed%3==seat]
        if not group:
            continue
        for i,name in enumerate(profiles):
            values=[r[i] for r in group]
            times=[t for v in values for t in v[2]]
            diff=Counter(r[i][0]-r[0][0] for r in group)
            gained,lost=diff[1],diff[-1]
            n=gained+lost
            tail=sum(math.comb(n,k) for k in range(min(gained,lost)+1))
            wins=sum(v[0] for v in values)
            changed=[v for v in values if v[7]]
            reasons=Counter()
            for v in changed:
                reasons.update(v[7])
            yield dict(changes=dict(reasons),changed_games=len(changed),
                       changed_wins=sum(v[0] for v in changed),role=role,profile=name,games=len(group),wins=wins,
                       win_pct=round(100*wins/len(group),3),gained=gained,lost=lost,
                       delta_pp=round(100*(gained-lost)/len(group),3),
                       paired_p=min(1.,2*tail/(1<<n)),
                       mean_units=round(sum(v[1] for v in values)/len(group),4),
                       decisions=len(times),p95_ms=round(e.np.percentile(times,95)*1000,2) if times else None,
                       over_budget_pct=round(100*sum(v[4] for v in values)/len(times),2) if times else None,
                       searches=sum(v[3] for v in values),under24=sum(v[5] for v in values),
                       model_errors=sum(v[6] for v in values))


def evaluate():
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('count',type=int)
    parser.add_argument('mode',choices=['deep','resnet','paired'])
    parser.add_argument('seed',type=int,nargs='?',default=0)
    parser.add_argument('--profiles',nargs='+',choices=['wp','role','role-classic','role-verified','fpdou','blend','blend-classic','resnet-only','fast','initial','role-initial','finish','classic','verified','legacy1013','legacy1014','dual','history','combined','points','control','planning','streaks','tempo','team','secure'])
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--level',type=int,choices=(1,2,4),default=2)
    parser.add_argument('--cap',type=int)
    parser.add_argument('--seconds',type=float)
    parser.add_argument('--resume',type=Path)
    parser.add_argument('--report',type=Path)
    a=parser.parse_args()
    if a.report and a.resume and a.report.resolve()==a.resume.resolve():
        parser.error('report and resume paths must differ')
    _,budget,_,_,limit=e.LEVELS[a.level]
    if a.cap is None:
        a.cap=limit
    if a.seconds is None:
        a.seconds=budget
    if a.count<1 or not 24<=a.cap<=limit or not 0<a.seconds<=budget:
        parser.error(f'count >= 1, 24 <= cap <= {limit}, 0 < seconds <= {budget}')
    profiles=a.profiles or dict(deep=['fast','classic'],resnet=['classic','dual'],
                                paired=['classic','combined'])[a.mode]
    if len(set(profiles))!=len(profiles):
        parser.error('choose distinct profiles')
    print(vars(a),profiles,flush=True)
    seeds=range(a.seed,a.seed+a.count)
    done=checkpoint(a.resume,profiles,a.cap,a.seconds,a.level) if a.resume else {}
    tasks=((seed,profiles,a.cap,a.seconds,a.level) for seed in seeds if seed not in done)
    with ProcessPoolExecutor(a.workers,initializer=e._warm_models) as pool:
        for seed,results in pool.map(pair,tasks):
            if a.resume:
                with a.resume.open('a') as out:
                    print(json.dumps([seed,results]),file=out)
            done[seed]=results
            if len(done)%30==0:
                print('completed',len(done),flush=True)
    rows=[(seed,done[seed]) for seed in seeds]
    stats=list(paired_stats(rows,profiles))
    for row in stats:
        print(json.dumps(row))
    if a.report:
        a.report.parent.mkdir(parents=True,exist_ok=True)
        report=dict(seed=a.seed,count=a.count,profiles=profiles,cap=a.cap,seconds=a.seconds,
                    level=a.level,workers=a.workers,opponents='DouZero WP',results=stats)
        a.report.write_text(json.dumps(report,indent=2),encoding='utf8')


if __name__=='__main__':
    if len(sys.argv)<3 or sys.argv[2] not in ('standard','late'):
        evaluate()
        sys.exit()
    start=int(sys.argv[3]) if len(sys.argv)>3 else 0
    counts=[Counter() for _ in range(3)]
    with ProcessPoolExecutor(5) as workers:
        for i,(seat,a,b) in enumerate(workers.map(play,range(start,start+int(sys.argv[1]))),1):
            counts[seat][a,b]+=1
            if i%150==0:
                print(i,counts,flush=True)
    print(counts)
