"""Paired offline review. Never supply the observed future to a policy."""
import json
from math import sqrt
from threading import Event
from time import perf_counter

import engine as e
from tempo import description


def eligible(row):
    return (row.get('actual') and not row.get('issue') and not row.get('extra_turns')
            and not row.get('repaired') and row.get('history') is not None
            and row.get('used_counts') and all(row['used_counts'])
            and len(row.get('scores',()))>1 and row.get('source') not in ('unknown','conflict'))


def compare(row,stop,deadline,count=24):
    plan=e.replay_plan(row)
    if not plan:
        return None
    info,seat,pools,sizes,base,values=plan
    moves=info.legal_actions
    names=[e.show(m) or '不出' for m in moves]
    if row['actual'] not in names:
        return None
    selected=[names.index(row['actual'])]
    for name in [row.get('loss_alternative'),names[base],row.get('final')]:
        if name in names and names.index(name) not in selected:
            selected.append(names.index(name))
    # Compare every response in a small action set. Keep broad opening
    # leads bounded while always retaining the recorded and final moves.
    cap=len(moves) if len(moves)<=6 else 3
    for j in sorted(range(len(moves)),key=lambda j:-values[j]):
        if len(selected)>=cap:
            break
        if j not in selected:
            selected.append(j)
    if len(selected)<2:
        return None
    known=tuple(info.three_landlord_cards or ())
    rows=e.sampled_deals(pools,sizes,seat,known,count,e.history_evidence(info,seat))
    routes=[]
    results=[]
    for right,left,_ in rows:
        group=[]
        paths=[]
        for i,j in enumerate(selected):
            path=[]
            group.append(e.rollout(info,seat,moves[j],right,left,9,deadline,stop,path))
            paths.append(path[:7])
        routes.append(paths)
        results.append(group)
    delta=e.np.asarray(results)-e.np.asarray(results)[:,0:1]
    k=1+int(delta[:,1:].mean(axis=0).argmax())
    gain=float(delta[:,k].mean())
    margin=2.6*float(delta[:,k].std(ddof=1))/sqrt(len(results))
    sample=min(range(len(results)),key=lambda i:abs(delta[i,k]-gain))
    return dict(turn=row['turn'],actual=row['actual'],alternative=names[selected[k]],
                trials=len(results),gap=gain,margin=margin,
                paths=[dict(path=routes[sample][j]) for j in (0,k)])


def review(rows,stop,seconds=12):
    deadline=perf_counter()+seconds
    best=None
    checked=0
    for row in sorted(rows,key=lambda r:not r.get('loss_alternative')):
        if stop.is_set() or perf_counter()>=deadline:
            break
        try:
            if not eligible(row):
                continue
            result=compare(row,stop,deadline)
        except TimeoutError:
            break
        except (ValueError,KeyError,TypeError,IndexError,e.HistoryConflict):
            continue
        if result:
            checked+=1
            if result['gap']>.10 and (best is None or
                    result['gap']-result['margin']>best['gap']-best['margin']):
                best=result
    return dict(checked=checked,best=best)


def terminal_wins(row,count=64):
    """Check the horizon effect on a common subset of the sampled deals."""
    info,seat,pools,sizes,base,values=e.replay_plan(row)
    known=tuple(info.three_landlord_cards or ())
    rows=e.sampled_deals(pools,sizes,seat,known,count,e.history_evidence(info,seat))
    choices=list(range(len(info.legal_actions)))
    wins=[0]*len(choices)
    depth=3*(len(info.player_hand_cards)+sum(sizes))
    deadline=perf_counter()+60
    stop=Event()
    for right,left,_ in rows:
        for j in choices:
            value=e.rollout(info,seat,info.legal_actions[j],right,left,depth,deadline,stop)
            wins[j]+=int(value>0)
    return {e.show(m) or '不出':wins[j] for j,m in enumerate(info.legal_actions)}


def report(path):
    lines=['# 输局复盘','', '每轮先比较 24 组分牌，再对候选回合扩至 128 组，每组最多推演九步。合法出法不超过六种时全部比较，更多时保留部分候选。两条示例路线使用同一假设分牌。评分差不代表胜率或实际损失。','']
    with path.open(encoding='utf8') as src:
        for raw in src:
            if '"deal_end"' not in raw:
                continue
            try:
                event=json.loads(raw)
            except ValueError:
                continue
            outcome=event.get('outcome') or {}
            if event.get('event')!='deal_end' or outcome.get('result')!='loss':
                continue
            result=review(event.get('review') or [],Event(),60)
            kind='推测败局' if outcome.get('estimated',True) else '已确认败局'
            lines.extend([f"## {event['time'][:19].replace('T',' ')} · {kind}",'',
                          f"完成 {result['checked']} 轮对照。"])
            best=result['best']
            if best:
                row=next(r for r in event['review'] if r['turn']==best['turn'])
                best=compare(row,Event(),perf_counter()+60,128)
            if best and best['gap']>.1:
                note='样本分歧较大' if best['gap']<=best['margin'] else '值得复核'
                lines.append(f"第 {best['turn']} 轮实出 {best['actual']}，可比较 {best['alternative']}，"
                             f"平均评分差 {best['gap']:+.3f}，{note}。")
                for route in best['paths']:
                    if description(route):
                        lines.append('- '+description(route))
                if len(row['scores'])<=6:
                    try:
                        wins=terminal_wins(row)
                        lines.extend(['','前 64 组分牌继续推演到终局，模拟获胜次数如下。',''])
                        lines.extend(f'- {move}　{value}/64' for move,value in wins.items())
                    except TimeoutError:
                        lines.append('终局对照超时，未采用部分结果。')
            else:
                lines.append('已完成的对照中未发现评分优势超过 0.10 的替代出法。')
            lines.append('')
    return '\n'.join(lines)


if __name__=='__main__':
    from pathlib import Path
    import sys
    e._warm_models()
    with Path(sys.argv[2]).open('x',encoding='utf8') as out:
        out.write(report(Path(sys.argv[1])))
