"""Optional cloud benchmark. No live capture, log access, or credential storage."""
import getpass
import http.client
import multiprocessing
import sys
from collections import Counter
from cloud_api import ask, endpoint
from itertools import islice
from threading import Event
from time import perf_counter

import engine as e

# Only the ranks known before each decision, in right/left/self order.
CASES=[
    (2,'55JQ2','','','',[('3337','','4449'),('','','789TJQKA')]),
    (2,'3345679JJJJQKA22X','8','','45T',[('33','44',''),('55','66',''),('77','22',''),('','56789T','')]),
    (1,'346678999TJJQKAAD','88','','47J',[('','334455',''),('','77',''),('KK','',''),('345678','',''),('5QQQ','9222','')]),
    (1,'36778TTJQKKAA22','9','8','TTJ',[('','44','55'),('QQ','','')]),
    (1,'447788TTJQKA','','','35A',[('','3','6'),('T','K',''),('A','X','D'),('','','3'),('4','2',''),('','99',''),('KK','AA','22')])
]
def position(case):
    seat,h,l,r,b,rows=case
    history=[tuple(map(e.cards,row)) for row in rows]
    hand,left,right=map(e.cards,(h,l,r))
    unseen=e.DECK-Counter(hand+left+right+[c for row in history for m in row for c in m])
    bar=(unseen[20]+unseen[30],)+tuple(unseen[k] for k in e.BAR_RANKS)
    sizes=tuple((20 if seat==i else 17)-len(move)-sum(len(row[2-i]) for row in history)
                for i,move in ((1,left),(2,right)))
    plans=[]
    quick=e.suggest(hand,left,right,seat,history,bar,sizes,plan=plans,bottom=e.cards(b))
    actions=[e.show(m) or '不出' for m in plans[0][0].legal_actions]
    data=dict(地主=('我','左','右')[seat],手牌=h,底牌=b,历史=rows,左出=l,右出=r,
              左剩=sizes[0],右剩=sizes[1],合法动作=dict(enumerate(actions)))
    return plans[0],data,actions,quick


def evaluate(plan,actions,picks,pool,count=64):
    info,seat,pools,sizes,_,_=plan
    labels=list(dict.fromkeys(picks))
    choices=[actions.index(m) for m in labels]
    # Skip the search prefix to avoid evaluating on deals used to pick the move.
    skip=2*max(level[-1] for level in e.LEVELS)
    rows=e.sampled_deals(pools,sizes,seat,tuple(info.three_landlord_cards),skip+count,
                         e.pass_evidence(info,seat))
    depth=3*(sum(sizes)+len(info.player_hand_cards))
    wins=Counter()
    n=0
    for _,outcomes,_ in e._ordered_trials(islice(rows,skip,None),info,seat,choices,depth,
                                          perf_counter()+40,Event(),False,pool,[count]):
        n+=1
        wins.update(m for m,v in zip(labels,outcomes) if v==1)
    return {m:wins[m] for m in labels} if n==count else {}


def main():
    print('斗地主模型对比 · 5 个固定农民局面，不读取实时牌桌和日志')
    print('回车  仅本地    1  百炼北京    2  OpenRouter 免费路由')
    option=input('选择 > ').strip()
    provider={'':'','1':'bailian','2':'free'}.get(option)
    if provider is None:
        return
    workspace=''
    if provider:
        print('将向所选平台发送 5 组内置手牌、公开牌局及合法动作。百炼可能按量扣费。')
        if input('输入 YES 继续 > ').strip()!='YES':
            return
        if provider=='bailian':
            workspace=input('北京业务空间 ID（回车使用旧版公共域名）> ').strip()
        endpoint(provider,workspace)
        if not sys.stdin.isatty():
            raise ValueError('请输入到本机交互终端')
        key=getpass.getpass('API Key（隐藏输入，仅本次使用）> ').strip()
        if not key or not key.isascii() or not key.isprintable():
            raise ValueError('Key 格式无效')
    pool=e.start_workers()
    try:
        for i,case in enumerate(CASES,1):
            plan,data,actions,quick=position(case)
            print(f'第 {i} 组  手牌 {case[1]}  初评 {quick}',flush=True)
            picks=[quick]
            if provider:
                try:
                    move,model,latency=ask(provider,workspace,key,data)
                    print(f'  {model}  {move}  {latency:.2f} 秒')
                    picks.append(move)
                except (OSError,http.client.HTTPException,ValueError,KeyError,IndexError,TypeError,AttributeError) as exc:
                    code=f'HTTP {exc.errno}' if isinstance(exc,ConnectionError) and exc.strerror=='HTTP' else type(exc).__name__
                    print(f'  云端异常（{code}），停止调用，余下仅测本地。')
                    provider=''
            local,note=e.deepen(plan,3 if i==1 else 4,Event(),{},pool=pool)
            print(f'  本地推演 {local}  {note}',flush=True)
            picks.append(local)
            if len(set(picks))>1:
                wins=evaluate(plan,actions,picks,pool)
                print('  同样 64 组模拟获胜次数',wins or '未完成，不计分')
            else:
                print('  建议相同，跳过重复模拟')
    finally:
        if pool:
            pool.shutdown(cancel_futures=True)
    print('仅用于对比首出，后续均由本地模型模拟，不能代表实战胜率。')


if __name__=='__main__':
    multiprocessing.freeze_support()
    try:
        main()
    except (EOFError,KeyboardInterrupt,ValueError):
        print('测试已停止，请检查输入。')
    if getattr(sys,'frozen',False) and sys.stdin.isatty():
        input('回车退出')
