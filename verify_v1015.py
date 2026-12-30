"""V10.15 offline checks. Optional argument: the 20261230 operation ZIP."""
from collections import Counter
import csv
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Event
from time import perf_counter
import tkinter as tk
from unittest.mock import patch
from zipfile import ZipFile

import cv2
import numpy as np

import advisor
import engine
import vision
from verify_v73 import recorded_plan


def clocks():
    image=np.zeros((789,1400,3),np.uint8)
    assert vision.turn_seconds(image) is None
    for n in range(1,31):
        mask=np.zeros((30,44),np.uint8)
        if n<=15:
            mask=vision.clock_masks[n-1]
        else:
            for offset,v in zip((1,22),divmod(n,10)):
                digit=vision.clock_masks[v-1] if v else vision.clock_masks[9,:,20:]
                x,y,w,h=cv2.boundingRect(digit)
                mask[:h,offset:offset+w]=digit[y:y+h,x:x+w]
        for scale in (.9,1.,1.1):
            glyph=cv2.resize(mask*210,None,fx=scale,fy=scale,interpolation=cv2.INTER_NEAREST)
            image.fill(0)
            image[450:450+len(glyph),542:542+glyph.shape[1],1]=glyph
            assert vision.turn_seconds(image)==n,(n,scale)
    for n,expected in [(3,15),(6,13),(39,11),(40,10),(41,9),(48,4)]:
        path=Path(f'build/table{n}.png')
        if path.exists():
            table=advisor.prepare_table(cv2.imread(str(path)))
            assert vision.turn_seconds(table)==expected
            for offset in [(0,0),(5,10),(-6,-8)]:
                assert vision.bottom_cards(np.roll(table,offset,(0,1)))=='JT8'


def opening():
    hand='222AAJJTT99875544'
    template=(hand,'','')
    reveal=advisor.Opening()
    for left,right in [('',''),('A',''),('AQ',''),('AQ','3')]:
        assert not reveal.observe(((hand,left,right),2,'wait'),template,True,1)
    assert reveal.observe(((hand,'','3'),2,'wait'),template,True,2)==(3,12,14)
    assert not reveal.observe(((hand,'','3'),2,'wait'),template,True,3)
    for left,right in [('AX','3'),('AQ','4'),('AA','A')]:
        reveal=advisor.Opening()
        for l,r in [('',''),('A',''),(left,''),(left,'3' if left!='AA' else 'A'),('',right)]:
            assert not reveal.observe(((hand,l,r),2,'wait'),template,True,1)
    vote=advisor.Vote()
    vote.reference=(('DKKKQ6','999T',''),0,'wait')
    assert vote.transient((('DKKQ6','999T',''),0,'wait'),1)
    assert vote.transient((('DKKQ6','',''),0,'wait'),1.2)
    assert not vote.transient((('DKKQ6','',''),0,'wait'),2.1)
    assert not vote.transient((('DKKQ6','QQQ7',''),0,'play'),2.2)
    with TemporaryDirectory() as tmp,patch('advisor.Window.scan'),patch('advisor.SAMPLE_DIR',Path(tmp)/'s'):
        root=tk.Tk()
        root.withdraw()
        app=advisor.Window(root)
        try:
            app.level.set('精算')
            full='222AAAQJJTT998755443'
            def see(h,state):
                values=(h,'','')
                app.apply((values,0,state),templates=values,seconds=3 if state=='play' else None)
            for _ in range(2):
                see(hand,'wait')
            deal=app.events.deal_id
            for state in ('wait','play'):
                for _ in range(2):
                    see(full,state)
            assert app.events.deal_id==deal and app.session.bottom==(3,12,14)
            turn=app.events.turn
            suggestion=app.result.get()
            for _ in range(5):
                see(full[:-1],'play')
            see(full,'play')
            assert app.events.deal_id==deal and app.events.turn==turn
            assert app.result.get()==suggestion and not app.session.history
            for _ in range(3):
                see(full[:-1],'wait')
            for _ in range(3):
                see(full[:-1],'play')
            assert app.session.history[-1][2]==[3] and app.events.turn==turn+1
        finally:
            root.destroy()
            app.pool.shutdown()
            app.analysis.shutdown()


def policy():
    data=dict(mode='sample',clock_missing=True,finish_sample=True,reason='improved',
              check_trials=32,check_net=3,trials=128,gain=.12,margin=.07)
    assert advisor.timely_search(data,None,2000)
    assert not advisor.timely_search(data,3,100)
    assert not advisor.timely_search(data,None,2251)
    for change in (dict(check_trials=23),dict(check_net=0),dict(trials=95),dict(finish_sample=False),
                   dict(reason='reply_conflict'),dict(margin=.115),dict(clock_missing=False)):
        assert not advisor.timely_search(dict(data,**change),None,1500)
    info,seat,pools,sizes,base,values=recorded_plan()
    rows=engine.short_deals(pools,sizes,seat,())
    def reply(info,seat,move,*args,**kw):
        assert kw['second']
        return 1 if move==info.legal_actions[base] else -1
    args=(info,seat,[base,(base+1)%len(info.legal_actions)],rows,24,96,perf_counter()+5,Event(),None)
    with patch.object(engine,'rollout',side_effect=reply):
        assert engine.confirm_change(*args)==(24,-24)
    with patch.object(engine,'rollout',side_effect=engine.PolicyUnavailable):
        assert engine.confirm_change(*args)==(0,0)
    # Keep the mocked winner in the shortlist regardless of the initial model.
    values=values.copy()
    values[info.legal_actions.index([8,8])]=values[base]-.001
    # The WP rollout favours the pair. Alternate replies reverse the lead.
    def opposite(info,seat,move,*args,**kw):
        return (1 if move==[8,8] else -1)*(-1 if kw.get('second') else 1)
    with patch.object(engine,'rollout',side_effect=opposite):
        plan=(info,seat,pools,(10,9),base,values)
        trace={}
        move,_=engine.deepen(plan,4,Event(),trace,sample_cap=64)
        assert move=='6' and trace['reason']=='reply_conflict'
        assert trace['check_net']==-trace['check_trials']==-48
        assert engine.deepen(plan,4,Event(),profile='legacy1014',sample_cap=64)[0]=='8 8'
    with TemporaryDirectory() as tmp:
        folder=Path(tmp)
        log=advisor.DecisionLog(folder)
        log.begin(dict(used_cards=['3 4','',''],reason='model'),'出 3',0)
        log.write('search',result='出 4',adopted=True,**data)
        log.reset('settled')
        log.close()
        advisor.export_logs(folder,folder/'export.zip')
        with ZipFile(folder/'export.zip') as z:
            rows=csv.DictReader(io.StringIO(z.read('回合明细.csv').decode('utf-8-sig')))
            row=next(rows)
            assert row['启动时缺倒计时']==row['模拟至终局']=='是'
            assert row['换策略复核组数']=='32' and row['复核候选净胜']=='3'


def replay(path):
    records=[]
    with ZipFile(path) as z:
        for name in z.namelist():
            if name.startswith('decisions.jsonl'):
                records.extend(json.loads(line) for line in z.open(name))
    ids={r['deal_id'] for r in records if r['event']=='deal_end' and r.get('version')=='10.13'}
    vote=advisor.Vote()
    reveal=advisor.Opening()
    stats=Counter()
    revealed={}
    last=None
    bottom=None
    for r in records:
        if r.get('deal_id') not in ids:
            continue
        if r['event']=='deal_end':
            if r.get('reason')=='hand_changed' and r['turn']:
                stats['drops']+=1
                stats['held']+=int(vote.short_since is not None)
            if r.get('reason')!='hand_changed' or r['turn']:
                reveal=advisor.Opening()
                vote=advisor.Vote()
                last=bottom=None
            continue
        if r['event'] not in ('frame','decision','unclear'):
            continue
        values,seat,state=r['frame']
        frame=(tuple(values),seat,state)
        now=r['ms']/1000
        if vote.transient(frame,now):
            continue
        # ZIP export omits duplicate frames. Use recorded acceptance for
        # snapshots, without inferring extra frames between log entries.
        accepted=r.get('accepted',False)
        if accepted:
            vote.reference=frame
        result=reveal.observe(frame,r.get('templates'),accepted,now)
        if result:
            bottom=result
            revealed[r['deal_id']]=(r['seq'],engine.show(result))
            stats['landlord' if seat==0 else 'farmer']+=1
            if seat==0:
                assert last and len(last)==17
                assert Counter(engine.cards(values[0]))==Counter(last)+Counter(result)
        if accepted and len(values[0])==17 and seat==0:
            last=engine.cards(values[0])
        if bottom and r['event']=='decision' and r.get('reliable'):
            played=r['played'][r['positions'].index('landlord')]
            known=Counter(bottom)-Counter(engine.cards(played))
            available=engine.cards(r['unseen'] if seat else r['hand'])
            stats['checked']+=1
            if known-Counter(available) or sum(known.values())>r['sizes']['landlord']:
                stats['conflicts']+=1
    if Path(path).name.endswith('20261230-123801-706752.zip'):
        assert stats['held']==stats['drops']==37 and stats['landlord']==29
        assert stats['farmer']==27 and stats['checked'] and not stats['conflicts']
    print('Archive',stats)
    return revealed


if __name__=='__main__':
    clocks()
    opening()
    policy()
    if len(sys.argv)>1:
        replay(sys.argv[1])
    print('V10.15 OK')
