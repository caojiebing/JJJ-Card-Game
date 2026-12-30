"""Offline checks. Pass an exported ZIP to replay its loss and clock cases."""
import csv
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Event
import tkinter as tk
from unittest.mock import patch
from zipfile import ZipFile

import advisor
import engine
import settlement
from endgame import allocations


def check_counts():
    pool=(3,3,3,3,4,4,5,6,7,8,9)
    for size in (3,4,5):
        for seat,sizes,known in [(0,(11-size,size),()),(0,(size,11-size),()),(2,(11-size,size),(3,))]:
            rows=list(allocations([pool],sizes[1],seat,known))
            for history in [([12,12],[]),([],[12,12])]:
                moves=[[],[14,14],[17,17]]
                calculated=engine.control.short_exit_rates(seat,history,moves,[pool],sizes,known)
                total=sum(w for _,_,w in rows)
                for move,rate in zip(moves,calculated):
                    hits=sum(w for r,l,w in rows if engine.control.exposed(seat,history,move,r,l))
                    assert rate==hits/total,(seat,sizes,move,rate,hits/total)


def verify():
    check_counts()
    data=dict(clock_missing=True,mode='enumerate',possible=15,covered=15,reason='improved')
    assert advisor.timely_search(data,None,1000)
    assert not advisor.timely_search(data,None,1001)
    assert not advisor.timely_search(data,3,90)
    for change in (dict(mode='sample'),dict(covered=14),dict(clock_missing=False),dict(reason='incomplete')):
        assert not advisor.timely_search(dict(data,**change),None,92)
    # The observed final hand is used to test the threat detector only.
    assert engine.control.exposed(0,[[12,12],[]],[],[13,13,13,17],[3,4])
    assert not engine.control.exposed(0,[[12,12],[]],[17,17],[13,13,13,17],[3,4])
    for hand in ([4],[4,4],[4]*3,[4]*4,[4,4,4,5,5],[4,5,6,7,8]):
        assert engine.control.exposed(0,[[3],[]],[],hand,[3,4])
        assert not engine.control.exposed(1,[[3],[]],[],hand,[3,4])
    assert not settlement.parse([('胜利',False),('连胜奖励',True)])
    assert settlement.parse([('胜利',True),('本局得分：-30',False)])['conflict']
    assert settlement.parse([('失败',True),('胜利',True)])['conflict']
    with TemporaryDirectory() as tmp:
        folder=Path(tmp)
        log=advisor.DecisionLog(folder)
        for label,score in [('胜利','+20'),('失败','-10')]:
            log.begin(dict(used_cards=['3 4','',''],reason='model'),'出 3',0)
            reading=settlement.parse([(label,True),('本局得分：'+score,False),('总倍数：8',False)])
            log.reset('settled',reading)
        assert log.mark_result(log.last_deal_id,'win')
        log.close()
        advisor.export_logs(folder,folder/'result.zip')
        with ZipFile(folder/'result.zip') as z:
            rows=list(csv.DictReader(io.StringIO(z.read('牌局汇总.csv').decode('utf-8-sig'))))
            assert [r['结果来源'] for r in rows]==['结算识别','人工确认']
            assert rows[1]['原推测']=='负' and rows[1]['识别得分']=='-10' and rows[1]['识别倍数']=='8'
    ready=Event()
    def simulate(plan,level,stop,trace,budget):
        ready.wait(4)
        trace.update(data,trials=8)
        return '5 5','遍历 15 种'
    with TemporaryDirectory() as tmp,patch('advisor.SAMPLE_DIR',Path(tmp)/'samples'), \
            patch('advisor.Window.scan'),patch('advisor.deepen',side_effect=simulate):
        root=tk.Tk()
        root.withdraw()
        app=advisor.Window(root)
        try:
            app.level.set('精算')
            frame=(('955','',''),1,'play')
            app.session.seat=1
            history=[('','3444','6888'),('','','T'),('A','2','X'),('','D',''),
                     ('','6777','4AAA'),('','','33'),('55','99',''),('JJ','KK',''),('','TT','KK')]
            app.session.history=[tuple(map(engine.cards,row)) for row in history]
            with patch.object(app,'search_ms',return_value=510):
                for _ in range(4):
                    app.apply(frame,remaining=(4,None),bottom='J74')
                assert app.result.get()=='思考中',app.result.get()
                assert 'preview_ms' not in app.search_trace
                assert not app.events.pending['suggestions']
                ready.set()
                app.search.result(timeout=4)
                app.apply(frame,remaining=(4,None),bottom='J74')
                assert app.result.get()=='出 5 5' and app.search_trace['adopted']
                app.apply(frame,remaining=(4,None),bottom='J74',seconds=3)
                assert app.result.get()=='出 5 5' and app.search is None
                assert len(app.events.pending['suggestions'])==1
        finally:
            ready.set()
            root.destroy()
            app.analysis.shutdown()
            app.pool.shutdown()


def replay(path):
    blocked=allowed=losses=checked=0
    with ZipFile(path) as archive:
        ids={r['局号'] for r in csv.DictReader(io.StringIO(archive.read('牌局汇总.csv').decode('utf-8-sig')))
             if r['版本']=='10.13'}
        searches={}
        for name in archive.namelist():
            if not name.startswith('decisions.jsonl'):
                continue
            for raw in archive.open(name):
                r=json.loads(raw)
                if r['event']=='search' and r.get('deal_id') in ids and r.get('turn'):
                    searches[r['deal_id'],r['turn']]=r
                if r['event']!='deal_end' or (r.get('outcome') or {}).get('result')!='loss':
                    continue
                losses+=1
                for row in r['review']:
                    plan=engine.replay_plan(row)
                    if not plan:
                        continue
                    trace={}
                    move,_=engine.deepen(plan,4,Event(),trace,5.4,sample_cap=24)
                    assert move in [engine.show(m) or '不出' for m in plan[0].legal_actions]
                    checked+=1
                    print(r['version'],row['turn'],row['final'],'->',move,trace.get('reason'),
                          trace.get('trials'),trace.get('exit_risk'),flush=True)
    for r in searches.values():
        if r.get('adoption_blockers')==['clock']:
            blocked+=1
            allowed+=advisor.timely_search(r,r.get('publish_seconds'),r['elapsed_ms'])
    print('V10.13 clock eligible',allowed,'/',blocked,'estimated losses',losses,'replayed',checked)


if __name__=='__main__':
    verify()
    print('V10.14 OK')
    if len(sys.argv)>1:
        replay(sys.argv[1])
