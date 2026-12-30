"""Reproduce the 10:31:49 landlord decision and check the fallback paths."""
from threading import Event
from pathlib import Path
from tempfile import TemporaryDirectory
import tkinter as tk
import advisor
from unittest.mock import patch

from engine import cards, deepen, suggest, short_deals, start_workers


def recorded_plan():
    rounds=[('', '', '34567'),('89TJQ','',''),('3334','',''),('777T','',''),
            ('J','','Q'),('X','','D')]
    history=[tuple(map(cards,row)) for row in rounds]
    bar=(0,2,3,2,2,2,0,1,1,0,2,3,1,0)
    plans=[]
    move=suggest(cards('22AKKTT998864'),[],[],0,history,bar,(17,2),plan=plans,bottom=cards('46A'))
    assert move=='6'
    return plans[0]


def test_recorded():
    plan=recorded_plan()
    trace={}
    pool=start_workers()
    try:
        previous={}
        deepen(plan,4,Event(),previous,pool=pool,profile='legacy1014')
        assert abs(dict(previous['means'])['8 8']+.38133)<.0001
        move,note=deepen(plan,4,Event(),trace,pool=pool)
    finally:
        if pool:
            pool.shutdown(cancel_futures=True)
    assert move=='6' and trace['covered']==trace['possible']==171
    assert trace['pairs']==11 and trace['reason']=='small_gain'
    assert trace['terminal'] and dict(trace['wins'])['8 8']==4
    assert dict(trace['wins'])['6']==62

    # Even a misleadingly strong first batch must not override the model.
    calls=[]
    def partial(info,seat,move,right,left,*args):
        if len(calls)==77:
            raise TimeoutError
        calls.append((tuple(move),tuple(right)))
        return 1. if move==[8,8] else -1.
    trace={}
    with patch('engine.rollout',side_effect=partial):
        assert deepen(plan,4,Event(),trace)[0]=='6'
    assert trace['trials']==11 and trace['reason']=='incomplete'
    assert any(r[0]==r[1] for _,r in calls)


def test_sampling():
    info,seat,pools,_,base,values=recorded_plan()
    plan=(info,seat,pools,(10,9),base,values)
    def check(limit,variable,expected):
        trace={}
        def simulate(info,seat,move,right,left,*args):
            if move==[6]:
                simulate.n+=1
            if simulate.n>limit:
                raise TimeoutError
            if move==[8,8]:
                return (-.8 if simulate.n%2 else 1.) if variable else 1.
            return 0.
        simulate.n=0
        with patch('engine.rollout',side_effect=simulate):
            move,_=deepen(plan,4,Event(),trace)
        assert trace['reason']==expected,trace
        assert move==('8 8' if expected=='improved' else '6')
    check(11,False,'few_samples')
    check(32,True,'uncertain')
    check(32,False,'improved')
    for seat,sizes in [(1,(2,3)),(2,(3,2))]:
        deals=short_deals([(3,4,5,6,6)],sizes,seat,(6,))
        assert sum(w for r,l,w in deals)==4
        assert all(6 in (l if seat==1 else r) for r,l,w in deals)
        assert any((l if seat==1 else r)==(6,6) for r,l,w in deals)


def test_clock():
    root=tk.Tk()
    root.withdraw()
    with TemporaryDirectory() as tmp,patch('advisor.Window.scan'),patch('advisor.SAMPLE_DIR',Path(tmp)/'s'):
        app=advisor.Window(root)
        frame=(('D2AAQQJJ843KK5556','Q','T'),2,'play')
        def run(plan,level,stop,trace,budget):
            stop.wait(3)
            return 'A','过期'
        try:
            app.level.set('精算')
            with patch('advisor.deepen',side_effect=run):
                for _ in range(3):
                    app.apply(frame,remaining=(16,19))
                first=app.stop
                assert app.search_trace['clock_missing']
                app.apply(frame,remaining=(16,19),seconds=14)
                assert first.is_set() and app.search_trace['clock_recovered']
                second=app.stop
                app.apply(frame,remaining=(16,19))
                assert second is app.stop and not second.is_set()
                app.apply(frame,remaining=(16,19),seconds=3)
                assert second.is_set() and app.result.get()!='思考中'
        finally:
            root.destroy()
            app.analysis.shutdown()
            app.pool.shutdown()


if __name__=='__main__':
    test_sampling()
    test_clock()
    test_recorded()
    print('V7.3 OK')
