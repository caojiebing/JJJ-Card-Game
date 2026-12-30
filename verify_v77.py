"""Regressions for the 14:25 session. No user log or recording required."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import tkinter as tk
import advisor
from engine import cards


def rounds(rows):
    return [tuple(map(cards,row)) for row in rows]


def observe(game,hand,left='',right='',state='play',sizes=None,repeat=2):
    for _ in range(repeat):
        trace={}
        game.update(((hand,left,right),game.seat,state),remaining=sizes,instant=True,trace=trace)
        if trace.get('reason'):
            return trace
    return trace


def test_fifth():
    game=advisor.Advisor()
    game.seat=2
    game.history=rounds([('5','K',''),('A','','2'),('X','',''),('77','','AA'),
                         ('','','33445566'),('','','3'),('J','','Q'),('2','','D')])
    observe(game,'J75')
    observe(game,'J7',state='wait')
    observe(game,'J7',right='2',state='wait',sizes=(None,12))
    observe(game,'J7',state='wait')
    observe(game,'J7',right='99',state='wait')
    t=observe(game,'J7',right='99',state='forced')
    assert game.history[-2:]==rounds([('','','5'),('2','','')]),game.history
    assert game.counter.sizes==(16,10) and t['inferred_play']=='5'
    assert sum(game.counter.counts)==26
    observe(game,'J7',right='99',state='forced')
    assert len(game.history)==10


def test_seventh():
    game=advisor.Advisor()
    game.seat=0
    game.history=rounds([('','','3456789'),('','','7'),('Q','','A'),('','2','X'),('D','','')])
    h='2KKQQJJTTT'
    observe(game,h,right='76543',state='forced')
    observe(game,h,state='wait')
    observe(game,h,right='5',state='wait')
    observe(game,h,'T','5','wait')
    observe(game,h,'T','5','play',repeat=1)
    observe(game,h[1:],'T','5','wait',repeat=1)
    observe(game,h[1:],state='wait')
    t=observe(game,h[1:])
    assert game.history[-2:]==rounds([('34567','',''),('5','T','2')])
    assert t['inferred_play']=='不出' and game.counter.sizes==(15,9)
    assert t['recent'][-8:]==['3 4 5 6 7','过','过','5','10','2','过','过']
    assert t['reliable']


def test_invalid():
    game=advisor.Advisor()
    game.seat=0
    h='2KKQQJJTTT'
    observe(game,h,right='76543',state='forced')
    observe(game,h,state='wait')
    t=observe(game,h[1:])
    assert t['invalid_transition'] and not game.history and not game.plan
    assert '核对' in game.message
    observe(game,h[1:])
    assert '核对' in game.message and not game.history
    game.reset()
    game.seat=0
    observe(game,'8753')
    observe(game,'753',right='5',state='wait')
    t=observe(game,'753','A','5')
    assert t['invalid_transition'] and game.gaps and not game.history
    game.counter.record(0,[],(cards('33334'),cards('3'),[]))
    assert game.counter.estimated and game.counter.counts is None


def test_modes():
    history=rounds([('','','66'),('99','QQ','AA'),('','22',''),('','5','Q'),
                    ('','K',''),('','7','K'),('','2',''),('','J','K'),('2','',''),
                    ('3','8','K'),('A','',''),('4','8','9'),('Q','X',''),('D','',''),('A','','')])
    frame=(('JJJ98877753','','66'),0,'play')
    root=tk.Tk()
    root.withdraw()
    with TemporaryDirectory() as tmp,patch('advisor.Window.scan'),patch('advisor.SAMPLE_DIR',Path(tmp)/'s'):
        app=advisor.Window(root)
        try:
            for seconds,expected in [(10,'出 8 8'),(4,'出 8 8'),(3,'建议过牌')]:
                app.reset()
                app.level.set('精算')
                app.session.seat=0
                app.session.history=list(history)
                for _ in range(3):
                    app.apply(frame,remaining=(5,6),seconds=15,bottom='K73')
                assert app.result.get()=='思考中' and not app.events.pending['suggestions']
                app.search.result(timeout=12)
                app.apply(frame,remaining=(5,6),seconds=seconds,bottom='K73')
                app.apply(frame,remaining=(5,6),seconds=seconds,bottom='K73')
                assert app.result.get()==expected,app.result.get()
                assert len(app.events.pending['suggestions'])==1
                tr=app.search_trace
                assert tr['disagreement'] and tr['terminal'] and tr['total']==462
                assert dict(tr['wins'])=={'不出':362,'7 7':372,'8 8':450,'J J':148}
                assert tr['adopted']==(expected=='出 8 8')
                app.apply((('','',''),0,'settled'))
            assert len(app.events.cases())==3
            app.archive.set(True)
            app.open_tab(2)
            assert len(app.rows)==3
        finally:
            root.destroy()
            app.analysis.shutdown()
            app.pool.shutdown()


if __name__=='__main__':
    test_fifth()
    test_seventh()
    test_invalid()
    test_modes()
    print('V7.7 OK')
