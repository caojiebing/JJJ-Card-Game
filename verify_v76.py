"""Regression for the interrupted single 6 and early paired analysis."""
from tempfile import TemporaryDirectory
from unittest.mock import patch
from pathlib import Path
from time import perf_counter, sleep
import tkinter as tk
import json

import advisor
import engine
from engine import cards


# Replay this historical WP/ResNet disagreement in both live and review paths.
@patch.object(engine.fpdou_policy,'scores',
              lambda info,bottom: engine.scores(info.player_position,engine.get_obs(info)))
def check():
    with TemporaryDirectory() as tmp,patch('advisor.SAMPLE_DIR',Path(tmp)/'s'),patch('advisor.Window.scan'):
        root=tk.Tk()
        root.withdraw()
        app=advisor.Window(root)
        def repeat(hand,left='',right='',state='play',digits=(None,17),seconds=15):
            for _ in range(3):
                app.apply(((hand,left,right),2,state),remaining=digits,seconds=seconds)
        before='2AJJ8776655543'
        after='2AJJ877655543'
        def initial(level):
            app.reset()
            app.level.set(level)
            app.session.seat=2
            app.session.history=[tuple(map(cards,row)) for row in
                                 [('7','8','Q'),('K','','A'),('X','','D')]]
            repeat(before)
            assert app.result.get()=='思考中'
        def recover(n,age=1.4):
            app.hold_table()
            app.suspended-=age
            repeat(after,state='wait')
            repeat(after,'','8','wait',(None,n))
            repeat(after,'J','8','wait',(None,n))
            repeat(after,'J','8','play',(None,n),4)
            assert '剩 4 秒' in app.context.get()
        try:
            initial('精算')
            start=perf_counter()
            while perf_counter()-start<4 and app.shown_trials<2:
                root.update()
                sleep(.01)
            assert app.shown_trials>=2
            with patch.object(app,'search_ms',return_value=500):
                repeat(before)
            assert app.model_snapshot is None and app.result.get()=='思考中'
            assert not app.events.pending['suggestions']
            token=app.stop
            recover(16)
            assert token.is_set() and app.session.history[-1][2]==[6]
            assert not app.session.gaps and app.session.counter.sizes==(15,16)
            assert app.session.decision['reliable'] and app.session.plan
            assert app.result.get()=='出 A'
            row=app.events.review[-1]
            assert row['actual']=='6' and row['repaired']=='6'
            a=row['analysis']
            assert a['event']=='cancel' and a['trials']>=2 and len(a['means'])>=7
            assert all(len(path)>1 for first,path in a['routes'])
            app.open_tab(2)
            root.update()
            assert '模拟路线' in app.recap.get('1.0','end')
            app.route_button.invoke()
            start=perf_counter()
            while 'comparison_paths' not in row and perf_counter()-start<4:
                root.update()
                sleep(.01)
            assert [p[0] for p in row['comparison_paths']][:2]==['3 5 5 5','6']
            assert '实出' in app.recap.get('1.0','end')
            for n,age in [(15,1.4),(16,35),(None,1.4)]:
                initial('快速')
                recover(n,age)
                assert app.session.gaps and not app.session.plan
            rows=[json.loads(l) for l in (app.events.directory/'decisions.jsonl').read_text(encoding='utf8').splitlines()]
            assert sum(r['event']=='history_repaired' for r in rows)==1
            assert any(r['event']=='search_progress' for r in rows)
        finally:
            root.destroy()
            app.analysis.shutdown()
            app.pool.shutdown()


if __name__=='__main__':
    check()
    print('V7.6 OK')
