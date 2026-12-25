'''Verify delayed recommendations, short clocks and fallback without a live desktop.'''
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import tkinter as tk
from unittest.mock import patch

import advisor
from engine import cards


def verify():
    ready=Event()
    def simulate(plan,level,stop,trace,budget):
        ready.wait(3)
        trace.update(reason='few_samples',trials=3)
        return '3 5 5 5','推演 3 组'

    with TemporaryDirectory() as tmp,patch('advisor.SAMPLE_DIR',Path(tmp)/'s'),patch('advisor.Window.scan'):
        root=tk.Tk()
        root.withdraw()
        app=advisor.Window(root)
        def observe(seconds):
            app.apply((('2AJJ8776655543','',''),2,'play'),remaining=(None,17),seconds=seconds)
        def start(level,seconds):
            app.reset()
            app.level.current(level)
            app.session.seat=2
            app.session.history=[tuple(map(cards,row)) for row in [('7','8','Q'),('K','','A'),('X','','D')]]
            for _ in range(3):
                observe(seconds)
        try:
            for level,budget in enumerate((0,1.3,2.6,4.5,5.4)):
                ready.clear()
                with patch('advisor.deepen',side_effect=simulate) as task:
                    start(level,15)
                    if not level:
                        assert app.search is None and app.result.get()=='出 3 5 5 5'
                        task.assert_not_called()
                        continue
                    assert app.result.get()=='出 3 5 5 5' and app.events.pending['suggestions'][0]['move']=='3 5 5 5'
                    ready.set()
                    app.search.result(timeout=4)
                    observe(12)
                    assert task.call_args.args[-1]==budget
                    assert app.result.get()=='出 3 5 5 5' and '样本不足' in app.progress.get()
                    assert len(app.events.pending['suggestions'])==1
            ready.clear()
            with patch('advisor.deepen',side_effect=simulate):
                start(4,10)
                assert app.progress.get()=='初评 · 最多 3.5 秒'
                token=app.stop
                observe(6)
                assert token.is_set() and app.result.get()=='出 3 5 5 5'
                ready.set()
                app.check_search(token)
                assert app.search is None
            with patch('advisor.deepen',side_effect=RuntimeError('test')),patch('advisor.logging.exception') as log:
                start(4,15)
                if app.search:
                    app.search.exception(timeout=3)
                observe(14)
                log.assert_called_once()
                assert app.result.get()=='出 3 5 5 5' and '失败' in app.progress.get()
        finally:
            ready.set()
            root.destroy()
            app.analysis.shutdown()
            app.pool.shutdown()


if __name__=='__main__':
    verify()
    print('V7.8 OK')
