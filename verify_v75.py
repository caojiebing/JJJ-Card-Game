"""V7.5 live suggestion, single-side OCR, isolation and replay checks."""
import json
import sys
import cv2
import tkinter as tk
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest.mock import patch

import numpy as np
import advisor
from counter import read_seat_digits
from table_image import prepare_table


def verify():
    table=np.zeros((789,1400,3),dtype=np.uint8)
    with patch('counter.seat_number',side_effect=[4,None,19,12]):
        assert read_seat_digits(table,1)==(4,None)
        assert read_seat_digits(table,0)==(None,12)

    ready=Event()
    def simulate(plan,level,stop,trace,budget):
        ready.wait(3)
        trace.update(means=[('5 5',.8),('5',.7)],trials=41,reason='improved')
        return '5 5','推演 41 组'

    with TemporaryDirectory() as tmp,patch('advisor.SAMPLE_DIR',Path(tmp)/'samples'), \
            patch('advisor.Window.scan'),patch('advisor.deepen',side_effect=simulate):
        root=tk.Tk()
        app=advisor.Window(root)
        app.level.set('精算')
        frame=(('955','',''),1,'play')
        history=[('','3444','6888'),('','','T'),('A','2','X'),('','D',''),
                 ('','6777','4AAA'),('','','33'),('55','99',''),('JJ','KK',''),('','TT','KK')]
        game=app.session
        game.seat=1
        game.history=[tuple(map(advisor.cards,row)) for row in history]
        def observe(seconds=14):
            for _ in range(3):
                app.apply(frame,remaining=(4,None),bottom='J74',seconds=seconds)
        try:
            observe()
            assert app.search and app.result.get()==app.session.message and app.headline.get().startswith('出')
            assert '4张' in app.seats[0].cget('text') and '约12' in app.seats[2].cget('text')
            token=app.stop
            app.apply((('?','',''),1,'play'))
            assert not token.is_set() and '核对' in app.result.get()
            ready.set()
            app.search.result(timeout=4)
            observe()
            assert app.result.get()=='出 5 5' and app.model_snapshot['comparison']=='出 5 5'
            assert app.events.pending['suggestions'][-1]['move']=='5 5'
            app.open_tab(0)
            app.entries[0].focus_set()
            root.update()
            assert app.live and app.entries[0].instate(['readonly'])
            app.start_trial()
            app.fields[0].set('34567')
            app.manual()
            assert app.session is not game and app.result.get()=='出 3 4 5 6 7'
            # The short clock keeps the quick answer on return from manual mode.
            app.level.set('快速')
            app.toggle()
            observe(3)
            assert app.session is game and len(game.history)==9 and app.result.get()=='出 5'
            with patch('advisor.filedialog.askopenfilename',return_value='build/table6.png'):
                app.open_image()
            assert app.offline and app.session is not game
            app.toggle()
            observe(3)
            assert app.session is game and app.events.turn==1 and len(game.history)==9
            app.model.current(1)
            app.switch_model()
            assert app.pending_model and game.last
            for _ in range(3):
                app.apply((('9','',''),1,'wait'))
            app.apply((('','',''),1,'settled'))
            app.open_tab(2)
            assert not app.pending_model and app.rows[-1]['actual']=='5 5'
            assert app.rows[-1]['final']=='5' and not app.rows[-1]['matched']
            assert '分歧 1' in app.summary.get()
            app.model.current(0)
            app.switch_model()
            app.compact()
            root.update()
        finally:
            ready.set()
            root.destroy()
            app.analysis.shutdown()
            app.pool.shutdown()
        assert json.loads(app.prefs.read_text())['compact']
        saved=advisor.DecisionLog(app.events.directory)
        saved.restore_review()
        assert saved.last_review[-1]['final']=='5'
        root=tk.Tk()
        app=advisor.Window(root)
        assert app.small and app.detail
        root.destroy()
        app.analysis.shutdown()
        app.pool.shutdown()


def verify_scales(path):
    video=cv2.VideoCapture(path)
    try:
        for t,expected in {88:(8,8),208:(13,10),216:(12,9),224:(12,8),248:(10,5),
                           261:(9,5),290:(8,4),307:(7,4)}.items():
            video.set(0,t*1000)
            img=video.read()[1][398:1187,581:1981]
            for scale in (1,.8,.6667,1.09,1.25):
                table=prepare_table(cv2.resize(img,None,fx=scale,fy=scale))
                assert read_seat_digits(table,0)==expected,(t,scale)
                table[140:190,1300:1370]=0
                assert read_seat_digits(table,0)==(expected[0],None)
    finally:
        video.release()


if __name__=='__main__':
    verify()
    if len(sys.argv)>1:
        verify_scales(sys.argv[1])
    print('V7.5 OK')
