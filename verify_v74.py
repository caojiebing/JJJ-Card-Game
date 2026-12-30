"""Replay the landlord reconnect from 11:07:44 without requiring private logs."""
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest.mock import patch
import tkinter as tk
import sys
import cv2
import advisor
from counter import read_seats
from vision import turn_seconds


def test_reconnect():
    root=tk.Tk()
    root.withdraw()
    with TemporaryDirectory() as tmp,patch('advisor.Window.scan'),patch('advisor.SAMPLE_DIR',Path(tmp)/'s'):
        app=advisor.Window(root)
        app.level.current(0)
        hand='XKKQQJJJTT9987666543'
        def play(left,right,state,bottom='996'):
            for _ in range(3):
                app.apply(((hand,left,right),0,state),bottom=bottom)
        try:
            for left,right,mine in [('', '', '66'),('', 'AA',''),('Q','3','X'),
                                    ('D','',''),('J','','K'),('','2',''),('7','4','9'),('','Q','K'),
                                    ('','2','')]:
                play(left,right,'play' if mine else 'forced')
                for rank in mine:
                    hand=hand.replace(rank,'',1)
                play('','','wait')
            app.hold_table()
            app.apply((('','',''),-1,'wait'))
            app.apply(((hand,'K','7'),1,'forced'),bottom='996')
            assert app.suspended and len(app.session.history)==8
            play('K','7','forced')
            play('','','wait')
            play('4','','play')
            assert len(app.session.history)==10
            assert app.result.get()=='思考中' and app.session.message=='出 10'
            trace=app.session.decision
            assert trace['sizes']==dict(landlord=14,landlord_up=11,landlord_down=9)
            assert trace['structures']['10']==['3 4 5 6 7 8 9 10','J J J Q Q']
            assert trace['reliable'] and app.session.plan
            # Even when the model ranks 10 last it must be compared, not forced.
            info,seat,pools,sizes,_,scores=app.session.plan[0]
            scores=scores.copy()
            scores[info.legal_actions.index([10])]=-10
            base=info.legal_actions.index([8])
            search={}
            with patch('engine.rollout',side_effect=TimeoutError):
                move,_=advisor.deepen((info,seat,pools,sizes,base,scores),2,Event(),search)
            assert '10' in search['candidates'] and move=='8'
            app.pause.invoke()
            app.pause.invoke()
            assert app.suspended
            play('4','','play')
            assert len(app.session.history)==10 and not app.session.gaps
            app.hold_table()
            app.suspended-=35
            play('4','','play')
            assert app.session.gaps and not app.session.plan
            assert '记录不全' in app.progress.get()
            app.hold_table()
            play('4','','play','QQJ')
            assert not app.session.history and app.events.deal==2
            for _ in range(4):
                app.apply((('','',''),0,'settled'))
                app.apply((('','',''),0,'wait'))
            assert app.events.deal==3
        finally:
            root.destroy()
            app.analysis.shutdown()
            app.pool.shutdown()


def test_video(path):
    video=cv2.VideoCapture(path)
    for t,pair in {88:(8,8),208:(13,10),216:(12,9),224:(12,8),248:(10,5),
                   261:(9,5),290:(8,4),307:(7,4)}.items():
        video.set(0,t*1000)
        table=video.read()[1][398:1187,581:1981]
        assert read_seats(table,0)==pair,t
    video.set(0,39000)
    table=video.read()[1][398:1187,581:1981]
    table[:,15:]=table[:,:-15].copy()
    assert turn_seconds(table)==15
    video.release()


if __name__=='__main__':
    test_reconnect()
    if len(sys.argv)>1:
        test_video(sys.argv[1])
    print('V7.4 OK')
