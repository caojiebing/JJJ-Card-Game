"""Check the separate comparison tool and the offline advisor."""
from threading import Event
from pathlib import Path
from tempfile import TemporaryDirectory
import tkinter as tk
from unittest.mock import patch

import advisor
import cloud_api
import engine as e
from compare_cloud import CASES, position


def comparison():
    plan,_,_,_=position(CASES[-1])
    data=cloud_api.live_data(plan,e.cards('35A'))
    assert (data['左剩'],data['右剩'],data['地主'])==(12,12,'左')
    assert data['历史'][0]==['','3','6'] and len(data['历史'])==7
    with patch('cloud_api.ask',return_value=('Q','test',4.)):
        assert cloud_api.live_choice(('free','','mock'),data,Event(),2.)[0] is None
    with patch('cloud_api.ask',side_effect=ConnectionError(401,'HTTP')):
        assert cloud_api.live_choice(('free','','mock'),data,Event(),2.)==(None,'HTTP 401')


def window():
    with TemporaryDirectory() as tmp,patch('advisor.SAMPLE_DIR',Path(tmp)/'s'),patch(
            'advisor.Window.scan'),patch('socket.socket.connect',side_effect=AssertionError) as connect:
        root=tk.Tk()
        root.withdraw()
        app=advisor.Window(root)
        done=Event()
        try:
            app.open_tab(3)
            root.update_idletasks()
            assert not hasattr(app,'cloud_pool')
            app.level.set('深度')
            case=CASES[-1]
            app.session.seat=1
            app.session.history=[tuple(map(e.cards,row)) for row in case[-1]]
            def simulate(info,seat,move,*args):
                done.wait(1)
                return float(move==[8])
            with patch('engine.rollout',side_effect=simulate):
                for _ in range(3):
                    app.apply((('AKQJTT887744','',''),1,'play'),seconds=15)
                assert app.result.get()=='思考中' and app.search and app.model_snapshot is None
                done.set()
                app.search.result(timeout=4)
                app.apply((('AKQJTT887744','',''),1,'play'),seconds=14)
                assert app.result.get()=='出 8' and app.search_trace['adopted']
                assert [s['move'] for s in app.events.pending['suggestions']]==['8']
                assert 'ResNet 建议    '+app.search_trace['resnet_move'] in app.report.get('1.0','end')
                assert not any(k.startswith('cloud') for k in app.search_trace)
                app.open_tab(2)
                app.save_window()
                connect.assert_not_called()
        finally:
            done.set()
            root.destroy()
            app.pool.shutdown()


if __name__=='__main__':
    comparison()
    window()
    print('Local decision OK')
