"""Exercise live cloud arbitration offline. No network or personal credentials."""
from concurrent.futures import Future
from threading import Event
from pathlib import Path
from tempfile import TemporaryDirectory
import tkinter as tk
from unittest.mock import patch

import advisor
import cloud_api
import engine as e
from compare_cloud import CASES, position


def arbitration():
    plan,_,_,base=position(CASES[-1])
    data=cloud_api.live_data(plan,e.cards('35A'))
    assert (data['左剩'],data['右剩'],data['地主'])==(12,12,'左')
    assert data['历史'][0]==['','3','6'] and len(data['历史'])==7
    def run(answer,win=True,limit=64):
        cloud=Future()
        if answer:
            cloud.set_result((answer,'0.2 秒'))
        trace={}
        def simulate(info,seat,move,*args):
            return (1. if win else -1.) if move==[12] else 0.
        with patch.object(e,'rollout',side_effect=simulate),patch.object(
                e,'LEVELS',(*e.LEVELS[:2],('test',3.,4,8,limit))):
            move=e.deepen(plan,2,Event(),trace,cloud=cloud)[0]
        return move,trace
    move,trace=run('Q')
    assert move=='Q' and trace['reason']=='cloud_verified' and trace['cloud_trials']==63,trace
    assert 'Q' not in trace['candidates']
    assert run('Q',False)[0]==base and run('Q',limit=28)[0]==base
    assert run(None)[0]==base and run('大王')[0]==base
    assert 'cloud_trials' not in run(base)[1]
    with patch('cloud_api.ask',return_value=('Q','test',4.)):
        assert cloud_api.live_choice(('free','','mock'),data,Event(),2.)[0] is None
    with patch('cloud_api.ask',side_effect=ConnectionError(401,'HTTP')):
        assert cloud_api.live_choice(('free','','mock'),data,Event(),2.)==(None,'HTTP 401')


def window():
    with TemporaryDirectory() as tmp,patch('advisor.SAMPLE_DIR',Path(tmp)/'s'),patch(
            'advisor.Window.scan'),patch('advisor.messagebox.askyesno',return_value=True),patch(
            'cloud_api.ask',return_value=('Q','test',.12)) as api:
        root=tk.Tk()
        root.withdraw()
        app=advisor.Window(root)
        done=Event()
        try:
            app.open_tab(3)
            root.update_idletasks()
            assert not app.cloud_config and app.cloud_key.cget('show')
            app.cloud_key.insert(0,'mock-secret')
            app.cloud_button.invoke()
            assert not app.cloud_key.get() and app.cloud_config[0]=='bailian'
            assert app.cloud_key.winfo_reqwidth()>0
            app.level.current(2)
            case=CASES[-1]
            app.session.seat=1
            app.session.history=[tuple(map(e.cards,row)) for row in case[-1]]
            def simulate(info,seat,move,*args):
                done.wait(1)
                return float(move==[12])
            with patch('engine.rollout',side_effect=simulate):
                for _ in range(3):
                    app.apply((('AKQJTT887744','',''),1,'play'),seconds=15)
                assert app.result.get()=='出 7' and app.search
                assert app.cloud_job.result(timeout=2)[0]=='Q'
                done.set()
                app.search.result(timeout=4)
                app.apply((('AKQJTT887744','',''),1,'play'),seconds=14)
                assert app.result.get()=='出 Q',app.search_trace
                assert app.search_trace['adopted'] and '云端建议 Q' in app.report.get('1.0','end')
                assert api.call_count==1
                assert app.cloud_request(app.session.plan[0],2) is None
                app.cloud_turn=None
                app.session.gaps=True
                assert app.cloud_request(app.session.plan[0],2) is None
                app.session.gaps=False
                app.level.current(1)
                assert app.cloud_request(app.session.plan[0],2) is None
                app.cloud_button.invoke()
                assert app.cloud_config is None and not app.cloud_key.get()
                app.cloud_provider.current(1)
                app.cloud_provider_changed()
                assert app.cloud_space.instate(['disabled'])
                app.save_window()
                assert api.call_count==1
        finally:
            done.set()
            root.destroy()
            app.pool.shutdown()
        for file in Path(tmp).rglob('*'):
            if file.is_file():
                assert b'mock-secret' not in file.read_bytes()


if __name__=='__main__':
    arbitration()
    window()
    print('V8.8 OK')
