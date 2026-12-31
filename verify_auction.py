"""Synthetic pre-landlord screens through the real buttons, OCR and bid policy."""
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock,patch
import cv2
import numpy as np

from verify_live_fpdou import advisor as a
import jj_recognition as jj

HAND='22AAKKQQJJ9988765'


def table(floor=1,dy=0):
    image=np.full((789,1400,3),(60,114,85),np.uint8)
    image[:500,:,0]=np.arange(1400,dtype=np.uint16)//25+60
    with np.load(jj.DATA/'glyphs.npz') as masks:
        for i,rank in enumerate(HAND):
            x=100+70*i
            image[545:730,x-10:x+110]=250
            mask=cv2.resize(masks[next(k for k in masks if k.startswith(rank))],(45,60))
            image[560:620,x:x+45]=(250*(1-mask[:,:,None]/255)).astype(np.uint8)
    if floor:
        for i,x in enumerate((300,555,810,1065)):
            color=(24,33,217) if not i else (140,140,145) if i<floor else (20,156,248)
            image[420+dy:494+dy,x-98:x+98]=color
    return image


def recognition():
    for floor in (1,2,3):
        for dy in (0,-52,45):
            assert a.turn_state(table(floor,dy))=='bid'+str(floor)
    image=table(2,-52)
    image[350:450,950:1180]=0
    assert not a.turn_state(image).startswith('bid')
    assert a.turn_state(table(0))=='wait'
    cache=jj.RowCache()
    frames=[]
    for floor,scale in ((0,1),(1,1),(2,.8),(3,.67)):
        image=cv2.resize(table(floor,-52),None,fx=scale,fy=scale)
        with patch.object(a,'capture',return_value=image):
            scan=a.scan_window(cache=cache)
        state='bid'+str(floor) if floor else 'wait'
        assert scan[0]==((HAND,'',''),-1,state),scan[0]
        frames.append(scan)
        if floor:
            # Repeat with a completely missing template, including cache reuse.
            assert a.read_frame(a.prepare_table(image),('','',''),cache)[0]==scan[0]
    with patch.object(jj,'yolo_detect',return_value=[]):
        assert not jj.recognize(table(),('','',''),-1,bidding=True)[0]
    game=a.Advisor()
    for hand in (HAND[:-1],HAND[:-1]+'?'):
        for _ in range(2):
            assert game.update(((hand,'',''),-1,'bid1'))=='等待手牌完整'
    return frames


def display(frames):
    with TemporaryDirectory() as tmp,patch.object(a.Window,'scan'),patch.object(a,'SAMPLE_DIR',Path(tmp)/'s'):
        root=a.tk.Tk()
        root.withdraw()
        app=a.Window(root)
        try:
            expected=('叫分参考 · 最多 2 分','建议叫地主 · 2 分','建议叫地主 · 2 分','建议不叫地主')
            for scan,title in zip(frames,expected):
                frame,bar,_,templates,sizes,bottom,seconds=scan
                for _ in range(2):
                    app.apply(frame,bar,sizes,templates,bottom,seconds)
                assert app.headline.get()==title,app.headline.get()
                assert HAND in app.context.get() and '17' in app.seats[1].cget('text')
                assert not app.session.history and not app.events.turn
                if frame[2]=='wait':
                    assert not app.events.deal_id
            app.apply((('','',''),-1,'wait'))
            assert app.context.get()=='–' and app.headline.get()=='等待发牌'
        finally:
            root.destroy()
            app.pool.shutdown()


def check():
    with patch.object(a,'PURE',True),patch.object(a,'SEARCH_PROFILE','pure'),patch.object(a,'BID_POLICY',None):
        frames=recognition()
        for scan,expected in zip(frames,('叫分参考 · 最多 2 分','建议叫 2 分','建议叫 2 分','建议不叫')):
            game=a.Advisor()
            trace={}
            for _ in range(2):
                message=game.update(scan[0],preview_bid=True,trace=trace)
            assert message==expected,(message,trace)
            assert ('bid_minimum' in trace)==(scan[0][2]!='wait')
            panel=MagicMock()
            a.Window.table_info(panel,scan[0])
            assert HAND in panel.context.set.call_args.args[0]
        if sys.platform=='win32':
            display(frames)
    print('Auction scan OK')


if __name__=='__main__':
    check()
