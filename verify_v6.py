from pathlib import Path
import json
from tempfile import TemporaryDirectory
from unittest.mock import patch
import cv2
import numpy as np
import tkinter as tk
from PIL import ImageGrab
from advisor import Window, inspect_table, user, Vote
from counter import read_bar
from samples import Collector
from review import Review, corrected, pending
from vision import read
import jj_recognition

user.SetProcessDPIAware()
image=cv2.imread('build/table6.png')
frame=inspect_table(image)
vote=Vote()
noise=(('?','',''),frame[1],frame[2])
assert [vote.accept(f) for f in [frame,noise,frame,noise,frame]]==[False,False,False,False,True]
assert not vote.accept((frame[0],frame[1],'wait'))
bar=read_bar(image)
templates=read(image)
with TemporaryDirectory() as tmp:
    directory=Path(tmp)/'samples'
    coll=Collector(directory)
    assert not coll.observe(image,frame,None,templates)
    assert not coll.observe(image,frame,bar,templates)
    assert coll.observe(image,frame,bar,templates)
    coll.last=0
    assert not coll.observe(image,frame,bar,templates)
    assert len(pending(directory))==1
    file=pending(directory)[0]
    sample=cv2.imdecode(np.fromfile(file.with_suffix('.png'),np.uint8),1)
    assert not sample[:155].any() and not sample[320:515].any()
    assert not sample[716:].any() and not sample[155:320,:280].any()
    assert corrected(['D22AKQJ1010','44','33'])==['D22AKQJTT','44','33']
    root=tk.Tk()
    with patch('advisor.capture',return_value=image),patch('advisor.SAMPLE_DIR',Path(directory)/'test-samples'):
        app=Window(root)
        assert not app.collect.get()
        app.edit()
        app.collector=coll
        app.expand()
        app.collect_box.invoke()
        assert app.collect.get()
        app.apply(frame,bar)
        app.apply(frame,bar)
        root.update()
        ImageGrab.grab(window=root.winfo_id()).save('build/details6.png')
        view=Review(root,pending(directory))
        root.update()
        ImageGrab.grab(window=view.window.winfo_id()).save('build/review6.png')
        view.fields[0].set('??')
        view.submit('train')
        assert len(pending(directory))==1
        view.fields[0].set(frame[0][0])
        view.submit('validation')
        assert not pending(directory)
        assert json.loads(file.read_text(encoding='utf8'))['split']=='validation'
        previous=app.session.last
        app.model.current(1)
        app.switch_model()
        assert app.pending_model=='cards.weights' and app.session.last==previous
        assert jj_recognition.active_model=='cards-v6.weights'
        app.reset()
        assert jj_recognition.active_model=='cards.weights'
        app.model.current(0)
        app.switch_model()
        assert jj_recognition.active_model=='cards-v6.weights'
        root.destroy()
        app.pool.shutdown()
print('Collector, masking, review, model toggle OK')
