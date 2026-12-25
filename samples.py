"""Local, opt-in sample collection. Never save the window title or a desktop frame."""
import json
import os
from hashlib import sha256
from pathlib import Path
import time

import cv2
import numpy as np

ROOT=Path(os.environ.get('LOCALAPPDATA',Path.home()))/'JJAdvisor'/'samples'


def normalized(image):
    height=round(len(image)*1400/image.shape[1])
    if height<789:
        raise ValueError('游戏区域过小')
    return cv2.resize(image,(1400,height))[-789:]


def regions(a):
    return a[-300:],a[134:344,260:700],a[134:344,700:1150]


def masked(image):
    a=normalized(image)
    canvas=np.zeros_like(a)
    # Exclude player panels, names, scores, face portraits and UI outside the table.
    canvas[155:320,280:1120]=a[155:320,280:1120]
    canvas[515:716]=a[515:716]
    return canvas


def save(directory,key,image,meta):
    directory.mkdir(parents=True,exist_ok=True)
    path=directory/(key+'.json')
    png=path.with_suffix('.png')
    if path.exists() or png.exists():
        return False
    ok,encoded=cv2.imencode('.png',image)
    if not ok:
        raise ValueError('样本编码失败')
    with png.open('xb') as f:
        f.write(encoded)
    with path.open('x',encoding='utf8') as f:
        json.dump(meta,f,ensure_ascii=False,indent=2)
    return True


class Collector:
    def __init__(self,directory=ROOT):
        self.directory=directory
        self.previous=None
        self.last=0
        self.count=0
        self.seen=set()

    def observe(self,image,frame,bar,templates):
        values,seat,state=frame
        uncertain='?' in ''.join(values) or templates!=values
        # Seat counts or local card counts and two consecutive frames guard
        # against capturing an unrelated window or an animation.
        if seat<0 or bar is None or not values[0]:
            self.previous=None
            return False
        signature=(values,seat,templates)
        if signature!=self.previous:
            self.previous=signature
            return False
        now=time.monotonic()
        if now-self.last<.6 or self.count>=250:
            return False
        canvas=masked(image)
        payload=repr(signature).encode()
        if uncertain:
            small=cv2.resize(canvas[:,:,1],(56,32),interpolation=cv2.INTER_AREA)
            payload+=(small//32).tobytes()
        key=sha256(payload).hexdigest()[:24]
        if key in self.seen:
            return False
        self.last=now
        meta=dict(labels=values,template=templates,seat=seat,turn=state,
                  uncertain=uncertain,reviewed=False,split='train')
        if not save(self.directory,key,canvas,meta):
            self.seen.add(key)
            return False
        self.seen.add(key)
        self.count+=1
        return True

