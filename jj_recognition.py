"""Adapted from pumpkinjw/jjdouzeroAuto Auto_JJ2/Recognition.py, de818a6.
Changes: lazy local loading, vectorized scoring, return confidences without
drawing on the original frame. No control of the game or background services.
"""
from functools import lru_cache
from threading import Lock
from time import perf_counter
import cv2
import numpy as np
from collections import Counter
from engine import DATA, DECK, cards, get_move_type
from table_image import table_pixels
from acceleration import GpuRoute

LABELS = '3456789TJQKA2XD'
net_lock=Lock()
_accelerated={}
active_model='cards-v6.weights'

def weight_bytes(path):
    # The single-file build stores only the changed region of the original model.
    if path==DATA/'cards.weights' and not path.exists():
        patch=(DATA/'cards-original.patch').read_bytes()
        start=int.from_bytes(patch[:8],'little')
        raw=np.fromfile(DATA/'cards-v6.weights',np.uint8)
        raw[start:start+len(patch)-8]=np.frombuffer(patch,np.uint8,offset=8)
        return raw
    return np.fromfile(path,np.uint8)


def _load_network(model):
    cfg = np.fromfile(DATA/'cards.cfg', np.uint8)
    weights = weight_bytes(DATA/model)
    return cv2.dnn.readNetFromDarknet(cfg, weights)


@lru_cache(2)
def network(model='cards-v6.weights'):
    return _load_network(model)


def _forward(net,blob):
    net.setInput(blob)
    return np.vstack(net.forward(net.getUnconnectedOutLayersNames()))


def prepare_gpu(model):
    """Compile on a separate network so the live scanner never waits for tuning."""
    if not cv2.ocl.haveOpenCL() or not cv2.ocl.useOpenCL():
        return None
    device=cv2.ocl.Device_getDefault()
    if not device.type() & cv2.ocl.Device_TYPE_GPU:
        return None
    gpu=_load_network(model)
    gpu.setPreferableTarget(cv2.dnn.DNN_TARGET_OPENCL)
    cpu=network(model)
    blob=np.random.default_rng(108).random((1,3,416,416),dtype=np.float32)
    _forward(gpu,blob)
    timings=[[],[]]
    for _ in range(3):
        with net_lock:
            start=perf_counter()
            expected=_forward(cpu,blob)
            timings[0].append(perf_counter()-start)
        start=perf_counter()
        actual=_forward(gpu,blob)
        timings[1].append(perf_counter()-start)
        if not np.allclose(actual,expected,atol=1e-4,rtol=1e-3):
            return None
    if np.median(timings[1])>=.9*np.median(timings[0]):
        return None
    with net_lock:
        _accelerated[model]=GpuRoute(gpu,np.median(timings[0]))
    return device.name()


def gpu_ready(model):
    route=_accelerated.get(model)
    return route is not None and route.ready()


def yolo_detect(image, threshold=.3):
    h,w=image.shape[:2]
    model=active_model
    blob=cv2.dnn.blobFromImage(image,1/255.,(416,416),swapRB=True,crop=False)
    with net_lock:
        gpu=_accelerated.get(model) if gpu_ready(model) else None
        if gpu is not None:
            try:
                start=perf_counter()
                output=_forward(gpu.model,blob)
                gpu.observe(perf_counter()-start)
                if not np.isfinite(output).all():
                    raise ValueError('Invalid GPU output')
            except (cv2.error,RuntimeError,ValueError):
                _accelerated.pop(model,None)
                gpu=None
        if gpu is None:
            output=_forward(network(model),blob)
    scores=output[:,5:].max(axis=1)
    candidates=output[scores>threshold]
    if not len(candidates):
        return []
    confidences=scores[scores>threshold].tolist()
    ids=candidates[:,5:].argmax(axis=1)
    boxes=candidates[:,:4]*[w,h,w,h]
    boxes[:,:2]-=boxes[:,2:]/2
    boxes=boxes.astype(int).tolist()
    keep=cv2.dnn.NMSBoxes(boxes,confidences,threshold,.1)
    return sorted((boxes[i][0]+boxes[i][2]//2,boxes[i][1]+boxes[i][3]//2,
                   LABELS[ids[i]],round(confidences[i],3)) for i in keep)


def combine(area, template, mine, *, auction=False):
    low,high=(43,168) if mine else (34,106)
    # A bidding hand with a joker used to run the same network twice.
    # NMS keeps higher scores first, so reuse the low-threshold pass.
    auction_jokers=auction and template.startswith(('X','D'))
    if auction_jokers:
        proposals=yolo_detect(area,.20)
        raw=[q for q in proposals if q[3]>.46]
    else:
        raw=yolo_detect(area,.46)
    hits=[hit for hit in raw if low<=hit[1]<=high]
    predicted=''.join(hit[2] for hit in hits)
    # The tall joker label is often suppressed or swapped by the detector.
    # Verify the ink of the final Chinese character on the card itself.
    if mine and template.startswith(('X','D')) and predicted.lstrip('DX')==template.lstrip('DX'):
        jokers=template[:len(template)-len(template.lstrip('DX'))]
        if not auction_jokers:
            proposals=yolo_detect(area,.20)
        positions=[q for q in proposals if q[2] in 'DX' and low<=q[1]<=high]
        if len(positions)==len(jokers):
            verified=[]
            for x,y,_,_ in positions:
                ink=area[y+37:y+76,max(0,x-16):x+17].astype(np.int16)
                red=ink[:,:,2]-ink[:,:,1]
                dark=ink[:,:,1]<105
                if np.count_nonzero(dark & (red>35))>135:
                    verified.append('D')
                elif np.count_nonzero(dark & (abs(red)<20))>135:
                    verified.append('X')
            if len(verified)==len(jokers):
                return ''.join(verified)+predicted.lstrip('DX')
    if not mine and len(hits)>=6:
        # JJ wraps after six ranks. The suit of the first row is at the same
        # height as row two, so verify alignment and legality before accepting.
        rows=[hits]
        for row_y in (114,166):
            extra=[q for q in raw if abs(q[1]-row_y)<=11 and q[3]>=.80]
            if not extra or abs(extra[0][0]-hits[0][0])>14:
                break
            if len(rows[-1])!=6 or any(abs(q[0]-hits[0][0]-42*j)>15 for j,q in enumerate(extra)):
                return '?'
            rows.append(extra)
        if len(rows)>1:
            expanded=''.join(q[2] for row in rows for q in row)
            if get_move_type(cards(expanded))['type']==15:
                return '?'
            predicted=expanded
            hits=sum(rows,[])
    if mine and template.startswith(('X','D')) and not predicted.startswith(template[0]):
        # Raised jokers near the top edge can be suppressed by NMS.
        check=yolo_detect(area[50:],.50)
        checked=''.join(q[2] for q in check if 0<=q[1]<=125)
        if checked==template[0]+predicted:
            it=iter(checked)
            if checked==template or (hits and min(q[3] for q in hits)>=.87
                                      and all(c in it for c in template)):
                return checked
    if not mine and predicted in ('X','D') and template in ('X','D') and predicted!=template:
        check=yolo_detect(area[20:],.8)
        if hits[0][3]>.92 and [q[2] for q in check]==[predicted]:
            return predicted
    if predicted==template:
        return predicted
    if auction and max(len(template),len(predicted))>=12 and len(predicted)<=17:
        # Scaling can hide a rank from either reader. A tighter crop raises
        # the detector resolution. Require all 17 ranks to be corroborated.
        shifted=yolo_detect(area[35:265],.55)
        second=[q for q in shifted if low<=q[1]+35<=high]
        check=''.join(q[2] for q in second)
        if len(check)==17:
            if check==template:
                return check
            it=iter(check)
            compatible=all(c in it for c in template.replace('?',''))
            if compatible and all(any(abs(x-u)<=12 and rank==other
                                       for u,_,other,_ in second) for x,_,rank,_ in hits):
                if predicted==check:
                    return check
                # With an empty template, require a second complete read.
                if not template and len(hits)>=12:
                    third=yolo_detect(area[25:275],.45)
                    if ''.join(q[2] for q in third if low<=q[1]+25<=high)==check:
                        return check
        if not template:
            return '?'
    # Reject ambiguous substitutions. Accept extra high-confidence ranks only
    # if the other reader agrees on the rest of the row, in order.
    if hits and min(hit[3] for hit in hits)>=.87:
        it=iter(predicted)
        if all(c in it for c in template.replace('?','')):
            return predicted
    if template and (not hits or mine):
        # Require an independent resize to confirm any rank substitution.
        other=yolo_detect(cv2.copyMakeBorder(area,34,34,0,0,cv2.BORDER_REPLICATE),.55)
        second=[q for q in other if low<=q[1]-34<=high]
        check=''.join(q[2] for q in second)
        if check==template and not hits:
            return template
        if (mine and hits and predicted==check and len(predicted)==len(template)
                and min(q[3] for q in hits+second)>=.90
                and sum(a!=b for a,b in zip(predicted,template))==1):
            return predicted
    return '?'


def revealed_bottom(table):
    """Read the three large, separated cards during the opening reveal."""
    # The reveal straddles both play areas. Check the card edges before
    # running one detector on the whole strip instead of two overlapping rows.
    for x in (500,643,786):
        strip=table[170:292,x-10:x+10,1]
        if strip[:,3:8].mean()+24>strip[:,13:18].mean():
            return ''
    hits=yolo_detect(table[134:344,465:935],.90)
    if len(hits)!=3:
        return ''
    result=''
    for (x,y,rank,_),center in zip(hits,(57,200,343)):
        joker=rank in 'XD'
        if abs(x-center)>9 or abs(y-(68 if joker else 41))>10:
            return ''
        if joker:
            ink=table[222:247,465+x-12:465+x+12].astype(np.int16)
            dark=ink[:,:,1]<130
            red=ink[:,:,2]-ink[:,:,1]
            if np.count_nonzero(dark & ((red>35) if rank=='D' else (abs(red)<20)))<40:
                return ''
        result+=rank
    return result


def same_auction_hand(area,old,template,result):
    """Ignore the countdown outside the ranks, never a change of joker ink."""
    if len(template)!=17 or '?' in template or len(result)!=17 or '?' in result:
        return False
    # Compare against the original scored image, never a moving baseline.
    # Only use this when both readers agree except for verified joker color.
    if template.lstrip('DX')!=result.lstrip('DX'):
        return False
    diff=cv2.absdiff(area[40:245],old[40:245])
    if template[0] in 'DX' and cv2.norm(diff[:,:240],cv2.NORM_INF)>32:
        return False
    return max(cv2.mean(diff)[:3])<=3 and np.count_nonzero(diff>40)<=900


class RowCache:
    """One previous crop per seat, owned by the live scan worker."""
    def __init__(self):
        self.rows={}

    def read(self,index,area,template,auction=False):
        key=(active_model,template,auction)
        previous=self.rows.get(index)
        if previous and previous[0]==key and previous[1].shape==area.shape:
            if (cv2.norm(previous[1],area,cv2.NORM_INF)==0
                    or (auction and same_auction_hand(area,previous[1],template,previous[2]))):
                return previous[2]
        result=combine(area,template,index==0,auction=auction)
        if key[0]==active_model:
            self.rows[index]=(key,area.copy(),result)
        return result


def recognize(image, templates, seat, cache=None, *, bidding=False):
    a=table_pixels(image)
    if len(a)<745 or (not templates[0] and seat<0 and not bidding):
        return ('','','')
    def decode(index,area):
        auction=bidding and seat<0 and index==0
        if cache is not None:
            return cache.read(index,area,templates[index],auction)
        return combine(area,templates[index],index==0,auction=auction)
    hand=decode(0,a[-300:])
    if not hand:
        return ('','','')
    left='' if bidding else decode(1,a[134:344,260:700])
    right='' if bidding else decode(2,a[134:344,700:1150])
    if '?' in hand+left+right:
        return hand,left,right
    if (len(hand)>(17 if seat>0 else 20) or Counter(cards(hand+left+right))-DECK
            or list(map(LABELS.index,hand))!=sorted(map(LABELS.index,hand),reverse=True)
            or any(get_move_type(cards(m))['type']==15 for m in (left,right))):
        return '?',left,right
    return hand,left,right

