"""CPU fine-tuning for the linked JJ Darknet model. No downloaded Python code."""
import argparse
from collections import defaultdict
import json
import time
from pathlib import Path

import cv2
import numpy as np

from jj_recognition import LABELS, DATA, weight_bytes
from samples import regions


def load_net(path):
    return cv2.dnn.readNetFromDarknet(np.fromfile(DATA/'cards.cfg',np.uint8),
                                      weight_bytes(path))


def augment(area):
    yield area
    for scale,gain in ((.75,.84),(.55,1.08),(.9,.68),(.46,.95),(.65,1.15)):
        resized=cv2.resize(area,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
        yield cv2.convertScaleAbs(cv2.resize(resized,area.shape[1::-1]),alpha=gain)


def detect(net,image,mine,training=False):
    net.setInput(cv2.dnn.blobFromImage(image,1/255.,(416,416),swapRB=True))
    if training:
        features,pred=net.forward(['leaky_36','yolo_37'])
    else:
        pred=np.vstack(net.forward(net.getUnconnectedOutLayersNames()))
    scores=pred[:,5:].max(axis=1)
    boxes=pred[:,:4].copy()
    boxes[:,:2]-=boxes[:,2:]/2
    ids=cv2.dnn.NMSBoxes((boxes*416).astype(int).tolist(),scores.tolist(),.46,.1)
    low,high=(43,168) if mine else (34,106)
    hits=sorted((pred[i,0],i) for i in ids if low<=pred[i,1]*len(image)<=high)
    text=''.join(LABELS[pred[i,5:].argmax()] for _,i in hits)
    if not training:
        return text,None
    # Darknet uses three anchors per cell. Do not train box coordinates or objectness.
    vectors=features[0].reshape(128,-1).T
    return text,[(i%3,vectors[i//3].copy(),float(scores[i])) for _,i in hits]


def examples(directory,split):
    for path in sorted(directory.glob('*.json')):
        meta=json.loads(path.read_text(encoding='utf8'))
        if meta.get('reviewed') is not True or meta.get('split','train')!=split:
            continue
        image=cv2.imdecode(np.fromfile(path.with_suffix('.png'),np.uint8),1)
        for index,label in enumerate(meta['labels']):
            if not label and split=='train':
                continue
            if not all(c in LABELS for c in label):
                raise ValueError(path)
            yield path.stem,index,regions(image)[index],label


def fit(directory,out):
    net=load_net(DATA/'cards.weights')
    groups=defaultdict(list)
    trained=set()
    for key,index,area,label in examples(directory,'train'):
        for view in augment(area):
            text,hits=detect(net,view,index==0,training=True)
            if len(hits)!=len(label):
                continue  # No reliable rank-to-box alignment.
            for (anchor,vector,_),rank in zip(hits,label):
                groups[anchor].append((vector,LABELS.index(rank)))
            trained.add(key)
    if not trained:
        raise ValueError('No reviewed samples with matched boxes')
    raw=bytearray(weight_bytes(DATA/'cards.weights'))
    weights=net.getLayer('conv_36').blobs[0].reshape(60,128)
    offset=raw.find(weights.tobytes())
    if offset<0:
        raise ValueError('Unexpected Darknet layout')
    target=np.frombuffer(raw,np.float32,weights.size,offset).reshape(weights.shape)
    bias=net.getLayer('conv_36').blobs[1].reshape(60)
    for anchor,items in groups.items():
        if len(items)<30:
            continue
        x=np.stack([row for row,_ in items])
        y=np.eye(15,dtype=np.float32)[[i for _,i in items]]
        sl=slice(anchor*20+5,anchor*20+20)
        w0=weights[sl]
        w=w0.copy()
        # Regularized binary cross-entropy on the 15 class logits only.
        for _ in range(60):
            logits=x@w.T+bias[sl]
            p=1/(1+np.exp(-np.clip(logits,-40,40)))
            w-=.015*((p-y).T@x/len(x)+.02*(w-w0))
        target[sl]=w
        print('anchor',anchor,'rank boxes',len(items),'classes',int((y.sum(axis=0)>0).sum()),
              'weight delta',float(np.linalg.norm(w-w0)))
    if np.array_equal(weights,target):
        raise ValueError('Too few usable boxes')
    with out.open('xb') as f:
        f.write(raw)
    print('training frames',len(trained))


def evaluate(directory,path):
    net=load_net(path)
    correct=miss=extra=wrong=total=0
    for key,index,area,label in examples(directory,'validation'):
        for view in augment(area):
            text,_=detect(net,view,index==0)
            total+=1
            correct+=text==label
            miss+=max(0,len(label)-len(text))
            extra+=max(0,len(text)-len(label))
            wrong+=sum(a!=b for a,b in zip(text,label)) if len(text)==len(label) else 0
            if text!=label:
                print(key,label,text)
    print(path,'exact rows',correct,'/',total,'missing',miss,'extra',extra,'substitutions on aligned rows',wrong)
    return correct,total


def retrain(directory):
    training={row[0] for row in examples(directory,'train')}
    validation={row[0] for row in examples(directory,'validation')}
    if len(training)<5 or len(validation)<2:
        raise ValueError('至少需确认 5 张，另留 2 张验证')
    output=directory.parent/'models'
    output.mkdir(parents=True,exist_ok=True)
    path=output/('cards-%d.weights'%time.time_ns())
    fit(directory,path)
    baseline,total=evaluate(directory,DATA/'cards-v6.weights')
    result,_=evaluate(directory,path)
    return path,baseline,result,total


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('directory',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    cv2.setNumThreads(2)
    fit(args.directory,args.output)
    evaluate(args.directory,DATA/'cards.weights')
    evaluate(args.directory,args.output)

