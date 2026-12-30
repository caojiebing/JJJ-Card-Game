"""Offline checks for opening reveals, model observations and paired play."""
import json
from pathlib import Path
import sys
from threading import Event
from unittest.mock import patch

import advisor
import cv2
import engine as e
import jj_recognition as jj
import resnet_policy as rp
from verify_endgame import counts


def verify_bottom():
    img=e.np.zeros((789,1400,3),e.np.uint8)
    for x in (500,643,786):
        img[160:300,x:x+115]=205
    hits=[(57,42,'2',.99),(200,41,'Q',.98),(342,40,'6',.99)]
    with patch.object(jj,'yolo_detect',return_value=hits) as detector:
        assert jj.revealed_bottom(img)=='2Q6'
        detector.return_value=hits[:2]
        assert not jj.revealed_bottom(img)
        detector.return_value=[(57,69,'X',.99),*hits[1:]]
        assert not jj.revealed_bottom(img)
        img[226:239,516:528]=15
        assert jj.revealed_bottom(img)=='XQ6'
        img[226:239,516:528,2]=200
        assert not jj.revealed_bottom(img)
        detector.return_value=[(57,69,'D',.99),*hits[1:]]
        assert jj.revealed_bottom(img)=='DQ6'
    game=advisor.Advisor()
    game.observe_bottom('XQ6')
    assert not game.bottom
    game.observe_bottom('XQ6')
    assert game.bottom==tuple(e.cards('XQ6'))


def verify_models():
    plans=[]
    hand=e.cards('3344566889TTJQQA222D')
    unseen=sorted((e.DECK-e.Counter(hand)).elements())
    e.suggest(hand,[],[],0,bar=counts(unseen),remaining=(17,17),
              plan=plans,bottom=e.cards('22D'))
    info,_,pools,_,base,_=plans[0]
    assert not info.three_landlord_cards and len(pools[0])==34
    assert e.np.array_equal(rp.features(info,[])[4],e._cards2array([17,17,30]))
    with patch.object(rp,'_replies',{}),patch.object(rp,'propose',return_value=0) as net:
        rp.cached_reply(info)
        info.public_bottom=[17,30]
        rp.cached_reply(info)
        assert net.call_count==2
    info.public_bottom=[17,17,30]
    seen=[]
    def record(state):
        seen.append(list(state.three_landlord_cards))
        return 0
    right=sorted([20]+unseen[:16])
    left=sorted((e.Counter(unseen)-e.Counter(right)).elements())
    with patch.object(rp,'propose',side_effect=record):
        e.rollout(info,0,[17],right,left,2,float('inf'),Event(),second=True)
    assert seen and seen[0]==[17,30] and info.public_bottom==[17,17,30]
    with patch.object(rp,'propose',return_value=base),patch.object(e,'rollout') as play:
        trace={}
        e.deepen(plans[0],2,Event(),trace)
        assert trace['reason']=='agreement' and trace['trials']==0
        play.assert_not_called()
    other=next(j for j in range(len(info.legal_actions)) if j!=base)
    def completed(state,seat,move,right,left,depth,*args):
        assert depth==3*54
        return 1. if move==info.legal_actions[other] else -1.
    with patch.object(rp,'propose',return_value=other),patch.object(e,'rollout',side_effect=completed):
        for n in (23,24):
            trace={}
            answer,_=e.deepen(plans[0],2,Event(),trace,sample_cap=n)
            assert trace['finish_sample'] and len(trace['candidates'])==2
            assert answer==e.show(info.legal_actions[other if n==24 else base])


def replay(directory):
    totals=e.Counter()
    for path in directory.glob('*.json'):
        record=json.loads(path.read_text(encoding='utf8'))
        image=cv2.imread(str(path.with_suffix('.png')))
        # Masked crops lack seat portraits and action buttons.
        with patch.object(advisor,'landlord',return_value=record['seat']),patch.object(
                advisor,'turn_state',return_value=record['turn']):
            frame,bottom=advisor.read_frame(image,advisor.read(image))
        if bottom:
            assert frame[0]==(record['template'][0],'','') and frame[2]=='wait'
            totals['reveal']+=1
        elif tuple(record['labels'])==frame[0]:
            totals['unchanged']+=1
        else:
            totals['other_changes']+=1
        totals['unclear']+='?' in ''.join(frame[0])
    print(totals)


if __name__=='__main__':
    verify_bottom()
    verify_models()
    if len(sys.argv)>1:
        replay(Path(sys.argv[1]))
    print('Policy OK')
