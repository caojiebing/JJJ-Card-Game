"""CPU inference for the ResNet baseline published with PerfectDou."""
from functools import lru_cache
from pathlib import Path
import numpy as np
from douzero.env.env import _cards2array

ORDER=('landlord','landlord_up','landlord_down')
# Fixed bid and multiplier inputs from the published evaluation environment.
BID=np.array([1,.5,1, 1,1,1, 1,1,-4, 1,1,1, 1,1,1],np.float32)


@lru_cache(3)
def session(role):
    import onnxruntime as ort
    opts=ort.SessionOptions()
    opts.intra_op_num_threads=2
    opts.add_session_config_entry('session.intra_op.allow_spinning','0')
    path=Path(__file__).parent/'data'/('resnet_'+role+'.onnx')
    return ort.InferenceSession(str(path),opts,providers=['CPUExecutionProvider'])


def features(info,seq):
    # Row zero is the proposed action. Unobserved bottom cards stay blank.
    z=np.zeros((40,54),np.float32)
    for role,offset in zip(ORDER,(0,20,37)):
        z[1,offset+info.num_cards_left_dict[role]-1]=1
    z[2]=_cards2array(info.player_hand_cards)
    z[3]=_cards2array(info.other_hand_cards)
    for i,role in enumerate(ORDER,5):
        z[i]=_cards2array(info.played_cards[role])
    history=seq[-32:]
    z[8:]=-1
    for i,m in enumerate(reversed(history),40-len(history)):
        z[i]=_cards2array(m)
    return z


def predict(info,seq):
    net=session(info.player_position)
    z=features(info,seq)
    moves=info.legal_actions
    values=[]
    for start in range(0,len(moves),64):
        actions=moves[start:start+64]
        batch=np.repeat(z[None],len(actions),axis=0)
        batch[:,0]=[_cards2array(m) for m in actions]
        x=np.repeat(BID[None],len(actions),axis=0)
        values.append(net.run(None,{'z':batch,'x':x})[0].reshape(-1))
    result=np.concatenate(values)
    if len(result)!=len(moves) or not np.isfinite(result).all():
        raise ValueError('Invalid ResNet output')
    return result


def ranked(info,count=3):
    # The table reader pads the first round with empty seats before the
    # landlord's opening lead. ResNet distinguishes padding from a real pass.
    seq=info.card_play_action_seq
    start=next((i for i,m in enumerate(seq) if m),len(seq))
    return np.argsort(-predict(info,seq[start:]),kind='stable')[:count].tolist()


def propose(info):
    return ranked(info,1)[0]


_replies={}


def cached_reply(info):
    """Per-process reuse only for exactly matching network inputs and move order."""
    key=(info.player_position,bytes(info.player_hand_cards),bytes(info.other_hand_cards),
         tuple((info.num_cards_left_dict[r],bytes(info.played_cards[r])) for r in ORDER),
         tuple(map(bytes,info.card_play_action_seq[-32:])),tuple(map(bytes,info.legal_actions)))
    if key not in _replies:
        result=propose(info)
        if len(_replies)>=1024:
            _replies.clear()
        _replies[key]=result
    return _replies[key]
