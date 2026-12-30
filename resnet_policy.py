"""ResNet policy with optional validated GPU batches in the desktop process."""
from functools import lru_cache
from pathlib import Path
from threading import Lock
from time import perf_counter
import numpy as np
from douzero.env.env import _cards2array
from acceleration import GpuRoute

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


GPU_BATCH=32
_gpu={}
_gpu_lock=Lock()


def gpu_batches():
    with _gpu_lock:
        return {role:entry[1] for role,entry in _gpu.items() if entry[0].ready()}


def _inputs(z):
    return {'z':z,'x':np.repeat(BID[None],len(z),axis=0)}


def prepare_gpu(stop):
    """Workers keep their CPU sessions. Only the main process owns GPU models."""
    import openvino as ov
    core=ov.Core()
    if not any(d.split('.')[0]=='GPU' for d in core.available_devices):
        return
    for role in ORDER:
        if stop.is_set():
            return
        cpu=session(role)
        model=core.read_model(str(Path(__file__).parent/'data'/('resnet_'+role+'.onnx')))
        model.reshape({'x':[GPU_BATCH,15],'z':[GPU_BATCH,40,54]})
        gpu=core.compile_model(model,'GPU',{'INFERENCE_PRECISION_HINT':'f32','PERFORMANCE_HINT':'LATENCY'})
        rng=np.random.default_rng(108)
        times=[]
        for _ in range(4):
            z=rng.integers(0,2,(GPU_BATCH,40,54)).astype(np.float32)
            feed=_inputs(z)
            ref=cpu.run(None,feed)[0]
            start=perf_counter()
            out=gpu(feed)[0]
            times.append(perf_counter()-start)
            if out.shape!=ref.shape or not np.allclose(out,ref,rtol=1e-4,atol=1e-5):
                break
        else:
            for size in (8,16,GPU_BATCH):
                feed=_inputs(z[:size])
                timings=[]
                for _ in range(3):
                    start=perf_counter()
                    cpu.run(None,feed)
                    timings.append(perf_counter()-start)
                if np.median(times[1:])<.85*np.median(timings):
                    with _gpu_lock:
                        _gpu[role]=(GpuRoute(gpu,np.median(timings)),size)
                    break


def _infer(role,batch):
    cpu=session(role)
    with _gpu_lock:
        device=_gpu.get(role)
        if device and device[0].ready() and device[1]<=len(batch)<=GPU_BATCH:
            try:
                padded=np.zeros((GPU_BATCH,40,54),np.float32)
                padded[:len(batch)]=batch
                start=perf_counter()
                values=device[0].model(_inputs(padded))[0].reshape(-1)
                device[0].observe(perf_counter()-start)
                if values.size!=GPU_BATCH or not np.isfinite(values).all():
                    raise ValueError('Invalid GPU output')
                return values[:len(batch)].copy()
            except Exception:
                _gpu.pop(role,None)
    return cpu.run(None,_inputs(batch))[0].reshape(-1)


def public_bottom(info):
    return getattr(info,'public_bottom',info.three_landlord_cards) or ()


def features(info,seq):
    # Row zero is the proposed action. Unobserved bottom cards stay blank.
    z=np.zeros((40,54),np.float32)
    for role,offset in zip(ORDER,(0,20,37)):
        z[1,offset+info.num_cards_left_dict[role]-1]=1
    z[2]=_cards2array(info.player_hand_cards)
    z[3]=_cards2array(info.other_hand_cards)
    z[4]=_cards2array(public_bottom(info))
    for i,role in enumerate(ORDER,5):
        z[i]=_cards2array(info.played_cards[role])
    history=seq[-32:]
    z[8:]=-1
    for i,m in enumerate(reversed(history),40-len(history)):
        z[i]=_cards2array(m)
    return z


def predict(info,seq,*,cpu_only=False):
    role=info.player_position
    z=features(info,seq)
    moves=info.legal_actions
    values=[]
    device=_gpu.get(role)
    use_gpu=not cpu_only and device is not None and device[0].ready() and len(moves)>=device[1]
    size=GPU_BATCH if use_gpu else 64
    for start in range(0,len(moves),size):
        actions=moves[start:start+size]
        batch=np.repeat(z[None],len(actions),axis=0)
        batch[:,0]=[_cards2array(m) for m in actions]
        values.append(_infer(role,batch) if use_gpu else
                      session(role).run(None,_inputs(batch))[0].reshape(-1))
    result=np.concatenate(values)
    if len(result)!=len(moves) or not np.isfinite(result).all():
        raise ValueError('Invalid ResNet output')
    # Re-score near ties on the reference backend, including the top-three cutoff.
    if use_gpu and np.any(np.diff(np.sort(result)[-4:])<1e-5):
        return predict(info,seq,cpu_only=True)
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
         bytes(public_bottom(info)),
         tuple((info.num_cards_left_dict[r],bytes(info.played_cards[r])) for r in ORDER),
         tuple(map(bytes,info.card_play_action_seq[-32:])),tuple(map(bytes,info.legal_actions)))
    if key not in _replies:
        result=propose(info)
        if len(_replies)>=1024:
            _replies.clear()
        _replies[key]=result
    return _replies[key]
