"""Adaptive scheduling, fallback and optional local GPU parity checks."""
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from time import perf_counter
from unittest.mock import Mock, patch
import sys

import advisor
import engine as e
import jj_recognition as ocr
import numpy as np
import resnet_policy as policy
from acceleration import GpuRoute
from compare_cloud import CASES, position


def fallback():
    with patch('acceleration.perf_counter',return_value=1.) as now:
        route=GpuRoute(None,.01)
        for _ in range(3):
            route.observe(.02)
        assert not route.ready()
        now.return_value=17.
        assert route.ready()
    with patch('engine._cpu_times',side_effect=[(0,0),(1,100),(60,200)]):
        with e.SearchPool(12) as pool:
            pool.checked-=1
            assert pool.queue_limit()==11
            pool.checked-=1
            assert pool.queue_limit()==13
    info=position(CASES[-1])[0][0]
    role=info.player_position
    baseline=policy.predict(info,[],cpu_only=True)
    for bad in (Mock(side_effect=RuntimeError),Mock(return_value=[np.full(32,np.nan)])):
        with patch.object(policy,'_gpu',{role:(GpuRoute(bad,1.),8)}):
            np.testing.assert_array_equal(policy.predict(info,[]),baseline)
            assert not policy.gpu_batches()
    image=np.zeros((300,1400,3),np.uint8)
    expected=ocr.yolo_detect(image)
    net=Mock()
    net.forward.side_effect=RuntimeError
    with patch.object(ocr,'_accelerated',{ocr.active_model:GpuRoute(net,1.)}):
        assert ocr.yolo_detect(image)==expected and not ocr.gpu_ready(ocr.active_model)
    print('CPU load, GPU cooldown and fallback OK',flush=True)


def gpu():
    with ThreadPoolExecutor(1) as warm:
        warm.submit(advisor.warm_policy,Event()).result()
        print('GPU batches',policy.gpu_batches(),flush=True)
        assert len(policy.gpu_batches())==3
        for role in policy.ORDER:
            z=np.random.default_rng(9).integers(0,2,(32,40,54)).astype(np.float32)
            cpu=policy.session(role)
            ref=cpu.run(None,policy._inputs(z))[0].ravel()
            np.testing.assert_allclose(policy._infer(role,z),ref,rtol=1e-4,atol=1e-5)
            assert role in policy.gpu_batches()
        for case in CASES:
            info=position(case)[0][0]
            seq=info.card_play_action_seq
            ref=policy.predict(info,seq,cpu_only=True)
            out=policy.predict(info,seq)
            np.testing.assert_allclose(out,ref,rtol=1e-4,atol=1e-5)
            assert out.argmax()==ref.argmax()
        device=warm.submit(ocr.prepare_gpu,ocr.active_model).result()
        assert device
        print(device,flush=True)


def benchmark():
    with e.start_workers() as pool:
        plans=[position(case)[0] for case in CASES]
        e.deepen(plans[0],1,Event(),pool=pool,sample_cap=16)
        for level in (1,2,4):
            times=[]
            for plan in plans:
                trace={'clock_seconds':15}
                start=perf_counter()
                move,_=e.deepen(plan,level,Event(),trace,pool=pool)
                times.append(perf_counter()-start)
                print(level,move,trace.get('trials'),round(times[-1],3),flush=True)
            print('mean',level,round(np.mean(times),3),flush=True)


if __name__=='__main__':
    fallback()
    if '--gpu' in sys.argv:
        gpu()
    if '--benchmark' in sys.argv:
        benchmark()
