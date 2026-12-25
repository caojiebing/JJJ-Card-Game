"""Compare the same complete deal sequences with and without live workers."""
from threading import Event, Timer
from time import perf_counter
from unittest.mock import patch

import engine
from engine import cards, suggest, deepen, start_workers
from verify_strength import bar


def verify():
    plans=[]
    history=[tuple(map(cards,row)) for row in [
        ('','','778899'),('','','3QQQ'),('4KKK','',''),('9','T','2'),
        ('','X',''),('','334455',''),('','6667','')]]
    suggest(cards('5TJJJJAAD'),[8],[],0,history,(0,3,2,1,1,0,2,1,1,1,1,1,1,1),
            (4,12),plan=plans,bottom=cards('77T'))
    for seat in range(3):
        suggest(cards('2AAQQJJ843'),[12],[10],seat,bar=bar('KK337788T3456789JQK2'),
                remaining=(10,10),plan=plans)
    suggest(cards('34789TJK2'),[9],[],0,bar=bar('3456789TJ'),remaining=(2,7),plan=plans)
    assert len(plans)==5
    pool=start_workers()
    assert pool is not None
    def run(plan,workers):
        trace={}
        start=perf_counter()
        result=deepen(plan,4,Event(),trace,pool=workers)
        elapsed=perf_counter()-start
        for key in ('latest','partial'):
            trace.pop(key,None)
        assert trace['trials'] and trace['reason']!='incomplete'
        return (result,trace),elapsed
    try:
        with patch.object(engine,'LEVELS',(*engine.LEVELS[:4],('test',60.,7,16,32))):
            for plan in plans:
                expected,a=run(plan,None)
                actual,b=run(plan,pool)
                assert expected==actual,(expected,actual)
                print(plan[1],actual[1]['trials'],round(a,3),round(b,3),flush=True)
        stop=Event()
        Timer(.08,stop.set).start()
        start=perf_counter()
        trace={}
        deepen(plans[1],4,stop,trace,pool=pool)
        assert perf_counter()-start<.5 and trace['reason']=='incomplete'
    finally:
        pool.shutdown(cancel_futures=True)
    # A closed pool must still allow a serial recommendation.
    with patch.object(engine,'LEVELS',(*engine.LEVELS[:4],('test',60.,7,16,32))):
        assert run(plans[-1],pool)[0]==actual


if __name__=='__main__':
    verify()
    print('Parallel search OK')
