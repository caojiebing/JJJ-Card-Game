"""No network or actual credentials needed."""
import json
from unittest.mock import patch
import compare_cloud as c


def verify():
    cases=list(map(c.position,c.CASES))
    assert [(d['左剩'],d['右剩']) for _,d,_,_ in cases]==[(17,16),(4,14),(6,5),(17,14),(12,12)]
    plan,data,moves,quick=cases[0]
    assert quick=='Q' and '5 5' in moves
    with patch('cloud_api.getproxies',return_value={}),patch('compare_cloud.http.client.HTTPSConnection') as connect:
        with patch('builtins.input',side_effect=['1','NO']):
            c.main()
        connect.assert_not_called()
        response=connect.return_value.getresponse.return_value
        response.status=200
        def answer(idx):
            response.read.return_value=json.dumps(dict(choices=[dict(message=dict(
                content=json.dumps(dict(id=idx))))])).encode()
        for provider in ('free','bailian'):
            answer(moves.index('5 5'))
            result=c.ask(provider,'ws-test','mock-token',data)
            assert result[0]=='5 5'
            host=connect.call_args.args[0]
            assert host==('openrouter.ai' if provider=='free' else 'ws-test.cn-beijing.maas.aliyuncs.com')
            args=connect.return_value.request.call_args.args
            assert args[0]=='POST' and args[1].endswith('/chat/completions')
            assert b'mock-token' not in args[2] and args[3]['Authorization']=='Bearer mock-token'
            assert ('enable_thinking' in json.loads(args[2]))==(provider=='bailian')
        for idx in (-1,True,1.5,'2',len(moves)):
            answer(idx)
            try:
                c.ask('bailian','','mock-token',data)
                raise AssertionError(idx)
            except ValueError:
                pass
        response.status=302
        try:
            c.ask('bailian','','mock-token',data)
            raise AssertionError('unexpected redirect')
        except ConnectionError as exc:
            assert exc.errno==302
        connect.return_value.request.side_effect=TimeoutError
        with patch('builtins.input',side_effect=['2','YES']),patch('sys.stdin.isatty',return_value=True),patch(
                'getpass.getpass',return_value='mock-token'),patch('engine.start_workers',return_value=None),patch(
                'engine.deepen',side_effect=[(q,'test') for _,_,_,q in cases]) as deepen:
            connect.reset_mock()
            c.main()
            assert connect.call_count==1 and deepen.call_count==5
    assert set(c.evaluate(plan,moves,[quick,'5 5'],None,4))=={'Q','5 5'}
    print('Cloud comparison checks OK')


if __name__=='__main__':
    verify()
