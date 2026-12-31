"""Compare complete public histories with the desktop path and the FPDou bundle."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import sys
from tempfile import TemporaryDirectory
from types import ModuleType
from unittest.mock import patch
from zipfile import ZipFile

from duplicate_benchmark import deal, e

ARCHIVE='5e6f3d13d83b066261f31b8b55fb03701967e247b6e93e6d35e648742c6674dd'


def reference(source,directory):
    # Do not import arbitrary code from user-supplied archives.
    if hashlib.sha256(source.read_bytes()).hexdigest()!=ARCHIVE:
        raise ValueError('Unrecognized FPDou distribution')
    import torch
    from export_fpdou import HASHES
    torch.set_num_threads(2)
    with ZipFile(source) as z:
        for package in ('fpdou','fpdou.env','fpdou.dmc'):
            folder=directory.joinpath(*package.split('.'))
            folder.mkdir(parents=True,exist_ok=True)
            # The training package initializer imports optional RL dependencies.
            module=ModuleType(package)
            module.__path__=[str(folder)]
            sys.modules[package]=module
        for name in z.namelist():
            if name.startswith('fpdou/fpdou/env/') and name.endswith('.py') or name=='fpdou/fpdou/dmc/cnn_dist_models.py':
                directory.joinpath(name[6:]).write_bytes(z.read(name))
        from fpdou.env.env import get_obs2d
        from fpdou.env.game import GameEnv
        from fpdou.dmc.cnn_dist_models import model_dict
        models={}
        for role,digest in HASHES.items():
            path=directory/f'{role}_weights.ckpt'
            path.write_bytes(z.read(f'fpdou/checkpoints/final/{path.name}'))
            if hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
                raise ValueError(f'Unexpected {role} weights')
            model=model_dict[role](in_channels=69,out_conv=64,out_res=64,blocks=5,eval_criteria='winrate')
            model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
            models[role]=model.eval()

    @torch.inference_mode()
    def evaluate(info):
        game=GameEnv.__new__(GameEnv)
        game.acting_player_position=info.player_position
        game.info_sets={info.player_position:info}
        game.card_play_action_seq=info.card_play_action_seq
        moves=game.get_legal_card_play_actions()
        if moves!=info.legal_actions:
            raise AssertionError('Reference legal action list differs')
        x=get_obs2d(info)['x_batch']
        model=models[info.player_position]
        inputs=torch.from_numpy(x).float()
        logits=model(inputs,return_value=True)['values']
        result=2*logits.softmax(1)[:,4:].sum(1)-1
        return x,result.numpy(),int(model(inputs)['action'].item())
    return evaluate


def positions(count,seed):
    rng=random.Random(seed)
    while count:
        game=e.GameEnv(None)
        cards=deal(seed)
        initial=cards["three_landlord_cards"].copy()
        game.card_play_init(cards)
        seed+=1
        while not game.game_over:
            info=game.game_infoset
            if len(info.legal_actions)>1:
                info.initial_bottom=initial
                yield info
                count-=1
                if not count:
                    return
            game.players=[info.player_position]
            game.step(None,rng.choice(info.legal_actions))


def desktop(info):
    seat=e.ROLES.index(info.player_position)
    seq=[[],[]]+info.card_play_action_seq
    right,left=seq[-2:]
    history=list(zip(seq[seat:-2:3],seq[seat+1:-2:3],seq[seat+2:-2:3]))
    unseen=Counter(info.other_hand_cards)
    bar=(unseen[20]+unseen[30],)+tuple(unseen[r] for r in e.BAR_RANKS)
    sizes=tuple(info.num_cards_left_dict[e.ROLES[i]] for i in (seat-1,(seat+1)%3))
    trace={}
    plans=[]
    with patch.object(e.fpdou_policy,'scores',wraps=e.fpdou_policy.scores) as scored:
        answer=e.suggest(info.player_hand_cards,left,right,seat,history,bar,sizes,
                         bottom=info.initial_bottom,trace=trace,plan=plans,pure=True)
    assert not plans and trace['reliable'] and not trace.get('bottom_conflict')
    scored.assert_called_once()
    observed,bottom=scored.call_args.args
    assert observed.legal_actions==info.legal_actions
    assert bottom==sorted(info.three_landlord_cards)
    assert Counter(observed.other_hand_cards)==unseen
    assert observed.num_cards_left_dict==info.num_cards_left_dict
    # The desktop pads up to two empty slots before the landlord opens.
    assert observed.card_play_action_seq[2-seat:]==info.card_play_action_seq
    return answer,e.fpdou_policy.encode(observed,bottom),e.np.array([v for _,v in trace['all_scores']])


def audit(count,seed,oracle=None):
    seats=Counter()
    actions=changed=0
    max_error=0.
    for info in positions(count,seed):
        seat=info.player_position
        seats[seat]+=1
        actions+=len(info.legal_actions)
        answer,x,values=desktop(info)
        if oracle:
            expected,scores,index=oracle(info)
        else:
            expected=e.fpdou_policy.encode(info)
            scores=e.fpdou_policy.scores(info)
            index=int(e.np.argmax(scores))
        e.np.testing.assert_array_equal(x,expected)
        max_error=max(max_error,float(e.np.max(abs(scores-values))))
        e.np.testing.assert_allclose(scores,values,atol=2e-5,rtol=1e-5)
        changed+=answer!=(e.show(info.legal_actions[index]) or '不出')
    result=dict(reference='FPDou' if oracle else 'local',positions=count,seats=seats,
                actions=actions,max_error=max_error,different_top1=changed)
    print(json.dumps(result))
    if changed:
        raise AssertionError(f'{changed} action mismatches')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--archive',type=Path)
    parser.add_argument('--positions',type=int,default=1000)
    parser.add_argument('--seed',type=int,default=930000)
    args=parser.parse_args()
    if args.positions<1:
        parser.error('positive number of positions required')
    with TemporaryDirectory() as tmp:
        oracle=reference(args.archive,Path(tmp)) if args.archive else None
        audit(args.positions,args.seed,oracle)
