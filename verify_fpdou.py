"""Exercise FPDou encoding, batched inference and the desktop suggestion path."""
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import engine
import fpdou_policy as fp


def check():
    for seat, role in enumerate(fp.ORDER):
        info = SimpleNamespace(player_position=role, player_hand_cards=[3, 3, 20],
                               other_hand_cards=[4, 30], three_landlord_cards=[4],
                               played_cards=dict(zip(fp.ORDER, ([5], [6], [7]))),
                               card_play_action_seq=[[], [], [5], [6], [7], []],
                               legal_actions=[[], [3], [3, 3], [20]])
        x = fp.encode(info)
        assert x.shape == (4, 69, 4, 15)
        assert x[0, 0, 1:, 13:].sum() == 6 and x[2, 0, :2, 0].sum() == 2
        assert x[0, 1, 0, 13] == x[0, 2, 0, 14] == 1
        np.testing.assert_array_equal(x[:, 2], x[:, 3])
        for offset in range(3):
            assert x[0, 4 + offset, 0, 2 + (seat - offset) % 3] == 1
        assert x[0, 7, 0, 1] == 1 and x[0, 8].sum() == 6
        assert x[0, 9, 0, 4] == 1 and not x[:, 12:].any()
        values = fp.scores(info)
        assert values.shape == (4,) and np.all(np.abs(values) <= 1)
        info.legal_actions *= 17
        np.testing.assert_allclose(fp.scores(info), np.tile(values, 17), atol=1e-5)

    trace = {}
    hand = engine.cards('333445566778899TJQKA')
    answer = engine.suggest(hand, [], [], 0, bottom=[3, 4, 5], trace=trace)
    assert tuple(engine.cards(answer)) in engine.ordered_actions(tuple(hand), ())
    assert len(trace['all_scores']) > 64
    for seat in range(3):
        plans = []
        trace = {}
        with patch.object(engine, 'scores', wraps=engine.scores) as wp:
            engine.suggest(engine.cards('2AAQQJJ843'), [12], [10], seat,
                           bar=(0,1,1,3,1,1,1,1,3,3,1,1,1,2), remaining=(10,10),
                           plan=plans, trace=trace, blend=True)
            wp.assert_called_once()
        info, _, _, _, _, values = plans[0]
        raw = engine.scores(info.player_position, engine.get_obs(info))
        np.testing.assert_allclose(values, (fp.scores(info) + np.clip(raw, -1, 1)) / 2)
        assert np.all(np.abs(values) <= 1)
    print('FPDou OK', answer, 'blend OK for all seats')


if __name__ == '__main__':
    check()
