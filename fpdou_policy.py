"""FPDou win-rate inference using only the public observation."""
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np


RANKS = {card: i for i, card in enumerate((*range(3, 15), 17, 20, 30))}
ORDER = ('landlord', 'landlord_down', 'landlord_up')


@lru_cache(3)
def session(role):
    import onnxruntime as ort
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.add_session_config_entry('session.intra_op.allow_spinning', '0')
    path = Path(__file__).parent / 'data' / f'fpdou_{role}.onnx'
    return ort.InferenceSession(str(path), options, providers=['CPUExecutionProvider'])


def _put(plane, cards, action=False):
    if action and not cards:
        plane[1:, 13:] = 1
    for card, count in Counter(cards).items():
        plane[:count, RANKS[card]] = 1


def encode(info, bottom=None):
    seat = ORDER.index(info.player_position)
    common = np.zeros((69, 4, 15), np.float32)
    _put(common[1], info.player_hand_cards)
    _put(common[2], info.other_hand_cards)
    common[3] = common[2]
    for offset in range(3):
        _put(common[4 + offset], info.played_cards[ORDER[seat - offset]])
    _put(common[7], info.three_landlord_cards if bottom is None else bottom)
    history = info.card_play_action_seq
    # Desktop history can start with empty slots before the landlord opens.
    start = next((i for i, move in enumerate(history) if move), len(history))
    for i, move in enumerate(reversed(history[max(start, len(history) - 60):])):
        _put(common[8 + i], move, action=True)
    batch = np.repeat(common[None], len(info.legal_actions), axis=0)
    for row, move in zip(batch, info.legal_actions):
        _put(row[0], move, action=True)
    return batch


def scores(info, bottom=None):
    model = session(info.player_position)
    x = encode(info, bottom)
    # Bound intermediate feature maps for large opening hands.
    win = np.concatenate([model.run(None, {'x': x[i:i+64]})[0]
                          for i in range(0, len(x), 64)])
    return 2 * win - 1  # existing search uses expected outcome in [-1, 1]
