"""Offline replay checks for 20261224_211855.mp4."""
import sys
from unittest.mock import patch
import cv2
import advisor as a
import endgame
from engine import cards, suggest

video = cv2.VideoCapture(sys.argv[1])
assert video.isOpened()


def read(second):
    video.set(cv2.CAP_PROP_POS_FRAMES, round(second * video.get(cv2.CAP_PROP_FPS)))
    ok, screen = video.read()
    assert ok, second
    table = screen[198:820, 305:1334]
    return table, a.inspect_table(table)


for second in (8, 125, 193):
    _, frame = read(second)
    assert frame[2] == 'bid1', frame
    session = a.Advisor()
    session.update(frame)
    assert session.update(frame) == '建议叫 2 分'

turns = [('', '', '3456789'), ('', '', '7'), ('8', 'T', 'A'),
         ('2', '', 'X'), ('D', '', ''), ('3334', '6665', ''),
         ('TTTQ', '', ''), ('77', '', 'JJ'), ('AA', '', '22')]
history = [tuple(map(cards, row)) for row in turns]
for second, count, expected in [(247, 8, '2 2'), (251, 9, '5 5')]:
    table, (values, seat, state) = read(second)
    bar = a.read_bar(table)
    sizes = a.read_seats(table, seat, bar)
    assert (seat, state, sizes) == (0, 'play', (12, 2))
    plan = {}
    action = suggest(*map(cards, values), seat, history[:count], bar, sizes,
                     resnet=True, plan=plan)
    print(second, action, plan['reason'])
    assert action == expected, plan
    assert plan['ranked'] == [expected]
video.release()

hand = cards('2QQ855')
moves = list(map(list, endgame.legal(tuple(hand), ())))
pool = tuple(cards('AKKKKQJJ999844'))
wins, total = endgame.evaluate(hand, moves, 0, [], [], [pool], 2, seconds=4)
assert total == 91 and sum(wins) == wins[moves.index(cards('55'))] == 40
# Only use the inferred final distribution for retrospective analysis.
deal = (tuple(cards('JJ')), tuple(cards('Q999844KKKKA')), 1)
with patch('endgame.deals', return_value=[deal]):
    wins, total = endgame.evaluate(hand, moves, 0, [], [], [pool], 2, seconds=4)
    assert total == 1 and not any(wins)
print('Video and endgame checks OK')
