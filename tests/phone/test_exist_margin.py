"""lane_exist_margin (amendment 11 A1): decode_ufldv2 exist margin + lane_replay all-row logits round trip."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "phone"))
import lane_mirror as LM  # noqa: E402
import lane_replay as LR  # noqa: E402

L, R, G = 4, 72, 100


def logits(rows_on, rows_soft, soft_gap=-0.5, cell_of=lambda i: 40, lane=1):
    loc = np.full((L, R, G), -3.0, dtype=np.float32)
    ex = np.zeros((L, R, 2), dtype=np.float32)
    ex[..., 0], ex[..., 1] = 4.0, -4.0                    # absent, far below any margin
    for i in range(R):
        loc[lane, i, cell_of(i)] = 6.0
    for i in rows_on:
        ex[lane, i] = (-2.0, 2.0)
    for i in rows_soft:
        ex[lane, i] = (0.0, soft_gap)                     # on - off = soft_gap < 0
    return {"loc": loc, "exist": ex}


def ys(lanes):
    return [round(y, 3) for _, y in lanes[0]] if lanes else []


def test_margin_zero_is_the_old_decoder():
    out = logits(range(0, 20), range(20, 40))
    assert LM.decode_ufldv2(out, G) == LM.decode_ufldv2(out, G, exist_margin=0.0)
    assert len(LM.decode_ufldv2(out, G)[0]) == 20


def test_margin_extends_a_continuous_lane_only():
    out = logits(range(0, 20), range(20, 40))
    assert len(LM.decode_ufldv2(out, G, exist_margin=1.0)[0]) == 40
    assert len(LM.decode_ufldv2(out, G, exist_margin=0.4)[0]) == 20       # -0.5 not above -0.4
    # a soft row more than 2 rows above the last kept row is not kept, and the chain stops there
    gap = logits(range(0, 20), [23, 24, 25])
    assert len(LM.decode_ufldv2(gap, G, exist_margin=1.0)[0]) == 20
    # a soft row whose argmax jumps > 3 cells is not kept
    jump = logits(range(0, 20), range(20, 30), cell_of=lambda i: 40 if i < 20 else 50)
    assert len(LM.decode_ufldv2(jump, G, exist_margin=1.0)[0]) == 20
    # soft rows alone (no hard row below) are never a lane
    alone = logits([], range(0, 30))
    assert LM.decode_ufldv2(alone, G, exist_margin=1.0) == []


def test_all_row_logits_round_trip():
    out = logits(range(0, 20), range(20, 40), cell_of=lambda i: 30 + i // 10)
    flat = np.concatenate([out["loc"].reshape(-1), out["exist"].reshape(-1)])
    win = LR.compact_logits({"logits": flat}, G, all_rows=True)
    back = LR.expand_logits(win)
    for tau in (0.0, 1.0, 3.0):
        assert LM.decode_ufldv2({"logits": back}, G, exist_margin=tau) == LM.decode_ufldv2(out, G, exist_margin=tau)
    # the old compact format still decodes margin 0 the same
    old = LR.expand_logits(LR.compact_logits({"logits": flat}, G))
    assert LM.decode_ufldv2({"logits": old}, G) == LM.decode_ufldv2(out, G)
