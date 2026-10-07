import math

import numpy as np

from geodepth.depth.ensemble import Ensemble
from geodepth.integration.handoff_hook import ResidualRuntime
from test_residual import _rows


def test_exported_ensemble_matches_offline_prediction():
    rows = _rows(300, "train", 1) + _rows(60, "holdout", 2)
    for r in rows:
        r.update(cx=600.0, cy=180.0)
    members = [{"method": "b_residual", "seed": s, "epochs": 30, "features": "shape",
                "base": {"method": "a_type_prior", "min_count": 1}} for s in (17, 29)]
    ens = Ensemble(members)
    ens.fit(rows)
    te = _rows(5, "val", 3)
    for r in te:
        r.update(cx=600.0, cy=180.0)
    z_off, _ = ens.predict(te)
    za, _ = ens.members[0].base.predict(te)
    rt = ResidualRuntime({"members": [m.export() for m in ens.members]})
    for r, z_a, z in zip(te, za, z_off):
        z_rt, s_rt = rt.correct(r, float(z_a))
        assert math.isclose(z_rt, z, rel_tol=1e-5) and s_rt > 0
