"""Build an AIFS initial state from ECMWF Open Data (free, no CDS account).

Faithful port of ECMWF's official run_AIFS_v1.1 notebook: fetch surface, soil and
pressure-level params for t-6h and t0, shift longitudes to 0-360, interpolate 0.25deg -> N320,
rename soil params to training names, and convert geopotential height to geopotential.

Requires: ecmwf-opendata, earthkit-data, earthkit-regrid.
"""

import datetime
from collections import defaultdict

PARAM_SFC = ["10u", "10v", "2d", "2t", "msl", "skt", "sp", "tcw", "lsm", "z", "slor", "sdor"]
PARAM_SOIL = ["vsw", "sot"]
PARAM_PL = ["gh", "t", "u", "v", "w", "q"]
LEVELS = [1000, 925, 850, 700, 600, 500, 400, 300, 250, 200, 150, 100, 50]
SOIL_LEVELS = [1, 2]
_SOIL_RENAME = {"sot_1": "stl1", "sot_2": "stl2", "vsw_1": "swvl1", "vsw_2": "swvl2"}


def _get_open_data(base_date, param, levelist=None):
    import numpy as np
    import earthkit.data as ekd
    import earthkit.regrid as ekr

    levelist = levelist or []
    dates = [base_date - datetime.timedelta(hours=6), base_date]  # t-6h, t0
    fields = defaultdict(list)
    for date in dates:
        data = ekd.from_source("ecmwf-open-data", date=date, param=param, levelist=levelist)
        for f in data:
            # For surface params (no levelist requested), keep ONLY surface-type fields.
            # Open-data also returns 'z' for every pressure level; without this filter they
            # all collapse under key 'z' -> wrong shape (30, N) instead of (2, N).
            if not levelist and f.metadata("levtype", default="sfc") not in ("sfc", "sol"):
                continue
            assert f.to_numpy().shape == (721, 1440)
            values = np.roll(f.to_numpy(), -f.shape[1] // 2, axis=1)          # 0-360
            values = ekr.interpolate(values, {"grid": (0.25, 0.25)}, {"grid": "N320"})
            name = f"{f.metadata('param')}_{f.metadata('level')}" if levelist \
                else f.metadata("param")
            fields[name].append(values)
    for p, vals in fields.items():
        fields[p] = np.stack(vals)
    return fields


def build_input_state(date=None) -> dict:
    """Return {'date': DATE, 'fields': {...}} ready for runner.run(input_state=...)."""
    from ecmwf.opendata import Client as OpendataClient

    DATE = date or OpendataClient().latest()
    fields = {}
    fields.update(_get_open_data(DATE, PARAM_SFC))

    soil = _get_open_data(DATE, PARAM_SOIL, SOIL_LEVELS)
    for k, v in soil.items():
        fields[_SOIL_RENAME[k]] = v

    fields.update(_get_open_data(DATE, PARAM_PL, LEVELS))
    for level in LEVELS:                       # geopotential height -> geopotential
        gh = fields.pop(f"gh_{level}")
        fields[f"z_{level}"] = gh * 9.80665

    return {"date": DATE, "fields": fields}
