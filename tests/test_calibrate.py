from sxa.calibrate import select

def rows(art, m):
    return [dict(art=art, dose=d, null=False, reliance=r) for d, r in m.items()]

def test_select_targets_and_order():
    m = {1: .02, 2: .09, 3: .2, 4: .3, 5: .5, 6: .9}
    s = select(rows("X", m), {"X": list(m)})["X"]
    assert s["learnable"] and s["doses"] == [2, 3, 5, 6] and s["rho_dose"] == 6

def test_select_not_learnable_keeps_strongest():
    m = {1: .0, 2: .01, 3: .02, 4: .03, 5: .05}
    s = select(rows("X", m), {"X": list(m)})["X"]
    assert not s["learnable"] and s["doses"] == [2, 3, 4, 5]

def test_select_no_duplicates_when_saturated():
    m = {1: .95, 2: 1., 3: 1., 4: 1., 5: 1.}
    s = select(rows("X", m), {"X": list(m)})["X"]
    assert len(set(s["doses"])) == 4

def test_select_rho_dose_not_degenerate():
    m = {7900: 0., 7800: .004, 7700: .011, 7600: .036, 7400: .141, 7200: .4, 7000: .685}
    s = select(rows("D1", m), {"D1": list(m)})["D1"]
    assert s["rho_dose"] == 7000 and s["doses"] == [7600, 7400, 7200, 7000]
