"""energy.py：實測常數＋成本模型的每幀能量（需要 results/n6 的 300-VW 結果檔；沒有就跳過）。"""
import json

import numpy as np
import pytest

from gate_sim.esl import energy as en
from gate_sim.esl import n6cost

pytestmark = pytest.mark.skipif(not en.available("vw300"), reason="缺少 300-VW 的 E5–E7 或閘門長迴圈結果檔")


def test_every_frame_is_base_plus_det():
    C = en.constants("vw300")
    T = 300
    e = en.frame_energy({"det": C["det_unit_us"] * T}, T, "vw300")
    assert e["calls_per_frame"] == pytest.approx(1.0)
    assert e["above_mJ"] == pytest.approx(C["E_det_J"] * 1e3)
    assert e["whole_mJ"] == pytest.approx(C["P_base_W"] / C["fps"] * 1e3 + C["E_det_J"] * 1e3)
    assert e["gate_mJ"] == 0.0


def test_gate_items_and_linearity():
    C = en.constants("vw300")
    comp = {"census_verify": 1000.0, "census_select": 500.0, "diff": 200.0, "diff_ref": 100.0, "orb_key": 50.0}
    e = en.frame_energy(comp, 10, "vw300")
    d = C["dP_W"]
    want = (d["census_verify"] * 1000 + d["census_select"] * 500 + d["diff16"] * 300 + d["orb_track"] * 50) * 1e-6 / 10 * 1e3
    assert e["gate_mJ"] == pytest.approx(want)
    assert en.item_times(comp) == {"census_verify": 1000.0, "census_select": 500.0, "diff16": 300.0, "orb_track": 50.0}
    e2 = en.frame_energy({k: 2 * v for k, v in comp.items()}, 20, "vw300")     # 時間和幀數同乘 2 → 每幀能量不變
    assert e2["above_mJ"] == pytest.approx(e["above_mJ"])
    assert e["above_sdA_mJ"] > 0 and e["whole_sdA_mJ"] > e["above_sdA_mJ"]


def test_vigil_total_matches_gateloop_summary():
    """論文用的 VIGIL 每次總能量 = 扣除法兩項 × E2 時間的合計（2026-12-27：141.5 µJ）。"""
    u = en.unit_energy("vw300")
    vg = json.loads(en.VGL_SUMMARY.read_text(encoding="utf-8"))
    assert u["vigil"] == pytest.approx(vg["model_items"]["vw300"]["subtract"]["full_call_uJ"])
    assert round(u["vigil"], 1) == 141.5
    U = n6cost.unit_costs("vw300")
    comp = en.vigil_comp("vw300", ms=(U["vigil_down"] + U["vigil_gate"]) / 1e3, det_ms=0.0)
    assert comp["vigil_gate"] == pytest.approx(U["vigil_gate"])
    e = en.frame_energy(comp, 1.0, "vw300")
    assert e["gate_mJ"] * 1e3 == pytest.approx(u["vigil"])


def test_unit_energy_uses_dataset_times():
    C, U, u = en.constants("vw300"), n6cost.unit_costs("vw300"), en.unit_energy("vw300")
    assert u["det"] == pytest.approx(C["E_det_J"] * 1e6)
    assert u["census_ver"][32] == pytest.approx(C["dP_W"]["census_verify"] * U["census_ver"][32])
    assert u["orb_key"] == pytest.approx(C["dP_W"]["orb_track"] * U["orb_key"])
    assert np.isfinite(C["P_base_sd_W"]) and C["n_baselines"] == 4
