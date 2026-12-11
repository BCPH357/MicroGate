"""P8／E2：閘門單項測試（計畫書第 4 節）。板上逐幀量每個閘門／核心的週期數與 L1 D-cache refill（冷快取），
另外抽 LK 追蹤的輸入輸出，在 PC 上用同一份 C 程式（P4 的 DLL）重算，檢查板上和 PC 逐位元相同。

  .venv/Scripts/python.exe scripts/n6/p8_e2.py [--datasets ami vw300]
→ results/n6/E2/<ds>_c<k>.csv（逐幀）、results/n6/E2_gates.csv（彙總）、results/n6/E2/lk_check.json、
  results/n6/E2/resident.json（常駐記憶體）、results/n6/E2/disasm_check.txt（反組譯 SIMD 檢查）
"""
from __future__ import annotations

import argparse
import ctypes as C
import json
import re
import struct
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import n6_bench as B  # noqa: E402
from n6_common import BUILD, OUT, ROOT, clip_frames, flash_meta  # noqa: E402

from gate_sim.config import load_config  # noqa: E402
from gate_sim.esl.events import all_rows  # noqa: E402

CFGS = ["configs/base.yaml", "configs/esl.yaml", "configs/esl_w16.yaml"]
E2 = OUT / "E2"
KS = [8, 12, 20, 32]
F = (["sel_cyc", "sel_ref", "sel_pts", "ver_cyc", "ver_ref", "ver_fail"], 4)
COLS = ["frame", "nface"] + [f"{n}_K{k}" for n in F[0] for k in KS] + [
    "d16_cyc", "d16_ref", "d16_cnt", "st_cyc", "st_ref", "st_area", "st_y160_cyc", "kf_step_cyc", "kf_upd_cyc", "kf_r",
    "luma_cyc", "luma_ref", "pyr_cyc", "pyr_ref", "sch_cyc", "sch_ref", "fast_cyc", "fast_ref", "fast_n",
    "harris_cyc", "angle_cyc", "nkp", "rs_cyc", "rs_ref", "ncc_cyc", "ncc_px", "dot_cyc",
    "trk_cyc", "trk_luma", "trk_pyr", "trk_lk", "trk_ncc", "trk_iters", "trk_pts", "trk_pyrpx", "trk_nccpx", "key"]
REC = struct.Struct("<HH61I")
CAP = struct.Struct("<5i80f80f40B120B")
LINE = 32   # Cortex-M55 L1 D-cache 行大小（B）


def parse(res, data):
    assert res["rec_bytes"] == REC.size, (res["rec_bytes"], REC.size)
    df = pd.DataFrame([REC.unpack_from(data, i * REC.size) for i in range(res["n_rec"])], columns=COLS)
    off = res["n_rec"] * REC.size
    assert res["info"][1] == CAP.size, (res["info"][1], CAP.size)
    caps = []
    for j in range(res["info"][0]):
        v = CAP.unpack_from(data, off + j * CAP.size)
        n = v[4]
        caps.append(dict(rx=v[0], ry=v[1], rw=v[2], rh=v[3], n=n, p0=np.array(v[5:85], np.float32)[: 2 * n],
                         p1=np.array(v[85:165], np.float32)[: 2 * n], st=np.array(v[165:205], np.uint8)[:n],
                         it=np.array(v[205:325], np.uint8)[: 3 * n]))
    return df, caps


def lk_check(lib, ds, c, caps, rekey):
    frames = clip_frames(ds, c)
    out = []
    for j, cp in enumerate(caps):
        k = 1 + j * rekey
        if cp["n"] == 0:
            continue
        ys = [cv2.cvtColor(frames[t], cv2.COLOR_RGB2GRAY)[cp["ry"]: cp["ry"] + cp["rh"], cp["rx"]: cp["rx"] + cp["rw"]].copy()
              for t in (k - 1, k)]
        n = cp["n"]
        p0 = np.ascontiguousarray(cp["p0"], np.float32)
        p1 = np.zeros(2 * n, np.float32)
        st = np.zeros(n, np.uint8)
        it = np.zeros(3 * n, np.uint8)
        u8 = C.POINTER(C.c_uint8)
        f32 = C.POINTER(C.c_float)
        lib.host_lk(ys[0].ctypes.data_as(u8), ys[1].ctypes.data_as(u8), cp["rw"], cp["rh"], n, p0.ctypes.data_as(f32),
                    p1.ctypes.data_as(f32), st.ctypes.data_as(u8), it.ctypes.data_as(u8), 23, 3, 20, 0.03)
        out.append(dict(clip=c, frame=k, n=n, p1_bit_exact=bool(np.array_equal(p1.view(np.uint32), cp["p1"].view(np.uint32))),
                        p1_maxdiff=float(np.abs(p1 - cp["p1"]).max()), status_equal=bool(np.array_equal(st, cp["st"])),
                        iters_equal=bool(np.array_equal(it, cp["it"]))))
    return out


def resident(res_info):
    """常駐記憶體：結構大小（韌體回報）＋閘門程式碼大小（ELF 符號）。"""
    nm = B.GCC_BIN / "arm-none-eabi-nm.exe"
    import subprocess

    p = subprocess.run([str(nm), "--print-size", "--size-sort", "-C", str(B.ELF)], capture_output=True, text=True)
    code = {}
    groups = {"census": r"^census_", "diff16": r"^diff16_", "statues": r"^statues_", "kalman": r"^kf_|^kalman", "lk": r"^lk_",
              "orb_kernels": r"^fast9_|^orb_|^resize_bilinear|^ncc_", "policy": r"^policy_", "orbroi": r"^orbroi_|^orb_lite|^roi_luma"}
    for line in p.stdout.splitlines():
        parts = line.split()
        if len(parts) == 4 and parts[2].lower() in ("t", "w"):
            for g, pat in groups.items():
                if re.search(pat, parts[3]):
                    code[g] = code.get(g, 0) + int(parts[1], 16)
    return dict(code_bytes=code, census_face_t=res_info[2], kf_t=res_info[3], orb_roi_pyramid_bytes_each=res_info[4],
                lk_full_pyramid_with_deriv=res_info[5], lk_full_pyramid_img_only=res_info[6],
                census_scratch=32768 * 4, statues_buffers=dict(y160_prev=25600, mask=25600, stack=51200),
                diff16_ref=256)


def disasm_check():
    dis = (BUILD / "fw" / "gates_fw.dis").read_text(errors="replace")
    pat = (r"\bq[0-7]\b|vctp|vldr[bhw]\.|vstr[bhw]\.|\.i8\b|\.s8\b|\.u8\b|\bsadd8|\buadd8|\bssub8|\busub8|\busad8|\busada8|"
           r"\bsadd16|\buadd16|\bssub16|\busub16|\bsmlad|\bsmuad|\bqadd8|\bqsub8|\bsel\b|\bsxtb16|\buxtb16|\bpkhbt|\bpkhtb")
    hits = [l for l in dis.splitlines() if re.search(pat, l.split(";")[0])]
    n_ins = sum(1 for l in dis.splitlines() if re.match(r"^\s+[0-9a-f]+:\s", l))
    txt = (f"反組譯對象：韌體裡用 -mcpu=cortex-m55+nomve+nodsp 編譯的 n6/gates/*.c 與 n6/fw/app/*.c 目的檔（{n_ins} 道指令）\n"
           f"Helium（MVE）與 DSP 打包 SIMD 指令：{len(hits)} 道\n" + "\n".join(hits[:20]) + "\n")
    (E2 / "disasm_check.txt").write_text(txt, encoding="utf-8")
    return dict(instructions=n_ins, simd_hits=len(hits))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="*", default=["ami", "vw300"])
    a = ap.parse_args(argv)
    cfg = load_config([str(ROOT / c) for c in CFGS])
    E2.mkdir(parents=True, exist_ok=True)
    B.build()
    sys.path.insert(0, str(ROOT / "scripts" / "n6"))
    from p4_gate_check import load_lib

    lib = load_lib("y8")
    clips_csv = pd.read_csv(OUT / "P5_clips.csv")
    sel = pd.read_csv(ROOT / cfg["paths"]["results_dir"] / "step2" / "selected_main.csv")
    sel = sel[(sel.ref == "det") & (sel.constraint == "cap30") & ((sel.target - 0.95).abs() < 1e-9)]
    kcfg = cfg["methods"]["kalman"]
    lkres, frames_all, res_info = [], [], None
    for ds in a.datasets:
        B.flash_clips(ds)
        tab = all_rows(cfg, ds)
        ref = np.load(OUT / "P5_reference" / f"{ds}.npz")
        cc = clips_csv[clips_csv.dataset == ds].sort_values("clip")
        for c in range(int(ref["n_clips"])):
            fold = int(cc.iloc[c].fold)
            col = f"cfg_f{fold}"
            s = sel[sel.dataset == ds].set_index("method")
            rc = tab.loc[int(ref[f"c{c}_C+D*_cfg"])]
            rs = tab.loc[int(s.loc["statues_T", col])]
            rk = tab.loc[int(s.loc["kalman", col])]
            T = int(len(ref[f"c{c}_ref_n"]))
            kprm = np.array([kcfg["meas_std_pos"], kcfg["meas_std_size"], kcfg["proc_std_pos"], kcfg["proc_std_size"], kcfg["proc_std_vel"],
                             kcfg["init_std_vel"], kcfg["assoc_iou"], float(rk.thr), int(rk.N), int(rk.Ne)], np.float64)
            nb = np.minimum(ref[f"c{c}_ref_n"], 4).astype(np.uint8)
            bx = np.zeros((T, 4, 4), np.float32)
            rp = ref[f"c{c}_ref_pad"]
            bx[:, : min(4, rp.shape[1])] = rp[:, :4]
            pl = kprm.tobytes() + nb.tobytes() + bytes((-T) % 4) + bx.tobytes()
            args = [c, 0, int(rc.band), int(rc.d), int(round(float(cfg["methods"]["census_gate"]["min_dist"]) * 1000)), int(rc.pix),
                    int(rs.pix), 30]
            res, data = B.run(2, args, pl, out_bytes=0x20000, tag=f"e2_{ds}_c{c}", timeout=3600)
            df, caps = parse(res, data)
            df.insert(0, "clip", c)
            df.insert(0, "dataset", ds)
            df["cpu_hz"] = res["cpu_hz"]
            df["census_band"], df["census_d"], df["d16_pix"], df["st_pix"], df["st_area_thr"] = int(rc.band), int(rc.d), int(rc.pix), int(rs.pix), int(rs.area)
            df["err"] = res["err"]
            df.to_csv(E2 / f"{ds}_c{c}.csv", index=False)
            frames_all.append(df)
            lkres += [dict(dataset=ds, **r) for r in lk_check(lib, ds, c, caps, 30)]
            res_info = res["info"]
            print(ds, c, "frames", len(df), "err", res["err"], "lk caps", len(caps), flush=True)
    pj = E2 / "lk_check.json"
    old = [r for r in json.loads(pj.read_text(encoding="utf-8"))] if pj.exists() else []
    lkres = [r for r in old if r["dataset"] not in a.datasets] + lkres
    pj.write_text(json.dumps(lkres, indent=1), encoding="utf-8")
    (E2 / "resident.json").write_text(json.dumps(resident(res_info), indent=1), encoding="utf-8")
    print(json.dumps(disasm_check()))
    print("lk bit-exact", sum(r["p1_bit_exact"] and r["status_equal"] and r["iters_equal"] for r in lkres), "/", len(lkres))


if __name__ == "__main__":
    main()
