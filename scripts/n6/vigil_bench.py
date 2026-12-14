"""VIGIL 閘門的板上量測（E2 的補充：VIGIL 對照方法、以及「硬體免費縮圖」情境的閘門成本）。

  python scripts/n6/vigil_bench.py all --model adapt_ami_f0_s42
    gen    int8 QDQ 閘門（results/esl_w16/vigil/models/<model>/backbone_int8.onnx）改成批次 1 → stedgeai generate
           （--name vigil、權重在 flash 0x77C00000、輸入 uint8 channel-last 由應用程式提供）→ cache/n6_build/gen_vigil/out
    flash  權重 blob 燒到 0x77C00000（和重播片段 0x70100000 起、偵測器權重 0x77D00000 都不重疊）
    build  n6/fw_vigil（純量閘門旗標同 n6/fw）
    run    目前燒在 flash 的資料集的每段片段逐幀量測 → results/n6/E2_vigil/<ds>_c<k>.csv
    report 板上和 PC 逐位元／數值比對、單位成本 → results/n6/E2_vigil.csv、E2_vigil.md
板上量的是閘門本身的成本（和閘門權重無關）；比對用的閘門由 --model 指定。
"""
from __future__ import annotations

import argparse
import json
import shutil
import struct
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import n6_bench  # noqa: E402
from n6_common import BUILD, CUBEPROG, OUT, ROOT, STEDGEAI, clip_frames, flash_meta  # noqa: E402

VDIR = ROOT / "results" / "esl_w16" / "vigil" / "models"
GEN = BUILD / "gen_vigil"
FWV = ROOT / "n6" / "fw_vigil"
ELF = BUILD / "fw_vigil" / "vbench.elf"
W_ADDR = 0x77C00000
DET_W_ADDR = 0x77D00000
NEURALART = "vigil_deploy@C:/n6_face/n6/fw/mpool/user_neuralart_vigil.json"
RES = OUT / "E2_vigil"
MODE_VIGIL = 7
PIX16, PIXST = 45, 10            # 和 E2 相同（p8_e2.py：d16_pix 45、st_pix 10）
REC = struct.Struct("<14If64b4x")
FIELDS = ["frame", "down_cyc", "down_ref", "pack_cyc", "sa_cyc", "npu_cyc", "head_cyc", "chain_ref", "d16cmp_cyc", "stpost_cyc",
          "st_area", "d16_cnt", "hash80", "rc", "z"]


def gen(model: str):
    import onnx

    src = VDIR / model / "backbone_int8.onnx"
    m = onnx.load(src)
    for vi in list(m.graph.input) + list(m.graph.output) + list(m.graph.value_info):
        d = vi.type.tensor_type.shape.dim
        if len(d) and d[0].dim_param:
            d[0].ClearField("dim_param")
            d[0].dim_value = 1
    onnx.checker.check_model(m)
    GEN.mkdir(parents=True, exist_ok=True)
    b1 = GEN / f"{model}_b1.onnx"
    onnx.save(m, b1)
    out, ws = GEN / "out", GEN / "ws"
    shutil.rmtree(out, ignore_errors=True)
    shutil.rmtree(ws, ignore_errors=True)
    cmd = [str(STEDGEAI), "generate", "-m", str(b1), "--target", "stm32n6", "--st-neural-art", NEURALART, "--c-api", "st-ai",
           "--inputs-ch-position", "chlast", "--input-data-type", "uint8", "--no-inputs-allocation", "--name", "vigil",
           "-o", str(out), "-w", str(ws)]
    p = subprocess.run(cmd, capture_output=True, text=True, errors="replace")
    (GEN / "generate.log").write_text(p.stdout + p.stderr, encoding="utf-8")
    if p.returncode != 0:
        raise SystemExit("stedgeai generate 失敗，見 cache/n6_build/gen_vigil/generate.log")
    rep = (out / "vigil_generate_report.txt").read_text(encoding="utf-8", errors="replace")
    RES.mkdir(parents=True, exist_ok=True)
    (RES / "vigil_generate_report.txt").write_text(rep, encoding="utf-8")
    (RES / "model.json").write_text(json.dumps(dict(model=model, onnx=str(src.relative_to(ROOT)).replace("\\", "/"),
                                                    generated=time.strftime("%Y-%m-%d %H:%M:%S")), indent=1), encoding="utf-8")
    raw = out / "vigil_atonbuf.xSPI2.raw"
    assert raw.stat().st_size < DET_W_ADDR - W_ADDR, "權重超過 1 MB"
    print(f"gen ok: weights {raw.stat().st_size} B", flush=True)


def flash():
    raw = GEN / "vigil_weights.bin"                              # CubeProgrammer 只認 .bin 等副檔名
    shutil.copyfile(GEN / "out" / "vigil_atonbuf.xSPI2.raw", raw)
    clips_end = 0x70100000 + max(flash_meta(ds)["bytes"] for ds in ("ami", "vw300"))
    assert clips_end <= W_ADDR and W_ADDR + raw.stat().st_size <= DET_W_ADDR
    subprocess.run([str(CUBEPROG), "-q", "-c", "port=SWD", "mode=powerdown", "freq=2000", "ap=1"], capture_output=True)
    cmd = [str(CUBEPROG), "-c", "port=SWD", "mode=HOTPLUG", "ap=1", "--extload", str(n6_bench.STLDR), "--download", str(raw),
           hex(W_ADDR), "--verify"]
    p = subprocess.run(cmd, capture_output=True, text=True, errors="replace")
    (GEN / "flash.log").write_text(p.stdout + p.stderr, encoding="utf-8")
    if p.returncode != 0 or "Download verified successfully" not in p.stdout:
        raise SystemExit("權重燒錄失敗，見 cache/n6_build/gen_vigil/flash.log")
    print("flash ok", flush=True)


def build():
    p = subprocess.run([str(n6_bench.MAKE), "-j16"], cwd=FWV, capture_output=True, text=True)
    (BUILD / "fw_vigil_build.log").write_text(p.stdout + p.stderr, encoding="utf-8")
    if p.returncode != 0:
        raise SystemExit("韌體編譯失敗，見 cache/n6_build/fw_vigil_build.log")
    print("build ok", flush=True)


def run(model: str):
    import pandas as pd

    ds = n6_bench.current_ds()
    hd = np.load(VDIR / model / "head.npz")
    payload = np.asarray(hd["w"], np.float32).tobytes() + struct.pack("<f", float(hd["b"]))
    n6_bench.ELF = ELF
    RES.mkdir(parents=True, exist_ok=True)
    for c, cl in enumerate(flash_meta(ds)["clips"]):
        res, blob = n6_bench.run(MODE_VIGIL, [c, 0, PIX16, PIXST], payload, out_bytes=0x8000, tag=f"vigil_{ds}_c{c}")
        assert res["rec_bytes"] == REC.size, res
        rows, qs = [], []
        for i in range(res["n_rec"]):
            u = REC.unpack_from(blob, i * REC.size)
            rows.append(dict(zip(FIELDS, u[:15])))
            qs.append(u[15:])
        d = pd.DataFrame(rows)
        d["cpu_hz"] = res["cpu_hz"]
        d["out_zp"] = struct.unpack("<i", struct.pack("<I", res["info"][1]))[0]
        d["out_scale"] = struct.unpack("<f", struct.pack("<I", res["info"][2]))[0]
        d.to_csv(RES / f"{ds}_c{c}.csv", index=False)
        np.save(RES / f"{ds}_c{c}_q.npy", np.array(qs, np.int8))
        print(f"run {ds} c{c}: {len(d)} frames, npu {d.npu_cyc.mean() / res['cpu_hz'] * 1e6:.1f} us, wall {res['wall_s']} s", flush=True)


def fnv1a(b: bytes) -> int:
    h = 2166136261
    for x in b:
        h = ((h ^ x) * 16777619) & 0xFFFFFFFF
    return h


def report(model: str):
    import onnxruntime as ort
    import pandas as pd

    sys.path.insert(0, str(ROOT))
    from gate_sim.esl.vigil import block4, gate_inputs

    hd = np.load(VDIR / model / "head.npz")
    sess = ort.InferenceSession(str(VDIR / model / "backbone_int8.onnx"), providers=["CPUExecutionProvider"])
    items, checks = [], []
    for f in sorted(RES.glob("*_c*.csv")):
        ds, c = f.stem.split("_c")
        c = int(c)
        d = pd.read_csv(f)
        q = np.load(RES / f"{ds}_c{c}_q.npy")
        lb = clip_frames(ds, c, range(len(d)))
        small = np.stack([block4(x) for x in lb])
        h_pc = np.array([fnv1a(s.tobytes()) for s in small], np.uint64)
        x = gate_inputs(small, 0, len(small))
        feat = sess.run(None, {"x": x})[0].astype(np.float64)
        z_pc = feat @ np.asarray(hd["w"], np.float64) + float(hd["b"])
        sc, zp = float(d.out_scale.iloc[0]), int(d.out_zp.iloc[0])
        q_pc = np.clip(np.round(feat / sc) + zp, -128, 127).astype(np.int64)
        meta = flash_meta(ds)["clips"][c]
        rgb80 = np.load(ROOT / "cache" / "yolov8n_face_320" / ds / meta["video"] / "rgb80.npy", mmap_mode="r")
        cache_same = bool(np.array_equal(np.asarray(rgb80[meta["start"]: meta["start"] + len(d)]), small))
        dq = np.abs(q.astype(np.int64) - q_pc)
        checks.append(dict(dataset=ds, clip=c, video=meta["video"], start=meta["start"], frames=len(d),
                           hash80_equal=int((d.hash80.to_numpy(np.uint64) == h_pc).sum()), rgb80_cache_equal=cache_same,
                           q_equal_frac=float((dq == 0).mean()), q_maxdiff=int(dq.max()), z_maxdiff=float(np.abs(d.z - z_pc).max()),
                           z_meandiff=float(np.abs(d.z - z_pc).mean()), z_std=float(np.std(z_pc)), npu_rc_done=int((d.rc == 0x12).sum())))
        hz = float(d.cpu_hz.iloc[0])
        for col, name, ref in (("down_cyc", "VIGIL 縮圖 320→80（CPU，4×4 整數平均）", "down_ref"),
                               ("pack_cyc", "VIGIL 組 NPU 輸入 80×80×6（目前幀＋差）", None),
                               ("sa_cyc", "VIGIL NPU 前快取同步", None),
                               ("npu_cyc", "VIGIL NPU 推論（卷積段＋池化）", None),
                               ("head_cyc", "VIGIL 線性層（反量化＋64 維內積）", None),
                               ("d16cmp_cyc", "16×16 差分只比對（縮圖已在記憶體）", None),
                               ("stpost_cyc", "Statues 縮圖之後（相減＋4 連通，不提早結束）", None)):
            us = d[col] / hz * 1e6
            items.append(dict(dataset=ds, clip=c, item=name, col=col, n=len(d), mean_us=float(us.mean()), p95_us=float(us.quantile(0.95)),
                              max_us=float(us.max()), read_B_measured=float(d[ref].mean() * 32) if ref else np.nan))
    I = pd.DataFrame(items)
    S = I.groupby(["dataset", "item", "col"], sort=False).apply(
        lambda g: pd.Series(dict(n=int(g.n.sum()), mean_us=float((g.mean_us * g.n).sum() / g.n.sum()), p95_us=float(g.p95_us.max()),
                                 max_us=float(g.max_us.max()), read_B_measured=float((g.read_B_measured * g.n).sum() / g.n.sum())))).reset_index()
    tot = S[S.col.isin(["down_cyc", "pack_cyc", "sa_cyc", "npu_cyc", "head_cyc"])].groupby("dataset").mean_us.sum()
    free = S[S.col.isin(["pack_cyc", "sa_cyc", "npu_cyc", "head_cyc"])].groupby("dataset").mean_us.sum()
    S.to_csv(OUT / "E2_vigil.csv", index=False)
    C = pd.DataFrame(checks)
    C.to_csv(RES / "checks.csv", index=False)
    # 反組譯檢查：韌體裡用純量旗標編譯的閘門與 app 目的檔不能有 Helium（MVE）／DSP 打包 SIMD 指令（和 n6/host/build.sh 同一組樣式）
    import re
    dis = (BUILD / "fw_vigil" / "gates_fw.dis").read_text(encoding="utf-8", errors="replace").splitlines()
    pat = re.compile(r"\bq[0-7]\b|vctp|vldr[bhw]\.|vstr[bhw]\.|\.i8\b|\.s8\b|\.u8\b|\bsadd8|\buadd8|\bssub8|\busub8|\busad8|\busada8|"
                     r"\bsadd16|\buadd16|\bssub16|\busub16|\bsmlad|\bsmuad|\bqadd8|\bqsub8|\bsel\b|\bsxtb16|\buxtb16|\bpkhbt|\bpkhtb")
    ins = [x for x in dis if re.match(r"^\s+[0-9a-f]+:\t", x)]
    simd = [x for x in ins if pat.search(x.split("\t", 2)[-1])]
    (RES / "disasm_check.txt").write_text(f"n6/gates/{{diff16,statues,vigil_gate}}.c 與 n6/fw_vigil/app/*.c（-O2 -mcpu=cortex-m55+nomve+nodsp）："
                                          f"{len(ins)} 道指令，Helium／DSP 打包 SIMD 指令 {len(simd)} 道\n" + "\n".join(simd[:20]) + "\n", encoding="utf-8")
    rep = (RES / "vigil_generate_report.txt").read_text(encoding="utf-8", errors="replace")
    L = ["# E2 補充：VIGIL 閘門的板上成本（STM32N6570-DK，CPU 800 MHz、NPU 1 GHz）", "",
         f"由 `python scripts/n6/vigil_bench.py all --model {model}` 產生。閘門 = `{model}`（stedgeai 4.1，int8，"
         "`cache/n6_build/gen_vigil/out`）；CPU 部分 `n6/gates/vigil_gate.c`（純量，`-O2 -mcpu=cortex-m55+nomve+nodsp`），"
         "量測程式 `n6/fw_vigil/app/vbench.c`。每幀從冷快取開始，縮圖 → 組輸入 → 快取同步 → NPU → 線性層一條龍。", "",
         "## 單位成本（每幀，µs）", "",
         "| 資料集 | 項目 | 幀數 | 平均 | P95 | 最大 | 實際讀取（L1 refill × 32 B） |", "|---|---|---|---|---|---|---|"]
    for r in S.itertuples():
        L.append(f"| {r.dataset} | {r.item} | {r.n} | {r.mean_us:.2f} | {r.p95_us:.2f} | {r.max_us:.2f} | "
                 f"{'' if not np.isfinite(r.read_B_measured) else f'{r.read_B_measured:,.0f} B'} |")
    L += ["", "VIGIL 每幀閘門合計（縮圖＋組輸入＋同步＋NPU＋線性層）：" + "；".join(f"{k} {v:.1f} µs" for k, v in tot.items()) +
          "；「硬體免費縮圖」情境（去掉縮圖）：" + "；".join(f"{k} {v:.1f} µs" for k, v in free.items()) + "。", "",
          "## 板上和 PC 比對", "",
          "| 資料集 | 片段 | 影片＠起始幀 | 幀數 | 80×80 縮圖雜湊相同 | 和 PC rgb80 快取相同 | NPU 輸出 int8 相同比例 | 最大差（int8 單位） | z 最大差 | z 平均差 | z 標準差（PC） |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in C.itertuples():
        L.append(f"| {r.dataset} | {r.clip} | {r.video}@{r.start} | {r.frames} | {r.hash80_equal}/{r.frames} | {'是' if r.rgb80_cache_equal else '否'} | "
                 f"{100 * r.q_equal_frac:.1f}% | {r.q_maxdiff} | {r.z_maxdiff:.4f} | {r.z_meandiff:.4f} | {r.z_std:.3f} |")
    L += ["", "PC 端 = onnxruntime 跑同一個 int8 QDQ 模型（`backbone_int8.onnx`），輸出再量化成板上的 int8 刻度比較。", "",
          "反組譯檢查（`results/n6/E2_vigil/disasm_check.txt`）：" + (RES / "disasm_check.txt").read_text(encoding="utf-8").splitlines()[0], "",
          "## 編譯報告摘要", "", "```"] + [x for x in rep.splitlines() if any(k in x for k in ("Total", "epochs", "octoFlash", "npuRAM", "Input [0]"))] + ["```", ""]
    (OUT / "E2_vigil.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L[:30]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["gen", "flash", "build", "run", "report", "all"])
    ap.add_argument("--model", default="adapt_ami_f0_s42")
    a = ap.parse_args()
    if a.cmd in ("gen", "all"):
        gen(a.model)
    if a.cmd in ("flash", "all"):
        flash()
    if a.cmd in ("build", "all"):
        build()
    if a.cmd in ("run", "all"):
        run(a.model)
    if a.cmd in ("report", "all"):
        report(a.model)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
