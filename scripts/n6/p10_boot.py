"""P10 A5：從 flash 開機（2026-12-22）。量測時拔掉 ST-LINK，韌體自己從外部 NOR flash 開機、照排程跑。

flash 配置與表頭格式見 n6/fw/app/boot_img.h：
  0x70000000 FSBL（n6/fw/boot，加 ST 簽章標頭）→ 0x70040000 量測韌體映像 → 0x700F0000 量測排程。

用法（.venv/Scripts/python.exe scripts/n6/p10_boot.py …）：
  build                    編譯量測韌體＋FSBL，簽 FSBL，做映像和排程檔（cache/n6_build/boot/）
  flash [--sched check]    燒 FSBL、映像、排程到 flash（要接 ST-LINK、板子通電；開機開關不用動）
  flash-sched --sched X    只重燒排程（換量測內容時用）
  devtest                  除錯器模式：gdb 載入量測韌體，直接下 MODE_SCHED（先驗證排程跑得動）
  ramtest                  除錯器模式：gdb 載入 FSBL 到 0x34180400 執行（FSBL → 複製映像 → 跳過去 → 跑排程）；
                           驗證除了開機 ROM 讀簽章標頭以外的整條路
  readlog                  板子跑完排程後接上 ST-LINK，用 CubeProgrammer 熱插拔讀回每段的結果表頭（不重置）

排程（--sched）：
  check  ：碼 7 閒置（3 × --sec）→ 碼 0 閒置 → 偵測器連續 → 每幀都跑（片段 0），後三段各 --sec 秒（預設 60）
  e57_<ds>：正式 E5–E7（計畫書 4.6.2–4.6.3）：暖機 10 分（每幀都跑）→ 底線 5 分 → 3 輪 × 9 個模式（fixed 1/1、1/2、1/3、1/5、1/10、1/30、
           census A、frame_diff＋逾時、orb_ncc；隨機順序，每個模式 = 3 段片段各重播 16 次 ≈ 5.2 分）→ 每輪後底線 5 分
  e57test_<ds>：功能測試（每個模式每段片段 1 次、底線 10 s）；ds = vw300 或 ami，要和 flash 裡的片段相同
  gl_<ds>：閘門長迴圈（計畫書 4.6.4）：3 輪 × 7 個迴圈（冷快取準備、census 比對、census 取點、16×16 差分、Statues、kalman、
           orb_ncc 追蹤幀；隨機順序，每個 5 分），第 r 輪用片段 r−1；閘門 20 ms 和 WFI 20 ms 交錯（n6/fw/app/gl.c）
  gltest_<ds>：功能測試（每個迴圈 10 s、片段 0）
"""
from __future__ import annotations

import argparse
import json
import struct
import subprocess
import sys
import time
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import n6_bench as B  # noqa: E402
from n6_common import BUILD, CUBEPROG, ROOT  # noqa: E402

SIGN = CUBEPROG.parent / "STM32_SigningTool_CLI.exe"
OUT = BUILD / "boot"
FSBL_ELF = BUILD / "fsbl" / "fsbl.elf"
FSBL_BIN = BUILD / "fsbl" / "fsbl.bin"
APP_BIN = BUILD / "fw" / "bench.bin"

FSBL_FLASH, APP_FLASH, SCHED_FLASH = 0x70000000, 0x70040000, 0x700F0000
APP_LOAD = 0x34000000
APP_MAX = SCHED_FLASH - APP_FLASH - 32
APP_MAGIC, SCHED_MAGIC = 0x5041364E, 0x4353364E
SCHED_MAX, SCHED_AREA, SCHED_LOG_OFF = 128, 0x10000, 0xC000
IN_ADDR = 0x34150000
MODE_E4, MODE_PWRHOLD, MODE_SCHED, MODE_GATELOOP = 4, 11, 12, 13


def build() -> dict:
    p = subprocess.run([str(B.MAKE), "-j16", "all", "fsbl", "appbin"], cwd=B.FW, capture_output=True, text=True, errors="replace")
    (BUILD / "fw_build.log").write_text(p.stdout + p.stderr, encoding="utf-8")
    if p.returncode != 0:
        raise SystemExit("編譯失敗，見 cache/n6_build/fw_build.log")
    OUT.mkdir(parents=True, exist_ok=True)
    signed = OUT / "fsbl-trusted.bin"
    if signed.exists():
        signed.chmod(0o644)   # 簽章工具產生的檔案是唯讀
        signed.unlink()
    s = subprocess.run([str(SIGN), "-bin", str(FSBL_BIN), "-nk", "-of", "0x80000000", "-t", "fsbl", "-o", str(signed), "-hv", "2.3",
                        "-align", "-s"], capture_output=True, text=True, errors="replace")
    (OUT / "sign.log").write_text(s.stdout + s.stderr, encoding="utf-8")
    if not signed.exists():
        raise SystemExit(f"FSBL 簽章失敗，見 {OUT / 'sign.log'}")
    body = APP_BIN.read_bytes()
    assert 0 < len(body) <= APP_MAX, len(body)
    hdr = struct.pack("<8I", APP_MAGIC, APP_LOAD, len(body), zlib.crc32(body) & 0xFFFFFFFF, int(time.time()), 0, 0, 0)
    (OUT / "app_img.bin").write_bytes(hdr + body)
    info = dict(fsbl_bytes=signed.stat().st_size, app_bytes=len(body), app_crc32=f"{zlib.crc32(body) & 0xFFFFFFFF:#010x}")
    print(json.dumps(info))
    return info


def hold(kind: int, sec: int, code: int = 0, clip: int = 0) -> tuple[int, list[int], bytes]:
    return MODE_PWRHOLD, [kind, sec, code, clip], b""


E4_POWER = 3                      # E4 args[5]：bit0 P10 路徑、bit1 功率量測（每幀紀錄不累積）
FIXED_N_CFG = {1: 0, 2: 1, 3: 2, 5: 4, 10: 7, 30: 12}   # fixed 掃呼叫比例：N → cfg_id（1/1 = every_frame cfg 0；其他是 fixed_skip）
E57_METHODS = ["census_A", "frame_diff_T", "orb_ncc"]   # 每幀都跑 = fixed 1/1，不另外量（2026-12-22）


def e57_modes(ds: str) -> tuple[list[dict], dict]:
    """E5–E7 的 9 個模式 × 每段片段的 E4 命令（payload 和 P9／A4 的 E4 完全相同的組法）。"""
    import numpy as np
    import p9_e4 as P9
    from n6_common import OUT as NOUT, flash_meta
    sys.path.insert(0, str(ROOT))
    from gate_sim.config import load_config
    from gate_sim.esl.events import all_rows
    cfg = load_config([str(ROOT / c) for c in P9.CFGS])
    tab = all_rows(cfg, ds)
    ref = dict(np.load(NOUT / "P5_reference" / f"{ds}.npz"))
    pa = NOUT / "P5_reference" / f"{ds}_census_A.npz"
    if pa.exists():
        with np.load(pa) as z:
            ref.update({k: v for k, v in z.items() if k != "n_clips"})
    clips = flash_meta(ds)["clips"]
    modes = []
    for n, cid in FIXED_N_CFG.items():
        modes.append(dict(mode=f"fixed_{n}", per_clip={c: dict(cfg_id=cid) for c in range(len(clips))}))
    for m in E57_METHODS:
        modes.append(dict(mode=m, per_clip={c: dict(cfg_id=int(ref[f"c{c}_{m}_cfg"])) for c in range(len(clips))}))
    for md in modes:
        for c, d in md["per_clip"].items():
            T = int(clips[c]["n_frames"])
            if md["mode"] == "orb_ncc":
                d["kind"] = 9
                d["payload"] = bytes(48) + ref[f"c{c}_orb_ncc_called"].astype(np.uint8).tobytes() + \
                    ref[f"c{c}_orb_ncc_reason"].astype(np.uint8).tobytes()
                d["expected_calls_pc"] = int(ref[f"c{c}_orb_ncc_called"].sum())
            else:
                pb, pc = P9.policy_bytes(cfg, tab, d["cfg_id"])
                d["kind"], d["payload"] = int(pc.kind), pb
                if md["mode"].startswith("fixed_"):
                    n = int(md["mode"].split("_")[1])
                    d["expected_calls_pc"] = len(range(0, T, n))
                else:
                    d["expected_calls_pc"] = int(ref[f"c{c}_{md['mode']}_called"].sum())
            d["T"], d["fps_milli"] = T, int(round(float(clips[c]["fps"]) * 1000))
    return modes, dict(n_clips=len(clips), clips=[dict(name=c["name"], n_frames=int(c["n_frames"]), fps_milli=int(round(float(c["fps"]) * 1000))) for c in clips])


def e57_preset(ds: str, nrep: int, rounds: int, warmup_s: int, base_s: int, seed: int) -> list:
    """正式量測（計畫書 4.6.2–4.6.3）：暖機（每幀都跑）→ 底線 → [第 r 輪：9 個模式隨機順序，每個模式 = 每段片段重播 nrep 次] → 底線 …
    底線 = MODE_PWRHOLD 類型 3（照幀率 DMA 搬影格、不處理），片段 0。順序用固定 seed 打亂，寫進排程的 json。"""
    import random
    modes, info = e57_modes(ds)
    rng = random.Random(seed)
    ents, eid = [], 1
    def add(cmd, note, meta):
        nonlocal eid
        ents.append((eid, cmd, note, meta))
        eid += 1
    if warmup_s:
        add(hold(2, warmup_s, 0, 0), f"暖機：每幀都跑 {warmup_s} s（不進分析）", dict(role="warmup"))
    add(hold(3, base_s, 0, 0), f"E5 底線 {base_s} s", dict(role="baseline", round=0))
    for r in range(1, rounds + 1):
        order = list(range(len(modes)))
        rng.shuffle(order)
        for mi in order:
            md = modes[mi]
            for c in range(info["n_clips"]):
                d = md["per_clip"][c]
                add((4, [c, d["kind"], nrep, 1, 0, E4_POWER], d["payload"]), f"第 {r} 輪 {md['mode']} 片段 {c}（重播 {nrep} 次）",
                    dict(role="mode", round=r, method=md["mode"], clip=c, cfg_id=d["cfg_id"], kind=d["kind"], nrep=nrep, T=d["T"],
                         fps_milli=d["fps_milli"], expected_calls_pc_per_rep=d["expected_calls_pc"]))
        add(hold(3, base_s, 0, 0), f"E5 底線 {base_s} s", dict(role="baseline", round=r))
    return ents, dict(ds=ds, nrep=nrep, rounds=rounds, warmup_s=warmup_s, base_s=base_s, seed=seed, **info)


GL_GATES = {0: "cold_prep", 1: "census_ver", 2: "census_sel", 3: "diff16", 4: "statues", 5: "kalman", 6: "orb_track"}
GL_NEED_PAYLOAD = {1, 2, 5, 6}


def gl_clip_params(ds: str) -> list[dict]:
    """每段片段的閘門參數與 payload，和 E2（scripts/n6/p8_e2.py）同一套：census 用 census A 的設定（K、band、d），
    16×16 差分 pix 用 C+D* 的設定（E2 也是），Statues pix 和 kalman 參數用該片段所在留出折的 selected_main（F1 0.95、cap30）。"""
    import numpy as np
    import pandas as pd
    import p9_e4 as P9
    from n6_common import OUT as NOUT
    sys.path.insert(0, str(ROOT))
    from gate_sim.config import load_config
    from gate_sim.esl.events import all_rows
    cfg = load_config([str(ROOT / c) for c in P9.CFGS])
    tab = all_rows(cfg, ds)
    ref = dict(np.load(NOUT / "P5_reference" / f"{ds}.npz"))
    with np.load(NOUT / "P5_reference" / f"{ds}_census_A.npz") as z:
        ref.update({k: v for k, v in z.items() if k != "n_clips"})
    clips_csv = pd.read_csv(NOUT / "P5_clips.csv")
    cc = clips_csv[clips_csv.dataset == ds].sort_values("clip")
    sel = pd.read_csv(ROOT / cfg["paths"]["results_dir"] / "step2" / "selected_main.csv")
    sel = sel[(sel.ref == "det") & (sel.constraint == "cap30") & ((sel.target - 0.95).abs() < 1e-9) & (sel.dataset == ds)]
    s = sel.set_index("method")
    kc = cfg["methods"]["kalman"]
    md = int(round(float(cfg["methods"]["census_gate"]["min_dist"]) * 1000))
    out = []
    for c in range(int(ref["n_clips"])):
        col = f"cfg_f{int(cc.iloc[c].fold)}"
        ra = tab.loc[int(ref[f"c{c}_census_A_cfg"])]
        rc = tab.loc[int(ref[f"c{c}_C+D*_cfg"])]
        rs = tab.loc[int(s.loc["statues_T", col])]
        rk = tab.loc[int(s.loc["kalman", col])]
        T = int(len(ref[f"c{c}_ref_n"]))
        kprm = np.array([kc["meas_std_pos"], kc["meas_std_size"], kc["proc_std_pos"], kc["proc_std_size"], kc["proc_std_vel"],
                         kc["init_std_vel"], kc["assoc_iou"], float(rk.thr), int(rk.N), int(rk.Ne)], np.float64)
        nb = np.minimum(ref[f"c{c}_ref_n"], 4).astype(np.uint8)
        bx = np.zeros((T, 4, 4), np.float32)
        rp = ref[f"c{c}_ref_pad"]
        bx[:, : min(4, rp.shape[1])] = rp[:, :4]
        out.append(dict(clip=c, T=T, K=int(ra.K), band=int(ra.band), d=int(ra.d), min_dist_milli=md, d16_pix=int(rc.pix),
                        st_pix=int(rs.pix), rekey=30, payload=kprm.tobytes() + nb.tobytes() + bytes((-T) % 4) + bx.tobytes()))
    return out


def gateloop(gate: int, sec: int, p: dict, burst_us: int = 20000, idle_us: int = 20000) -> tuple[int, list[int], bytes]:
    args = [gate, sec, p["clip"], burst_us, idle_us, p["K"], p["band"], p["d"], p["min_dist_milli"], p["d16_pix"], p["st_pix"], p["rekey"], 0]
    return MODE_GATELOOP, args, (p["payload"] if gate in GL_NEED_PAYLOAD else b"")


def gl_preset(ds: str, sec: int, rounds: int, gates: list[int], seed: int, clip_fixed: int | None = None) -> list:
    """閘門長迴圈（計畫書 4.6.4）：第 r 輪 = gates 隨機順序，片段 r−1（clip_fixed 給定時固定用那段）。"""
    import random
    prm = gl_clip_params(ds)
    rng = random.Random(seed)
    ents, eid = [], 1
    for r in range(1, rounds + 1):
        order = list(gates)
        rng.shuffle(order)
        c = clip_fixed if clip_fixed is not None else (r - 1) % len(prm)
        p = prm[c]
        for g in order:
            cmd = gateloop(g, sec, p)
            ents.append((eid, cmd, f"第 {r} 輪 閘門長迴圈 {GL_GATES[g]} 片段 {c}（{sec} s）",
                         dict(role="gateloop", round=r, gate=GL_GATES[g], gate_id=g, clip=c, sec=sec, burst_us=cmd[1][3], idle_us=cmd[1][4],
                              K=p["K"], band=p["band"], d=p["d"], d16_pix=p["d16_pix"], st_pix=p["st_pix"], T=p["T"])))
            eid += 1
    return ents


def preset(name: str, sec: int) -> list:
    """（id, (mode, args, payload), 說明[, meta]）"""
    if name.startswith("e57_") or name.startswith("e57test_"):
        ds = name.split("_", 1)[1]
        if name.startswith("e57test_"):    # 功能測試：每個模式每段片段只重播 1 次，沒有暖機，底線 10 s
            return e57_preset(ds, nrep=1, rounds=1, warmup_s=0, base_s=10, seed=1)[0]
        return e57_preset(ds, nrep=16, rounds=3, warmup_s=600, base_s=300, seed=20261222)[0]
    if name.startswith("gl_"):
        return gl_preset(name[3:], 300, 3, list(GL_GATES), seed=20261222)
    if name.startswith("gltest_"):
        return gl_preset(name[7:], 10, 1, list(GL_GATES), seed=1, clip_fixed=0)
    if name == "check":
        return [(1, hold(0, 3 * sec, 7), "碼 7 閒置（量標記線電壓、200 mV 檔量分流、量 5 V 軌；時間是其他段的 3 倍）"),
                (2, hold(0, sec, 0), "碼 0 閒置（WFI，不搬影格）"),
                (3, hold(1, sec), "偵測器連續（量程檢查）"),
                (4, hold(2, sec, 0, 0), "每幀都跑（片段 0，DMA＋偵測器）")]
    raise SystemExit(f"沒有這個排程：{name}")


def sched_image(name: str, sec: int) -> tuple[bytes, list[dict]]:
    ents = preset(name, sec)
    assert 0 < len(ents) <= SCHED_MAX
    n = len(ents)
    off = 16 + n * 144
    blob_ent, blob_pl, desc = b"", b"", []
    seen: dict[bytes, int] = {}            # 相同的 payload 只存一份，各段指到同一個位置（sched.c 照 payload_off 讀）
    for e in ents:
        eid, (mode, args, payload), note = e[0], e[1], e[2]
        meta = e[3] if len(e) > 3 else {}
        assert 1 <= eid <= 253
        a = list(args) + [0] * (28 - len(args))
        if payload and payload not in seen:
            seen[payload] = off + len(blob_pl)
            blob_pl += payload
        pl_off = seen[payload] if payload else 0
        blob_ent += struct.pack("<4I4I28i", eid, pl_off, 0, 0, B.CMD_MAGIC, mode, len(args), len(payload), *a)
        desc.append(dict(id=eid, mode=mode, args=list(args), payload_bytes=len(payload), note=note, **meta))
    body = blob_ent + blob_pl
    total = 16 + len(body)
    assert total <= SCHED_AREA
    return struct.pack("<4I", SCHED_MAGIC, n, zlib.crc32(body) & 0xFFFFFFFF, total) + body, desc


def write_sched(name: str, sec: int) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    img, desc = sched_image(name, sec)
    path = OUT / f"sched_{name}.bin"
    path.write_bytes(img)
    (OUT / f"sched_{name}.json").write_text(json.dumps(dict(name=name, sec=sec, entries=desc), indent=1, ensure_ascii=False),
                                            encoding="utf-8")
    return path


def cube_download(path: Path, addr: int, tag: str) -> None:
    B.LOG.mkdir(parents=True, exist_ok=True)
    subprocess.run([str(CUBEPROG), "-q", "-c", "port=SWD", "mode=powerdown", "freq=2000", "ap=1"], capture_output=True)
    cmd = [str(CUBEPROG), "-c", "port=SWD", "mode=HOTPLUG", "ap=1", "--extload", str(B.STLDR), "--download", str(path), hex(addr),
           "--verify"]
    p = subprocess.run(cmd, capture_output=True, text=True, errors="replace")
    log = B.LOG / f"boot_flash_{tag}.log"
    log.write_text(p.stdout + p.stderr, encoding="utf-8")
    if p.returncode != 0 or "Download verified successfully" not in p.stdout:
        raise SystemExit(f"燒錄 {path.name} 到 {addr:#x} 失敗，見 {log}")
    print(f"已燒 {path.name}（{path.stat().st_size} B）→ {addr:#x}")


def flash(name: str, sec: int, only_sched: bool = False) -> None:
    sp = write_sched(name, sec)
    if not only_sched:
        cube_download(OUT / "fsbl-trusted.bin", FSBL_FLASH, "fsbl")
        cube_download(OUT / "app_img.bin", APP_FLASH, "app")
    cube_download(sp, SCHED_FLASH, "sched")
    st = dict(fsbl=str(OUT / "fsbl-trusted.bin"), app=str(OUT / "app_img.bin"), sched=name, sec=sec, t=time.strftime("%Y-%m-%d %H:%M:%S"))
    (BUILD / "boot_state.json").write_text(json.dumps(st, ensure_ascii=False), encoding="utf-8")


def parse_log(raw: bytes, n: int) -> list[dict]:
    rows = []
    for i in range(n):
        h = struct.unpack_from("<8I24I", raw, i * 128)
        rows.append(dict(id=h[8 + 23], magic=f"{h[0]:#x}", mode=h[1], status=f"{h[2]:#x}", err=h[7], info=list(h[8:8 + 23])))
    return rows


def devtest() -> None:
    res, out = B.run(MODE_SCHED, [], out_bytes=0x10000, tag="p10_sched_dev", timeout=7200)
    print(json.dumps(dict(n=res["info"][0], n_ok=res["info"][1]), ensure_ascii=False))
    for r in parse_log(out, res["info"][0]):
        print(json.dumps(r, ensure_ascii=False))


def gdb_session(tag: str, lines: list[str], timeout: int) -> str:
    B.LOG.mkdir(parents=True, exist_ok=True)
    gs = subprocess.Popen([str(B.GDBSERVER), "-d", "--frequency", "2000", "--apid", "1", "-v", "--port-number", "61234", "-cp",
                           str(CUBEPROG.parent)], stdout=open(B.LOG / f"{tag}_gdbserver.log", "w"), stderr=subprocess.STDOUT)
    try:
        time.sleep(2.0)
        script = B.LOG / f"{tag}.gdb"
        script.write_text("\n".join(["set pagination off", "set confirm off", "target remote 127.0.0.1:61234"] + lines + ["quit"]) + "\n")
        p = subprocess.run([str(B.GDB), "-batch", f"--command={script.as_posix()}"], capture_output=True, text=True, timeout=timeout,
                           errors="replace")
        (B.LOG / f"{tag}_gdb.log").write_text(p.stdout + p.stderr, encoding="utf-8")
        return p.stdout + p.stderr
    finally:
        gs.terminate()
        try:
            gs.wait(10)
        except subprocess.TimeoutExpired:
            gs.kill()


def ramtest() -> None:
    """除錯器模式下跑 FSBL：powerdown 重置 → gdb 載入 fsbl.elf → 從 Reset_Handler 開始跑 → detach（板子自己繼續跑排程）。"""
    subprocess.run([str(CUBEPROG), "-q", "-c", "port=SWD", "mode=powerdown", "freq=2000", "ap=1"], capture_output=True)
    out = gdb_session("p10_ramtest", [f"file {FSBL_ELF.as_posix()}", "load", "set $pc = Reset_Handler", "detach"], timeout=120)
    print(out[-600:])
    print("FSBL 已在跑：ESP32 應該看到碼 6（FSBL）→ 0 → 每段的標記；跑完後用 readlog 讀結果")


def readlog() -> None:
    """板子跑完排程後接上 ST-LINK，用 CubeProgrammer 熱插拔模式讀命令區最後的結果表頭（不重置；gdbserver 連線會重置，紀錄會被清掉）。"""
    dump = B.LOG / "p10_sched_log.bin"
    if dump.exists():
        dump.unlink()
    p = subprocess.run([str(CUBEPROG), "-c", "port=SWD", "mode=HOTPLUG", "ap=1", "--upload", hex(IN_ADDR + SCHED_LOG_OFF),
                        hex(SCHED_MAX * 128), str(dump)], capture_output=True, text=True, errors="replace")
    (B.LOG / "p10_readlog.log").write_text(p.stdout + p.stderr, encoding="utf-8")
    if not dump.exists():
        raise SystemExit(f"讀不到結果，見 {B.LOG / 'p10_readlog.log'}")
    raw = dump.read_bytes()
    rows = [r for r in parse_log(raw, SCHED_MAX) if r["magic"] != "0x0"]
    if not rows:
        print("結果區是空的（板子被重置過，或排程還沒跑）")
    for r in rows:
        print(json.dumps(r, ensure_ascii=False))


def main(argv=None):
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "flash", "flash-sched", "devtest", "ramtest", "readlog"])
    ap.add_argument("--sched", default="check")
    ap.add_argument("--sec", type=int, default=60)
    a = ap.parse_args(argv)
    if a.cmd == "build":
        build()
        write_sched(a.sched, a.sec)
    elif a.cmd == "flash":
        flash(a.sched, a.sec)
    elif a.cmd == "flash-sched":
        flash(a.sched, a.sec, only_sched=True)
    elif a.cmd == "devtest":
        devtest()
    elif a.cmd == "ramtest":
        ramtest()
    elif a.cmd == "readlog":
        readlog()


if __name__ == "__main__":
    main()
