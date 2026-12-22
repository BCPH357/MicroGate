"""P10 A5 排程檔格式（scripts/n6/p10_boot.py 產生，n6/fw/app/boot_img.h／sched.c 讀）。"""
import struct
import sys
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "n6"))
import p10_boot as PB  # noqa: E402


def test_sched_image_layout_matches_c_structs():
    img, desc = PB.sched_image("check", 10)
    magic, n, crc, total = struct.unpack_from("<4I", img, 0)
    assert magic == PB.SCHED_MAGIC and n == len(desc) == 4 and total == len(img)
    assert total == 16 + n * 144                      # sched_hdr_t 16 B、sched_ent_t 144 B，check 沒有 payload
    assert zlib.crc32(img[16:]) & 0xFFFFFFFF == crc  # 和 boot_crc32 同一個 CRC-32
    for i, d in enumerate(desc):
        f = struct.unpack_from("<4I4I28i", img, 16 + i * 144)
        eid, pl_off, cmd_magic, mode, n_args, pl_bytes = f[0], f[1], f[4], f[5], f[6], f[7]
        assert eid == d["id"] and cmd_magic == PB.B.CMD_MAGIC and mode == PB.MODE_PWRHOLD and pl_off == 0 and pl_bytes == 0
        assert list(f[8:8 + n_args]) == d["args"]
    assert [d["args"][1] for d in desc] == [30, 10, 10, 10]   # 第一段（碼 7）是 3 倍


def test_payload_offsets(monkeypatch):
    ents = [(1, (PB.MODE_E4, [0, 1], b"\x01" * 48), "a"), (2, (PB.MODE_PWRHOLD, [0, 5, 0, 0], b""), "b"),
            (3, (PB.MODE_E4, [0, 2], b"\x02" * 50), "c")]
    monkeypatch.setattr(PB, "preset", lambda name, sec: ents)
    img, _ = PB.sched_image("x", 1)
    base = 16 + 3 * 144
    off1 = struct.unpack_from("<I", img, 16 + 4)[0]
    off3 = struct.unpack_from("<I", img, 16 + 2 * 144 + 4)[0]
    assert off1 == base and img[off1:off1 + 48] == b"\x01" * 48
    assert off3 == base + 48 and img[off3:off3 + 50] == b"\x02" * 50
    assert struct.unpack_from("<I", img, 16 + 144 + 4)[0] == 0


def test_identical_payloads_are_stored_once(monkeypatch):
    pl = b"\x07" * 40
    ents = [(1, (PB.MODE_GATELOOP, [1, 5, 0], pl), "a"), (2, (PB.MODE_GATELOOP, [3, 5, 0], b""), "b"),
            (3, (PB.MODE_GATELOOP, [5, 5, 0], pl), "c")]
    monkeypatch.setattr(PB, "preset", lambda name, sec: ents)
    img, _ = PB.sched_image("x", 1)
    base = 16 + 3 * 144
    off1 = struct.unpack_from("<I", img, 16 + 4)[0]
    off3 = struct.unpack_from("<I", img, 16 + 2 * 144 + 4)[0]
    assert off1 == off3 == base and len(img) == base + len(pl)
    assert struct.unpack_from("<I", img, 16 + 2 * 144 + 4 * 7)[0] == len(pl)   # 第 3 段的 payload_bytes 還是 40


def test_gateloop_args_match_gl_c():
    p = dict(clip=2, K=32, band=10, d=8, min_dist_milli=10000, d16_pix=45, st_pix=45, rekey=30, payload=b"\x01" * 8)
    mode, args, pl = PB.gateloop(6, 300, p)
    assert mode == 13 and args[:5] == [6, 300, 2, 20000, 20000] and args[5:12] == [32, 10, 8, 10000, 45, 45, 30] and pl == p["payload"]
    assert PB.gateloop(3, 300, p)[2] == b""          # 16×16 差分不需要框
