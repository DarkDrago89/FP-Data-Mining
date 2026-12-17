"""
make_dummy_pcaps.py — PCAP dummy untuk mencoba app (tab PCAP Analyzer)
=====================================================================
Bentuk tiap flow ditiru dari MEDIAN flow ACI-IoT-2023 per kelas (data latih): jumlah paket fwd/bwd,
panjang header TCP, TCP initial window, panjang payload, jeda antar-paket, dan port tujuan.
Dengan begitu engine *Production* (model ACI-IoT) ikut mengenalinya, bukan hanya engine *Demo*.

    python app/make_dummy_pcaps.py            # -> app/sample_pcaps/*.pcap

Catatan: Ping Sweep & OS Scan di ACI-IoT identik dengan Port Scan (1 SYN + 1 RST), jadi tidak dibuat.
"""

import random
import socket
import struct
import sys
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(APP_DIR.parent))
from src.pcap_analyzer import pack_frames_to_pcap  # noqa: E402

FIN, SYN, RST, PSH, ACK = 0x01, 0x02, 0x04, 0x08, 0x10
ETH = b"\xaa\xbb\xcc\xdd\xee\x01\xaa\xbb\xcc\xdd\xee\x02\x08\x00"
ATTACKER, VICTIM_NET = "10.10.0.66", "192.168.1."


def _ip(src, dst, proto, body, ttl=64):
    hdr = struct.pack("!BBHHHBBH4s4s", 0x45, 0, 20 + len(body), 1, 0, ttl, proto, 0,
                      socket.inet_aton(src), socket.inet_aton(dst))
    return ETH + hdr + body


def tcp(src, dst, sport, dport, flags, payload=b"", hdr_len=20, win=0, ttl=64):
    """Frame TCP dengan panjang header (opsi) & window yang bisa diatur — dua fitur teratas model."""
    opts = b"\x01" * (hdr_len - 20)
    seg = struct.pack("!HHIIBBHHH", sport, dport, 1, 1, (hdr_len // 4) << 4, flags, win, 0, 0) + opts
    return _ip(src, dst, 6, seg + payload, ttl)


def udp(src, dst, sport, dport, payload, ttl=64):
    return _ip(src, dst, 17, struct.pack("!HHHH", sport, dport, 8 + len(payload), 0) + payload, ttl)


def icmp_echo(src, dst):
    return _ip(src, dst, 1, struct.pack("!BBHHH", 8, 0, 0, 1, 1))


# ----------------------------------------------------------------------------- profil per kelas
def port_scan(t, rng):           # 1 SYN (hdr 24, win 1024 khas nmap) -> RST/ACK, jeda ~3,5 ms, port acak
    v, sp, dp = VICTIM_NET + "40", rng.randint(40000, 60000), rng.randint(1024, 65000)
    return [(t, tcp(ATTACKER, v, sp, dp, SYN, hdr_len=24, win=1024)),
            (t + 0.0035, tcp(v, ATTACKER, dp, sp, RST | ACK))]


def vuln_scan(t, rng):           # 1 SYN (hdr 40, win 64240) -> RST, jeda ~5 ms, ke beberapa port layanan
    # < 10 port berbeda per penyerang: heuristik "Port-Sweep" app tidak menimpa prediksi model
    v, sp, dp = VICTIM_NET + "30", rng.randint(40000, 60000), rng.choice([3827, 5000, 8000, 8081, 8443, 8888, 9000])
    return [(t, tcp(ATTACKER, v, sp, dp, SYN, hdr_len=40, win=64240)),
            (t + 0.0052, tcp(v, ATTACKER, dp, sp, RST | ACK))]


def syn_flood(t, rng):           # 3 SYN(+ACK, seperti di ACI) retransmisi (hdr 24, win 29200), jeda ~1 s, tanpa balasan
    v, sp, dp = VICTIM_NET + "20", rng.randint(1024, 65000), rng.randint(20000, 40000)
    return [(t + d, tcp(ATTACKER, v, sp, dp, SYN | ACK, b"\x00\x00", hdr_len=24, win=29200)) for d in (0, 1.04, 3.1)]


def slowloris(t, rng):           # port 80: 4 fwd / 3 bwd, header parsial 20 B, jeda ratusan ms
    v, sp = VICTIM_NET + "20", rng.randint(40000, 60000)
    hdr = b"X-a: %04d keep\r\n" % rng.randint(0, 9999)
    return [(t, tcp(ATTACKER, v, sp, 80, PSH | ACK, hdr[:20], 32, 972)),
            (t + 0.00006, tcp(v, ATTACKER, 80, sp, ACK, b"", 32, 502)),
            (t + 0.45, tcp(ATTACKER, v, sp, 80, PSH | ACK, hdr[:20], 32, 972)),
            (t + 0.45006, tcp(v, ATTACKER, 80, sp, ACK, b"", 32, 502)),
            (t + 0.9, tcp(ATTACKER, v, sp, 80, PSH | ACK, hdr[:20], 32, 972)),
            (t + 0.90006, tcp(v, ATTACKER, 80, sp, ACK, b"", 32, 502)),
            (t + 1.35, tcp(ATTACKER, v, sp, 80, ACK, b"", 32, 972))]


def dictionary(t, rng):          # SSH/22: 2 fwd / 2 bwd, banner 23 B, FIN, win 503 dua arah
    v, sp = VICTIM_NET + "25", rng.randint(40000, 60000)
    return [(t, tcp(ATTACKER, v, sp, 22, PSH | ACK, b"SSH-2.0-libssh2_1.10.0\r\n"[:23], 32, 503)),
            (t + 0.00005, tcp(v, ATTACKER, 22, sp, ACK, b"", 32, 503)),
            (t + 0.0079, tcp(v, ATTACKER, 22, sp, PSH | ACK, b"SSH-2.0-OpenSSH_8.9p1\r\n"[:23], 44, 503)),
            (t + 0.0119, tcp(ATTACKER, v, sp, 22, FIN | ACK, b"", 32, 503))]


def dns_flood(t, rng):           # UDP/53: query 28 B -> respons 101 B, jeda ~11 ms
    v, sp = VICTIM_NET + "1", rng.randint(1024, 65000)
    q = struct.pack("!H", rng.randint(0, 65535)) + bytes.fromhex("01000001000000000000") + b"\x03iot\x03lab\x00\x00\x01\x00\x01"
    q = (q + b"\x00" * 28)[:28]
    return [(t, udp(ATTACKER, v, sp, 53, q)), (t + 0.0113, udp(v, ATTACKER, 53, sp, (q + b"\xc0\x0c" * 40)[:101]))]


def icmp_flood(t, rng):          # 2 echo request tanpa balasan, jeda ~9 s (bentuk flow ICMP di ACI-IoT)
    v = f"192.168.{rng.randint(2, 250)}.{rng.randint(2, 250)}"   # 1 korban per flow agar flow tidak menyatu
    return [(t, icmp_echo(ATTACKER, v)), (t + 9.04, icmp_echo(ATTACKER, v))]


def benign(t, rng):              # TLS/443 perangkat IoT: 2 fwd / 1 bwd, hdr 20, win 314, payload ≤58 B
    dev, sp = VICTIM_NET + str(rng.randint(100, 150)), rng.randint(40000, 60000)
    rec = bytes.fromhex("1703030035") + bytes(rng.getrandbits(8) for _ in range(53))
    return [(t, tcp(dev, "52.84.10.20", sp, 443, PSH | ACK, rec[:58], 20, 314)),
            (t + 0.002, tcp("52.84.10.20", dev, 443, sp, ACK, b"", 20, 0)),
            (t + 0.04, tcp(dev, "52.84.10.20", sp, 443, ACK, rec[:6], 20, 314))]


PROFILES = {
    "benign": benign, "port_scan": port_scan, "vulnerability_scan": vuln_scan, "syn_flood": syn_flood,
    "slowloris": slowloris, "dictionary_attack": dictionary, "dns_flood": dns_flood, "icmp_flood": icmp_flood,
}


def build(profile_names, flows_per_profile, seed=8):
    global ATTACKER
    rng, frames, t = random.Random(seed), [], 1_734_400_000.0
    for k, name in enumerate(profile_names):
        ATTACKER = f"10.10.{k}.66"   # satu IP penyerang per jenis serangan (heuristik konteks app tidak tercampur)
        for _ in range(flows_per_profile):
            frames += PROFILES[name](t, rng)
            t += 15.0      # > timeout? tidak: jarak antar flow cukup agar 5-tuple berbeda tetap terpisah
    return pack_frames_to_pcap(frames)


def main():
    out = APP_DIR / "sample_pcaps"
    out.mkdir(exist_ok=True)
    for name in PROFILES:
        (out / f"dummy_{name}.pcap").write_bytes(build([name], 15))
    (out / "dummy_campuran_semua.pcap").write_bytes(build(list(PROFILES), 6))
    for f in sorted(out.glob("*.pcap")):
        print(f"{f.name:34s} {f.stat().st_size / 1024:6.1f} KB")


if __name__ == "__main__":
    main()
