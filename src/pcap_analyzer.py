"""
pcap_analyzer.py — Zero-Dependency Pure-Python PCAP / PCAPNG Flow & Payload Extractor
=====================================================================================
Parses raw network packet captures (.pcap and .pcapng) directly from bytes using
Python's standard `struct` and `socket` libraries — no Npcap, Wireshark, or Scapy
installation required!

Pipeline alignment with MultiFusion-IDS (Stages P1', P3, P5c):
  1. Decodes classic PCAP (microsecond/nanosecond, little/big-endian) and PCAPNG
     (Section Header, Interface Description, Enhanced/Simple Packet Blocks).
  2. Supports Ethernet II (including 802.1Q/802.1ad VLAN tags), Raw IP, Linux SLL,
     Linux SLL2, and BSD Loopback link layers.
  3. Parses IPv4, IPv6, ARP (Layer-2 spoofing), TCP (flags + payload), UDP, and
     ICMP/ICMPv6.
  4. Aggregates packets into bidirectional flows using the canonical bidirectional
     5-tuple convention from `src/linker.py` with configurable idle timeout (120s).
  5. Extracts the 10 TreeSHAP-aligned flow statistics AND performs Stage P5c
     chronological top-K (K_max = 5) ByteStack-ID 256-bin full-MTU payload pooling.
"""

from __future__ import annotations

import socket
import struct
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

# Supported PCAP / PCAPNG magic numbers
_PCAP_MAGIC_LE_US = b"\xd4\xc3\xb2\xa1"
_PCAP_MAGIC_BE_US = b"\xa1\xb2\xc3\xd4"
_PCAP_MAGIC_LE_NS = b"\x4d\x3c\xb2\xa1"
_PCAP_MAGIC_BE_NS = b"\xa1\xb2\x3c\x4d"
_PCAPNG_SHB_TYPE = 0x0A0D0D0A

# Common DLT link-layer types
DLT_NULL = 0
DLT_EN10MB = 1
DLT_RAW = 101
DLT_LINUX_SLL = 113
DLT_IPV4 = 228
DLT_IPV6 = 229
DLT_LINUX_SLL2 = 276

# TCP flag masks
_TCP_FIN = 0x01
_TCP_SYN = 0x02
_TCP_RST = 0x04
_TCP_PSH = 0x08
_TCP_ACK = 0x10
_TCP_URG = 0x20
_TCP_ECE = 0x40
_TCP_CWR = 0x80

PROTO_NAMES = {
    0: "ARP",
    1: "ICMP",
    6: "TCP",
    17: "UDP",
    58: "ICMPv6",
}


@dataclass
class ParsedPacket:
    """Normalized packet record decoded from a PCAP/PCAPNG frame."""

    timestamp: float
    src_ip: str
    dst_ip: str
    src_port: int
    dst_port: int
    protocol: int  # 6=TCP, 17=UDP, 1=ICMP, 58=ICMPv6, 0=ARP
    packet_len: int  # L3/L4 payload or wire length used for Packet Length Min
    header_len: int  # Transport/network header length in bytes
    tcp_flags: int
    payload: bytes
    ttl: int = 64
    ip_total_len: int = 0
    tcp_window: int = -1


@dataclass
class _FlowAccumulator:
    """Mutable accumulator for one bidirectional network flow."""

    flow_id: int
    canon_key: str
    first_src_ip: str
    first_src_port: int
    first_dst_ip: str
    first_dst_port: int
    protocol: int
    first_ts: float
    last_ts: float
    timestamps: List[float] = field(default_factory=list)
    fwd_timestamps: List[float] = field(default_factory=list)
    bwd_timestamps: List[float] = field(default_factory=list)
    fwd_pkts: int = 0
    bwd_pkts: int = 0
    pkt_lens: List[int] = field(default_factory=list)
    fwd_lens: List[int] = field(default_factory=list)
    bwd_lens: List[int] = field(default_factory=list)
    fwd_header_bytes: int = 0
    bwd_header_bytes: int = 0
    fwd_min_hdr_len: int = 999
    fwd_act_data_pkts: int = 0
    fwd_init_win: int = -1
    bwd_init_win: int = -1
    fwd_psh_flags: int = 0
    fwd_urg_flags: int = 0
    fin_count: int = 0
    syn_count: int = 0
    rst_count: int = 0
    psh_count: int = 0
    ack_count: int = 0
    urg_count: int = 0
    ece_count: int = 0
    cwr_count: int = 0
    payload_pkts_total: int = 0
    total_payload_bytes: int = 0
    top_k_payloads: List[bytes] = field(default_factory=list)
    top_k_headers: List[Tuple[float, float, float]] = field(default_factory=list)


def _format_ipv4(raw4: bytes) -> str:
    return socket.inet_ntop(socket.AF_INET, raw4)


def _format_ipv6(raw16: bytes) -> str:
    return socket.inet_ntop(socket.AF_INET6, raw16)


def _iter_classic_pcap(data: bytes):
    """Yield (timestamp_sec, linktype, frame_bytes) from a classic .pcap byte buffer."""
    if len(data) < 24:
        raise ValueError("File is too short to be a valid PCAP capture (< 24 bytes).")

    magic = data[:4]
    if magic == _PCAP_MAGIC_LE_US:
        endian, ts_div = "<", 1_000_000.0
    elif magic == _PCAP_MAGIC_BE_US:
        endian, ts_div = ">", 1_000_000.0
    elif magic == _PCAP_MAGIC_LE_NS:
        endian, ts_div = "<", 1_000_000_000.0
    elif magic == _PCAP_MAGIC_BE_NS:
        endian, ts_div = ">", 1_000_000_000.0
    else:
        raise ValueError("Unrecognized PCAP magic number.")

    _ver_maj, _ver_min, _thiszone, _sigfigs, _snaplen, linktype = struct.unpack(
        f"{endian}HHiiii", data[4:24]
    )
    linktype &= 0x0FFFFFFF

    offset = 24
    total_len = len(data)
    pkt_hdr_fmt = f"{endian}IIII"
    while offset + 16 <= total_len:
        ts_sec, ts_sub, incl_len, _orig_len = struct.unpack(pkt_hdr_fmt, data[offset : offset + 16])
        offset += 16
        if offset + incl_len > total_len:
            # Gracefully stop on truncated trailing packet
            break
        frame = data[offset : offset + incl_len]
        offset += incl_len
        yield float(ts_sec) + float(ts_sub) / ts_div, linktype, frame


def _parse_idb_ts_resol(options_bytes: bytes, endian: str) -> float:
    """Parse if_tsresol (option code 9) from a PCAPNG Interface Description Block."""
    off = 0
    n = len(options_bytes)
    while off + 4 <= n:
        opt_code, opt_len = struct.unpack(f"{endian}HH", options_bytes[off : off + 4])
        off += 4
        if opt_code == 0:  # opt_endofopt
            break
        if off + opt_len > n:
            break
        if opt_code == 9 and opt_len >= 1:
            val = options_bytes[off]
            if val & 0x80:
                return float(2 ** (val & 0x7F))
            return float(10 ** (val & 0x7F))
        padded = (opt_len + 3) & ~3
        off += padded
    return 1_000_000.0  # PCAPNG default: microseconds (10^-6)


def _iter_pcapng(data: bytes):
    """Yield (timestamp_sec, linktype, frame_bytes) from a .pcapng byte buffer."""
    offset = 0
    total_len = len(data)
    endian = "<"
    interfaces: List[Tuple[int, float]] = []

    while offset + 12 <= total_len:
        # Check endianness on Section Header Block (0x0A0D0D0A is palindromic!)
        blk_type_le = struct.unpack("<I", data[offset : offset + 4])[0]
        if blk_type_le == _PCAPNG_SHB_TYPE:
            if offset + 12 <= total_len:
                bom = data[offset + 8 : offset + 12]
                if bom == b"\x4d\x3c\x2b\x1a":
                    endian = "<"
                elif bom == b"\x1a\x2b\x3c\x4d":
                    endian = ">"
            blk_len = struct.unpack(f"{endian}I", data[offset + 4 : offset + 8])[0]
            if blk_len < 12 or offset + blk_len > total_len:
                break
            interfaces = []
            offset += blk_len
            continue

        blk_type, blk_len = struct.unpack(f"{endian}II", data[offset : offset + 8])
        if blk_len < 12 or offset + blk_len > total_len:
            break

        body = data[offset + 8 : offset + blk_len - 4]
        offset += blk_len

        if blk_type == 0x00000001 and len(body) >= 8:  # Interface Description Block (IDB)
            linktype, _reserved, _snaplen = struct.unpack(f"{endian}HHI", body[:8])
            ts_div = _parse_idb_ts_resol(body[8:], endian)
            interfaces.append((int(linktype), ts_div))

        elif blk_type == 0x00000006 and len(body) >= 20:  # Enhanced Packet Block (EPB)
            iface_id, ts_high, ts_low, cap_len, _orig_len = struct.unpack(f"{endian}IIIII", body[:20])
            if 20 + cap_len > len(body):
                continue
            linktype, ts_div = interfaces[iface_id] if iface_id < len(interfaces) else (DLT_EN10MB, 1_000_000.0)
            ts_64 = (ts_high << 32) | ts_low
            yield float(ts_64) / ts_div, linktype, body[20 : 20 + cap_len]

        elif blk_type == 0x00000003 and len(body) >= 4:  # Simple Packet Block (SPB)
            linktype, _ts_div = interfaces[0] if interfaces else (DLT_EN10MB, 1_000_000.0)
            yield 0.0, linktype, body[4:]


def iter_pcap_frames(data: bytes):
    """Auto-detect .pcap vs .pcapng and yield (timestamp_sec, linktype, raw_frame)."""
    if len(data) < 12:
        raise ValueError("Uploaded file is empty or too short to be a valid PCAP/PCAPNG file.")

    magic = data[:4]
    if magic in (_PCAP_MAGIC_LE_US, _PCAP_MAGIC_BE_US, _PCAP_MAGIC_LE_NS, _PCAP_MAGIC_BE_NS):
        yield from _iter_classic_pcap(data)
    elif struct.unpack("<I", magic)[0] == _PCAPNG_SHB_TYPE:
        yield from _iter_pcapng(data)
    else:
        raise ValueError(
            "Unsupported file header. Please upload a valid Wireshark/tcpdump .pcap or .pcapng capture."
        )


def _decode_l3_frame(timestamp: float, linktype: int, frame: bytes) -> Optional[ParsedPacket]:
    """Decode link layer + L3 (IPv4/IPv6/ARP) + L4 (TCP/UDP/ICMP) into a ParsedPacket."""
    ethertype: Optional[int] = None
    l3_offset = 0

    if linktype == DLT_EN10MB:
        if len(frame) < 14:
            return None
        ethertype = struct.unpack("!H", frame[12:14])[0]
        l3_offset = 14
        # Unwrap stacked 802.1Q / 802.1ad VLAN tags if present
        while ethertype in (0x8100, 0x88A8, 0x9100) and l3_offset + 4 <= len(frame):
            ethertype = struct.unpack("!H", frame[l3_offset + 2 : l3_offset + 4])[0]
            l3_offset += 4
    elif linktype == DLT_LINUX_SLL:
        if len(frame) < 16:
            return None
        ethertype = struct.unpack("!H", frame[14:16])[0]
        l3_offset = 16
    elif linktype == DLT_LINUX_SLL2:
        if len(frame) < 20:
            return None
        ethertype = struct.unpack("!H", frame[0:2])[0]
        l3_offset = 20
    elif linktype in (DLT_RAW, DLT_IPV4, DLT_IPV6):
        if not frame:
            return None
        ver = frame[0] >> 4
        ethertype = 0x0800 if ver == 4 else (0x86DD if ver == 6 else None)
        l3_offset = 0
    elif linktype == DLT_NULL:
        if len(frame) < 4:
            return None
        fam = struct.unpack("<I", frame[:4])[0]
        ethertype = 0x0800 if fam == 2 else (0x86DD if fam in (10, 24, 28, 30) else None)
        l3_offset = 4
    else:
        return None

    l3 = frame[l3_offset:]

    # --- ARP (0x0806) ---
    if ethertype == 0x0806:
        if len(l3) < 28:
            return None
        src_ip = _format_ipv4(l3[14:18])
        dst_ip = _format_ipv4(l3[24:28])
        return ParsedPacket(
            timestamp=timestamp,
            src_ip=src_ip,
            dst_ip=dst_ip,
            src_port=0,
            dst_port=0,
            protocol=0,
            packet_len=len(l3),
            header_len=min(len(l3), 28),
            tcp_flags=0,
            payload=b"",
        )

    # --- IPv4 (0x0800) ---
    if ethertype == 0x0800:
        if len(l3) < 20:
            return None
        ver_ihl = l3[0]
        if (ver_ihl >> 4) != 4:
            return None
        ihl = (ver_ihl & 0x0F) * 4
        if ihl < 20 or len(l3) < ihl:
            return None
        ip_total_len = struct.unpack("!H", l3[2:4])[0]
        ttl = int(l3[8])
        proto = l3[9]
        src_ip = _format_ipv4(l3[12:16])
        dst_ip = _format_ipv4(l3[16:20])
        l4_end = min(len(l3), ip_total_len) if ip_total_len >= ihl else len(l3)
        l4 = l3[ihl:l4_end]
        return _decode_l4(timestamp, src_ip, dst_ip, proto, ihl, l4, ttl=ttl, ip_total_len=ip_total_len)

    # --- IPv6 (0x86DD) ---
    if ethertype == 0x86DD:
        if len(l3) < 40:
            return None
        if (l3[0] >> 4) != 6:
            return None
        payload_len = struct.unpack("!H", l3[4:6])[0]
        proto = l3[6]
        hop_limit = int(l3[7])
        src_ip = _format_ipv6(l3[8:24])
        dst_ip = _format_ipv6(l3[24:40])
        l4 = l3[40 : min(len(l3), 40 + payload_len)]
        return _decode_l4(timestamp, src_ip, dst_ip, proto, 40, l4, ttl=hop_limit, ip_total_len=40 + payload_len)

    return None


def _decode_l4(
    timestamp: float,
    src_ip: str,
    dst_ip: str,
    proto: int,
    l3_hdr_len: int,
    l4: bytes,
    ttl: int = 64,
    ip_total_len: int = 0,
) -> Optional[ParsedPacket]:
    """Decode TCP, UDP, or ICMP/ICMPv6 transport header and application payload."""
    # TCP (proto 6)
    if proto == 6:
        if len(l4) < 20:
            return None
        src_port, dst_port = struct.unpack("!HH", l4[0:4])
        data_offset = ((l4[12] >> 4) & 0x0F) * 4
        if data_offset < 20 or data_offset > len(l4):
            data_offset = min(len(l4), 20)
        flags = l4[13]
        tcp_win = struct.unpack("!H", l4[14:16])[0]
        payload = l4[data_offset:]
        return ParsedPacket(
            timestamp=timestamp,
            src_ip=src_ip,
            dst_ip=dst_ip,
            src_port=int(src_port),
            dst_port=int(dst_port),
            protocol=6,
            packet_len=len(payload),
            header_len=data_offset,
            tcp_flags=int(flags),
            payload=payload,
            ttl=ttl,
            ip_total_len=ip_total_len or (l3_hdr_len + len(l4)),
            tcp_window=int(tcp_win),
        )

    # UDP (proto 17)
    if proto == 17:
        if len(l4) < 8:
            return None
        src_port, dst_port, udp_len = struct.unpack("!HHH", l4[0:6])
        end_idx = min(len(l4), udp_len) if udp_len >= 8 else len(l4)
        payload = l4[8:end_idx]
        return ParsedPacket(
            timestamp=timestamp,
            src_ip=src_ip,
            dst_ip=dst_ip,
            src_port=int(src_port),
            dst_port=int(dst_port),
            protocol=17,
            packet_len=len(payload) if len(payload) > 0 else len(l4),
            header_len=8,
            tcp_flags=0,
            payload=payload,
            ttl=ttl,
            ip_total_len=ip_total_len or (l3_hdr_len + len(l4)),
        )

    # ICMP (1) / ICMPv6 (58) — port normalized to 0 per src/linker.py Stage P3
    if proto in (1, 58):
        if len(l4) < 4:
            return None
        return ParsedPacket(
            timestamp=timestamp,
            src_ip=src_ip,
            dst_ip=dst_ip,
            src_port=0,
            dst_port=0,
            protocol=int(proto),
            packet_len=l3_hdr_len + len(l4),
            header_len=min(len(l4), 8),
            tcp_flags=0,
            payload=b"",  # ICMP Echo probes carry no app payload (matches ACI-IoT-2023 flow-only ICMP)
            ttl=ttl,
            ip_total_len=ip_total_len or (l3_hdr_len + len(l4)),
        )

    return None


def _canonical_key(src_ip: str, src_port: int, dst_ip: str, dst_port: int, proto: int) -> str:
    """Canonical bidirectional 5-tuple matching src/linker.py Stage P3."""
    if proto in (0, 1, 58):
        src_port, dst_port = 0, 0
    ep1 = (src_ip, src_port)
    ep2 = (dst_ip, dst_port)
    if ep1 <= ep2:
        return f"{ep1[0]}:{ep1[1]}<->{ep2[0]}:{ep2[1]}|{proto}"
    return f"{ep2[0]}:{ep2[1]}<->{ep1[0]}:{ep1[1]}|{proto}"


_ICMP_CIC_ZERO_COLS = (
    "Total Length of Fwd Packet", "Total Length of Bwd Packet", "Fwd Packet Length Max", "Fwd Packet Length Min",
    "Fwd Packet Length Mean", "Fwd Packet Length Std", "Bwd Packet Length Max", "Bwd Packet Length Min",
    "Bwd Packet Length Mean", "Bwd Packet Length Std", "Flow Bytes/s", "Fwd Header Length", "Bwd Header Length",
    "Packet Length Min", "Packet Length Max", "Packet Length Mean", "Packet Length Std", "Packet Length Variance",
    "Average Packet Size", "Fwd Segment Size Avg", "Bwd Segment Size Avg", "Subflow Fwd Bytes", "Subflow Bwd Bytes",
    "Fwd Seg Size Min",
)


def compute_byte_freq_256(raw_bytes: bytes) -> np.ndarray:
    """Compute Stage P1' full-MTU 256-bin normalized byte frequency vector."""
    if not raw_bytes:
        return np.zeros(256, dtype=np.float32)
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    counts = np.bincount(arr, minlength=256)
    max_c = float(counts.max())
    if max_c <= 0:
        return np.zeros(256, dtype=np.float32)
    return (counts / max_c).astype(np.float32)


def extract_flows_from_pcap_bytes(
    pcap_bytes: bytes,
    idle_timeout_sec: float = 120.0,
    k_max_payload_pkts: int = 5,
    max_packets: int = 100_000,
) -> Tuple[pd.DataFrame, List[np.ndarray], Dict[str, int]]:
    """Parse raw .pcap / .pcapng bytes into MultiFusion-IDS bidirectional flows + P5c payload vectors.

    Returns:
        flows_df: DataFrame with 5-tuple metadata, 10 flow features, payload hex preview,
                  `has_payload`, `n_linked_pkts`, and `total_payload_bytes`.
        pooled_byte_freqs: List of shape-(256,) float32 arrays (one per flow row, P5c mean-pooled).
        stats: Dict of capture parsing statistics (total_frames, parsed_packets, skipped_frames,
               total_flows, linked_flows, zero_payload_flows).
    """
    active_flows: Dict[str, _FlowAccumulator] = {}
    completed_flows: List[_FlowAccumulator] = []
    next_flow_id = 0

    total_frames = 0
    parsed_packets = 0
    skipped_frames = 0

    for ts, linktype, frame in iter_pcap_frames(pcap_bytes):
        total_frames += 1
        if total_frames > max_packets:
            break

        pkt = _decode_l3_frame(ts, linktype, frame)
        if pkt is None:
            skipped_frames += 1
            continue

        parsed_packets += 1
        key = _canonical_key(pkt.src_ip, pkt.src_port, pkt.dst_ip, pkt.dst_port, pkt.protocol)

        acc = active_flows.get(key)
        # Split into a new flow if idle timeout exceeded
        if acc is not None and (pkt.timestamp - acc.last_ts) > idle_timeout_sec:
            completed_flows.append(acc)
            acc = None

        if acc is None:
            acc = _FlowAccumulator(
                flow_id=next_flow_id,
                canon_key=key,
                first_src_ip=pkt.src_ip,
                first_src_port=pkt.src_port,
                first_dst_ip=pkt.dst_ip,
                first_dst_port=pkt.dst_port,
                protocol=pkt.protocol,
                first_ts=pkt.timestamp,
                last_ts=pkt.timestamp,
            )
            next_flow_id += 1
            active_flows[key] = acc

        acc.last_ts = max(acc.last_ts, pkt.timestamp)
        acc.timestamps.append(pkt.timestamp)
        acc.pkt_lens.append(pkt.packet_len)

        is_fwd = (pkt.src_ip == acc.first_src_ip) and (pkt.src_port == acc.first_src_port)
        if is_fwd:
            acc.fwd_pkts += 1
            acc.fwd_header_bytes += pkt.header_len
            acc.fwd_min_hdr_len = min(acc.fwd_min_hdr_len, pkt.header_len)
            acc.fwd_lens.append(pkt.packet_len)
            acc.fwd_timestamps.append(pkt.timestamp)
            if len(pkt.payload) > 0:
                acc.fwd_act_data_pkts += 1
            if acc.fwd_init_win == -1 and pkt.tcp_window >= 0:
                acc.fwd_init_win = pkt.tcp_window
            if pkt.tcp_flags & _TCP_PSH:
                acc.fwd_psh_flags += 1
            if pkt.tcp_flags & _TCP_URG:
                acc.fwd_urg_flags += 1
        else:
            acc.bwd_pkts += 1
            acc.bwd_header_bytes += pkt.header_len
            acc.bwd_lens.append(pkt.packet_len)
            acc.bwd_timestamps.append(pkt.timestamp)
            if acc.bwd_init_win == -1 and pkt.tcp_window >= 0:
                acc.bwd_init_win = pkt.tcp_window

        if pkt.tcp_flags & _TCP_FIN:
            acc.fin_count += 1
        if pkt.tcp_flags & _TCP_SYN:
            acc.syn_count += 1
        if pkt.tcp_flags & _TCP_RST:
            acc.rst_count += 1
        if pkt.tcp_flags & _TCP_PSH:
            acc.psh_count += 1
        if pkt.tcp_flags & _TCP_ACK:
            acc.ack_count += 1
        if pkt.tcp_flags & _TCP_URG:
            acc.urg_count += 1
        if pkt.tcp_flags & _TCP_ECE:
            acc.ece_count += 1
        if pkt.tcp_flags & _TCP_CWR:
            acc.cwr_count += 1

        if len(pkt.payload) > 0:
            acc.payload_pkts_total += 1
            acc.total_payload_bytes += len(pkt.payload)
            if len(acc.top_k_payloads) < k_max_payload_pkts:
                acc.top_k_payloads.append(pkt.payload)
                acc.top_k_headers.append((float(pkt.ttl), float(pkt.ip_total_len), float(pkt.protocol)))

    completed_flows.extend(active_flows.values())
    completed_flows.sort(key=lambda f: f.first_ts)

    rows = []
    pooled_byte_freqs: List[np.ndarray] = []

    for acc in completed_flows:
        duration_sec = max(0.0, acc.last_ts - acc.first_ts)
        duration_ms = duration_sec * 1000.0
        duration_us = duration_sec * 1_000_000.0

        def _stats_arr(values):
            if len(values) == 0:
                return 0.0, 0.0, 0.0, 0.0
            a = np.asarray(values, dtype=np.float64)
            # CICFlowMeter (sumber fitur ACI-IoT-2023) memakai std sampel (ddof=1); 0 bila < 2 nilai
            std = float(a.std(ddof=1)) if len(a) > 1 else 0.0
            return float(a.min()), float(a.max()), float(a.mean()), std

        def _iat_us(ts_list):
            if len(ts_list) < 2:
                return np.array([], dtype=np.float64)
            return np.diff(np.sort(np.asarray(ts_list, dtype=np.float64))) * 1_000_000.0

        flow_iats_us = _iat_us(acc.timestamps)
        fwd_iats_us = _iat_us(acc.fwd_timestamps)
        bwd_iats_us = _iat_us(acc.bwd_timestamps)

        f_iat_min, f_iat_max, f_iat_mean, f_iat_std = _stats_arr(flow_iats_us)
        fwd_iat_min, fwd_iat_max, fwd_iat_mean, fwd_iat_std = _stats_arr(fwd_iats_us)
        bwd_iat_min, bwd_iat_max, bwd_iat_mean, bwd_iat_std = _stats_arr(bwd_iats_us)

        # Idle Max (ms): maximum inter-arrival gap >= 50ms (captures Slowloris / Dictionary pauses)
        if len(flow_iats_us) > 0:
            max_gap_ms = float(flow_iats_us.max()) / 1000.0
            idle_max_ms = max_gap_ms if max_gap_ms >= 50.0 else 0.0
            idle_gaps_us = flow_iats_us[flow_iats_us >= 50_000.0]
            idle_min_us, idle_max_us, idle_mean_us, idle_std_us = _stats_arr(idle_gaps_us)
        else:
            idle_max_ms = 0.0
            idle_min_us = idle_max_us = idle_mean_us = idle_std_us = 0.0

        pkt_len_min, pkt_len_max, pkt_len_mean, pkt_len_std = _stats_arr(acc.pkt_lens)
        fwd_len_min, fwd_len_max, fwd_len_mean, fwd_len_std = _stats_arr(acc.fwd_lens)
        bwd_len_min, bwd_len_max, bwd_len_mean, bwd_len_std = _stats_arr(acc.bwd_lens)

        total_pkts = acc.fwd_pkts + acc.bwd_pkts
        total_fwd_bytes = float(sum(acc.fwd_lens))
        total_bwd_bytes = float(sum(acc.bwd_lens))
        safe_dur = duration_sec if duration_sec > 1e-6 else 1e-6

        has_payload = 1 if len(acc.top_k_payloads) > 0 else 0

        if has_payload:
            # Stage P5c: mean-pool the 256-bin ByteStack-ID histograms across the first K_max=5 packets
            per_pkt_freqs = [compute_byte_freq_256(p) for p in acc.top_k_payloads]
            pooled_bf = np.mean(per_pkt_freqs, axis=0).astype(np.float32)
            # Concatenate up to 1024B from top-K payloads for spatial 32x32 & byte preview
            joined_preview = b"".join(acc.top_k_payloads)[:1024]
            hex_preview = joined_preview.hex()
            hdr_arr = np.asarray(acc.top_k_headers, dtype=np.float32)
            mean_sttl, mean_totlen, mean_proto_m = hdr_arr.mean(axis=0).tolist()
        else:
            pooled_bf = np.zeros(256, dtype=np.float32)
            hex_preview = ""
            mean_sttl, mean_totlen, mean_proto_m = 64.0, 0.0, float(acc.protocol)

        pooled_byte_freqs.append(pooled_bf)
        rows.append(
            {
                "flow_id": acc.flow_id,
                "src_ip": acc.first_src_ip,
                "src_port": acc.first_src_port,
                "dst_ip": acc.first_dst_ip,
                "dst_port": acc.first_dst_port,
                "protocol": PROTO_NAMES.get(acc.protocol, str(acc.protocol)),
                "protocol_num": acc.protocol,
                "total_packets": total_pkts,
                "has_payload": has_payload,
                "n_linked_pkts": acc.payload_pkts_total,
                "total_payload_bytes": acc.total_payload_bytes,
                "hex_payload": hex_preview,
                "sttl_mean": float(mean_sttl),
                "total_len_mean": float(mean_totlen),
                "protocol_m_mean": float(mean_proto_m),
                # Exact 10 DEMO_FLOW_FEATURES columns in order:
                "Flow Duration (ms)": round(duration_ms, 3),
                "Idle Max (ms)": round(idle_max_ms, 3),
                "Total Fwd Packets": float(acc.fwd_pkts),
                "Total Bwd Packets": float(acc.bwd_pkts),
                "Packet Length Min (B)": pkt_len_min,
                "Fwd Header Length (B)": float(acc.fwd_header_bytes),
                "SYN Flag Count": float(acc.syn_count),
                "RST Flag Count": float(acc.rst_count),
                "PSH Flag Count": float(acc.psh_count),
                "Dst Port": float(acc.first_dst_port),
                # CICFlowMeter-compatible columns for real Kaggle-trained 93-feature models:
                "Protocol": int(acc.protocol),
                "Flow Duration": float(duration_us),
                "is_zero_duration": int(duration_us == 0.0),
                "Total Fwd Packet": float(acc.fwd_pkts),
                "Total Bwd packets": float(acc.bwd_pkts),
                "Total Length of Fwd Packet": total_fwd_bytes,
                "Total Length of Bwd Packet": total_bwd_bytes,
                "Fwd Packet Length Max": fwd_len_max,
                "Fwd Packet Length Min": fwd_len_min,
                "Fwd Packet Length Mean": fwd_len_mean,
                "Fwd Packet Length Std": fwd_len_std,
                "Bwd Packet Length Max": bwd_len_max,
                "Bwd Packet Length Min": bwd_len_min,
                "Bwd Packet Length Mean": bwd_len_mean,
                "Bwd Packet Length Std": bwd_len_std,
                "Flow Bytes/s": (total_fwd_bytes + total_bwd_bytes) / safe_dur,
                "Flow Packets/s": total_pkts / safe_dur,
                "Flow IAT Mean": f_iat_mean,
                "Flow IAT Std": f_iat_std,
                "Flow IAT Max": f_iat_max,
                "Flow IAT Min": f_iat_min,
                "Fwd IAT Total": float(fwd_iats_us.sum()) if len(fwd_iats_us) else 0.0,
                "Fwd IAT Mean": fwd_iat_mean,
                "Fwd IAT Std": fwd_iat_std,
                "Fwd IAT Max": fwd_iat_max,
                "Fwd IAT Min": fwd_iat_min,
                "Bwd IAT Total": float(bwd_iats_us.sum()) if len(bwd_iats_us) else 0.0,
                "Bwd IAT Mean": bwd_iat_mean,
                "Bwd IAT Std": bwd_iat_std,
                "Bwd IAT Max": bwd_iat_max,
                "Bwd IAT Min": bwd_iat_min,
                "Fwd Header Length": float(acc.fwd_header_bytes),
                "Bwd Header Length": float(acc.bwd_header_bytes),
                "Fwd Packets/s": acc.fwd_pkts / safe_dur,
                "Bwd Packets/s": acc.bwd_pkts / safe_dur,
                "Packet Length Min": pkt_len_min,
                "Packet Length Max": pkt_len_max,
                "Packet Length Mean": pkt_len_mean,
                "Packet Length Std": pkt_len_std,
                "Packet Length Variance": pkt_len_std ** 2,
                "FIN Flag Count": float(acc.fin_count),
                "ACK Flag Count": float(acc.ack_count),
                "URG Flag Count": float(acc.urg_count),
                "CWR Flag Count": float(acc.cwr_count),
                "ECE Flag Count": float(acc.ece_count),
                "Fwd PSH Flags": float(acc.fwd_psh_flags),
                "Fwd URG Flags": float(acc.fwd_urg_flags),
                "Down/Up Ratio": float(acc.bwd_pkts / acc.fwd_pkts) if acc.fwd_pkts > 0 else 0.0,
                "Average Packet Size": (total_fwd_bytes + total_bwd_bytes) / max(1, total_pkts),
                "Fwd Segment Size Avg": fwd_len_mean,
                "Bwd Segment Size Avg": bwd_len_mean,
                "Bwd Bytes/Bulk Avg": 0.0,
                "Bwd Packet/Bulk Avg": 0.0,
                "Bwd Bulk Rate Avg": 0.0,
                "Subflow Fwd Packets": float(acc.fwd_pkts),
                "Subflow Fwd Bytes": total_fwd_bytes,
                "Subflow Bwd Bytes": total_bwd_bytes,
                # ACI-IoT-2023 mengisi 0 (bukan -1) bila arah tsb. tidak punya paket TCP
                "FWD Init Win Bytes": float(max(0, acc.fwd_init_win)),
                "Bwd Init Win Bytes": float(max(0, acc.bwd_init_win)),
                "Fwd Act Data Pkts": float(acc.fwd_act_data_pkts),
                "Fwd Seg Size Min": float(acc.fwd_min_hdr_len if acc.fwd_min_hdr_len < 999 else 0),
                "Active Mean": 0.0,
                "Active Std": 0.0,
                "Active Max": 0.0,
                "Active Min": 0.0,
                "Idle Mean": idle_mean_us,
                "Idle Std": idle_std_us,
                "Idle Max": idle_max_us,
                "Idle Min": idle_min_us,
            }
        )

    flows_df = pd.DataFrame(rows)
    if len(flows_df) > 0:
        # ACI-IoT-2023 (CICFlowMeter) menulis flow ICMP sebagai Protocol 0 tanpa header/panjang L4.
        # Kolom CIC diselaraskan agar model produksi melihat bentuk yang sama; kolom tampilan tetap "ICMP".
        icmp_rows = flows_df["protocol_num"].isin([1, 58])
        if icmp_rows.any():
            zero_cols = [c for c in _ICMP_CIC_ZERO_COLS if c in flows_df.columns]
            flows_df.loc[icmp_rows, zero_cols] = 0.0
            flows_df.loc[icmp_rows, "Protocol"] = 0
    linked_flows = int(flows_df["has_payload"].sum()) if len(flows_df) > 0 else 0
    stats = {
        "total_frames": total_frames,
        "parsed_packets": parsed_packets,
        "skipped_frames": skipped_frames,
        "total_flows": len(flows_df),
        "linked_flows": linked_flows,
        "zero_payload_flows": len(flows_df) - linked_flows,
    }
    return flows_df, pooled_byte_freqs, stats


# =============================================================================
# Built-in Valid Binary PCAP Generator (for 1-click demo & automated testing)
# =============================================================================

def _build_eth_ipv4_tcp(
    src_ip: str, dst_ip: str, src_port: int, dst_port: int, flags: int, payload: bytes = b"", tcp_hdr_len: int = 32
) -> bytes:
    """Build a valid Ethernet II + IPv4 + TCP frame."""
    eth = b"\xaa\xbb\xcc\xdd\xee\x01\xaa\xbb\xcc\xdd\xee\x02\x08\x00"
    options = b"\x01" * max(0, tcp_hdr_len - 20)
    data_off = ((20 + len(options)) // 4) << 4
    tcp_hdr = struct.pack(
        "!HHIIBBHHH", src_port, dst_port, 1000, 1000, data_off, flags, 65535, 0, 0
    ) + options
    ip_total = 20 + len(tcp_hdr) + len(payload)
    ip_hdr = struct.pack(
        "!BBHHHBBH4s4s",
        0x45,
        0,
        ip_total,
        1,
        0,
        64,
        6,
        0,
        socket.inet_aton(src_ip),
        socket.inet_aton(dst_ip),
    )
    return eth + ip_hdr + tcp_hdr + payload


def _build_eth_ipv4_udp(src_ip: str, dst_ip: str, src_port: int, dst_port: int, payload: bytes) -> bytes:
    """Build a valid Ethernet II + IPv4 + UDP frame."""
    eth = b"\xaa\xbb\xcc\xdd\xee\x01\xaa\xbb\xcc\xdd\xee\x02\x08\x00"
    udp_len = 8 + len(payload)
    udp_hdr = struct.pack("!HHHH", src_port, dst_port, udp_len, 0)
    ip_total = 20 + udp_len
    ip_hdr = struct.pack(
        "!BBHHHBBH4s4s",
        0x45,
        0,
        ip_total,
        2,
        0,
        64,
        17,
        0,
        socket.inet_aton(src_ip),
        socket.inet_aton(dst_ip),
    )
    return eth + ip_hdr + udp_hdr + payload


def _build_eth_ipv4_icmp(src_ip: str, dst_ip: str, payload_len: int = 0) -> bytes:
    """Build a valid Ethernet II + IPv4 + ICMP Echo Request frame."""
    eth = b"\xaa\xbb\xcc\xdd\xee\x01\xaa\xbb\xcc\xdd\xee\x02\x08\x00"
    icmp = struct.pack("!BBHHH", 8, 0, 0, 1, 1) + (b"\x00" * payload_len)
    ip_total = 20 + len(icmp)
    ip_hdr = struct.pack(
        "!BBHHHBBH4s4s",
        0x45,
        0,
        ip_total,
        3,
        0,
        64,
        1,
        0,
        socket.inet_aton(src_ip),
        socket.inet_aton(dst_ip),
    )
    return eth + ip_hdr + icmp


def _build_eth_arp(src_ip: str, dst_ip: str) -> bytes:
    """Build a valid Ethernet II + ARP Reply frame."""
    eth = b"\xff\xff\xff\xff\xff\xff\xde\xad\xbe\xef\x00\x01\x08\x06"
    arp = struct.pack(
        "!HHBBH6s4s6s4s",
        1,
        0x0800,
        6,
        4,
        2,  # ARP reply
        b"\xde\xad\xbe\xef\x00\x01",
        socket.inet_aton(src_ip),
        b"\xaa\xbb\xcc\xdd\xee\x01",
        socket.inet_aton(dst_ip),
    )
    return eth + arp


def pack_frames_to_pcap(frames: List[Tuple[float, bytes]], linktype: int = DLT_EN10MB) -> bytes:
    """Serialize a list of (timestamp_sec, raw_frame) tuples into a valid classic .pcap file."""
    chunks = [struct.pack("<IHHiIII", 0xA1B2C3D4, 2, 4, 0, 0, 65535, linktype)]
    for ts, frame in sorted(frames, key=lambda x: x[0]):
        ts_sec = int(ts)
        ts_usec = int(round((ts - ts_sec) * 1_000_000))
        if ts_usec >= 1_000_000:
            ts_sec += 1
            ts_usec -= 1_000_000
        chunks.append(struct.pack("<IIII", ts_sec, ts_usec, len(frame), len(frame)))
        chunks.append(frame)
    return b"".join(chunks)


def generate_sample_iot_pcap_bytes() -> bytes:
    """Generate a realistic multi-flow IoT .pcap file covering Benign + 8 attack profiles.

    Includes both payload-rich flows (Slowloris, DNS Flood, SSH Dictionary, Vulnerability Scan,
    UDP Flood, Benign TLS) and zero-payload flows (SYN Flood, Port Scan, ICMP Flood, ARP Spoofing)
    so users can verify Multimodal Fusion AND Zero-Payload Fallback in one upload.
    """
    t0 = 1700000000.0
    frames: List[Tuple[float, bytes]] = []

    # 1. Benign Smart Home TLS Telemetry (Port 443, With Payload)
    tls_pay = bytes.fromhex(
        "160303004a0100004603039a8b7c6d5e4f3a2b1c0d9e8f7a6b5c4d3e2f1a0b9c8d7e6f5a4b3c2d1e0f" * 5
    )
    t = t0
    frames.append((t, _build_eth_ipv4_tcp("192.168.1.10", "192.168.1.5", 52001, 443, _TCP_SYN, b"", 32)))
    for i in range(11):
        t += 0.40 if i == 5 else 0.12
        flg = _TCP_PSH | _TCP_ACK if i < 6 else _TCP_ACK
        frames.append((t, _build_eth_ipv4_tcp("192.168.1.10", "192.168.1.5", 52001, 443, flg, tls_pay, 32)))
        frames.append((t + 0.01, _build_eth_ipv4_tcp("192.168.1.5", "192.168.1.10", 443, 52001, _TCP_ACK, tls_pay, 32)))
    frames.append((t + 0.02, _build_eth_ipv4_tcp("192.168.1.5", "192.168.1.10", 443, 52001, _TCP_ACK, tls_pay, 32)))
    frames.append((t + 0.03, _build_eth_ipv4_tcp("192.168.1.5", "192.168.1.10", 443, 52001, _TCP_ACK, tls_pay, 32)))
    frames.append((t + 0.04, _build_eth_ipv4_tcp("192.168.1.5", "192.168.1.10", 443, 52001, _TCP_ACK, tls_pay, 32)))

    # 2. Slowloris Partial HTTP Header Flood (Port 80, High Idle Max, With Payload)
    http_pay = (
        b"GET /index.html HTTP/1.1\r\nHost: 192.168.1.20\r\n"
        b"User-Agent: Mozilla/5.0\r\nX-a: keep-alive\r\nX-b: 1234\r\n"
    )
    t = t0 + 10.0
    frames.append((t, _build_eth_ipv4_tcp("10.0.0.99", "192.168.1.20", 41111, 80, _TCP_SYN, http_pay[:42], 32)))
    for i in range(17):
        t += 28.0 if i == 4 else 4.0
        flg = (_TCP_PSH | _TCP_ACK) if i < 12 else _TCP_ACK
        frames.append((t, _build_eth_ipv4_tcp("10.0.0.99", "192.168.1.20", 41111, 80, flg, http_pay, 32)))
        if i < 6:
            frames.append((t + 0.05, _build_eth_ipv4_tcp("192.168.1.20", "10.0.0.99", 80, 41111, _TCP_ACK, http_pay[:50], 32)))

    # 3. DNS Flood (UDP/53, With Repetitive DNS Query Payload)
    dns_pay = bytes.fromhex("aa0101000001000000000000076578616d706c6503636f6d0000010001" * 2)
    t = t0 + 120.0
    for i in range(85):
        frames.append((t + i * 0.0014, _build_eth_ipv4_udp("10.0.0.99", "192.168.1.1", 53000, 53, dns_pay)))

    # 4. SSH Dictionary Attack (Port 22, With Auth Payload)
    ssh_pay = b"SSH-2.0-OpenSSH_8.9p1\r\nssh-userauth root:admin123\r\nssh-userauth admin:password\r\n"
    t = t0 + 130.0
    frames.append((t, _build_eth_ipv4_tcp("10.0.0.99", "192.168.1.25", 45555, 22, _TCP_SYN, ssh_pay, 32)))
    for i in range(13):
        t += 0.95 if i == 6 else 0.25
        flg = (_TCP_PSH | _TCP_ACK) if i < 8 else _TCP_ACK
        frames.append((t, _build_eth_ipv4_tcp("10.0.0.99", "192.168.1.25", 45555, 22, flg, ssh_pay, 32)))
        if i < 12:
            r_flg = _TCP_RST if i == 11 else _TCP_ACK
            frames.append((t + 0.02, _build_eth_ipv4_tcp("192.168.1.25", "10.0.0.99", 22, 45555, r_flg, ssh_pay, 32)))

    # 5. Vulnerability Scan (Nmap NSE HTTP Probe on Port 8080, With Payload)
    nse_pay = b"HEAD /admin/config.php HTTP/1.1\r\nHost: iot-cam\r\nAccept: */*\r\nConnection: close\r\n\r\n"
    t = t0 + 145.0
    frames.append((t, _build_eth_ipv4_tcp("10.0.0.99", "192.168.1.30", 51234, 8080, _TCP_SYN, nse_pay, 32)))
    for i in range(7):
        t += 0.10 if i == 2 else 0.08
        flg = (_TCP_PSH | _TCP_ACK) if i < 4 else _TCP_ACK
        frames.append((t, _build_eth_ipv4_tcp("10.0.0.99", "192.168.1.30", 51234, 8080, flg, nse_pay, 32)))
        if i < 6:
            r_flg = _TCP_RST if i == 5 else _TCP_ACK
            frames.append((t + 0.01, _build_eth_ipv4_tcp("192.168.1.30", "10.0.0.99", 8080, 51234, r_flg, nse_pay, 32)))

    # 6. SYN Flood (Zero-Payload TCP SYN Burst on Port 80 -> Triggers Fallback!)
    t = t0 + 150.0
    for i in range(60):
        frames.append((t + i * 0.00001, _build_eth_ipv4_tcp("10.0.0.88", "192.168.1.20", 33333, 80, _TCP_SYN, b"", 32)))

    # 7. Port Scan (Zero-Payload Nmap SYN/RST on Port 445 -> Triggers Fallback!)
    t = t0 + 155.0
    frames.append((t, _build_eth_ipv4_tcp("10.0.0.77", "192.168.1.40", 40001, 445, _TCP_SYN, b"", 32)))
    frames.append((t + 0.0005, _build_eth_ipv4_tcp("192.168.1.40", "10.0.0.77", 445, 40001, _TCP_RST | _TCP_ACK, b"", 32)))
    frames.append((t + 0.0012, _build_eth_ipv4_tcp("10.0.0.77", "192.168.1.40", 40001, 445, _TCP_RST, b"", 32)))

    # 8. ICMP Flood (Zero-Payload High-Rate Echo Requests -> Triggers Fallback!)
    t = t0 + 160.0
    for i in range(150):
        frames.append((t + i * 0.0003, _build_eth_ipv4_icmp("10.0.0.66", "192.168.1.15")))

    # 9. UDP Flood (High-Rate Small UDP Datagrams on Port 5353)
    udp_pay = bytes.fromhex("deadbeef00112233445566778899aabb" * 2)
    t = t0 + 165.0
    for i in range(110):
        frames.append((t + i * 0.0007, _build_eth_ipv4_udp("10.0.0.55", "192.168.1.50", 54321, 5353, udp_pay)))

    # 10. ARP Spoofing (Layer-2 Unsolicited ARP Replies -> Triggers Fallback!)
    t = t0 + 170.0
    for i in range(3):
        frames.append((t + i * 0.002, _build_eth_arp("192.168.1.1", "192.168.1.20")))
    frames.append((t + 0.005, _build_eth_arp("192.168.1.20", "192.168.1.1")))

    return pack_frames_to_pcap(frames, linktype=DLT_EN10MB)
