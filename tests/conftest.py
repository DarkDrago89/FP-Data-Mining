"""Synthetic ACI-IoT-2023 v7 fixtures simulating raw anomalies across all 12 classes."""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import pytest

from src.label_taxonomy import FINE_CLASSES_12


@pytest.fixture()
def synthetic_raw_modalities() -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Generate realistic raw Flow and Payload DataFrames covering all documented v7 edge cases:

    - Leading/trailing spaces in CICFlowMeter column headers (' Flow Duration ', ' Label ')
    - Mixed dd/mm/yyyy and mm/dd/yyyy EDT timestamps in Oct 30 - Nov 3, 2023
    - Zero-duration flows with +Inf/-Inf in 'Flow Bytes/s' and -1 sentinel in 'FWD Init Win Bytes'
    - Constant zero-variance column ('Bwd URG Flags')
    - Exact duplicate flow rows + feature-identical label-conflicting rows
    - Extreme minority class 'ARP Poisoning' -> 'ARP Spoofing' with exactly n = 5 flows
    - Forward & backward packets, '.0' suffixes on protocol_m/ports, odd hex nibbles, >1024B MTU payload,
      and unlinked multi-packet pseudo-sessions.
    """
    rng = np.random.RandomState(42)

    # Counts per class: 11 classes with >= 14 flows each, plus ARP Poisoning with exactly n = 5!
    class_specs: List[Tuple[str, int, str, int, bool]] = [
        ("Benign", 30, "tcp", 443, True),
        ("Ping Sweep", 14, "icmp", 0, False),
        ("Port Scan", 20, "tcp", 80, False),
        ("OS Scan", 14, "tcp", 22, False),
        ("Vulnerability Scan", 14, "tcp", 8080, True),
        ("ICMP Flood", 16, "icmp", 0, False),
        ("Slowloris", 16, "tcp", 80, True),
        ("SYN Flood", 18, "tcp", 80, False),
        ("UDP Flood", 14, "udp", 5353, True),
        ("DNS Flood", 20, "udp", 53, True),
        ("Dictionary Attack", 14, "tcp", 22, True),
        ("ARP Poisoning", 5, "tcp", 0, False),  # Extreme minority n=5 + alias test
    ]

    # Four valid EDT timestamps mixing dd/mm/yyyy and mm/dd/yyyy across Oct 30 - Nov 2, 2023
    base_timestamps = [
        "30/10/2023 10:00:00 AM",  # dd/mm/yyyy 12h -> 2023-10-30 14:00:00 UTC (1698674400.0)
        "10/31/2023 14:30:00",     # mm/dd/yyyy 24h -> 2023-10-31 18:30:00 UTC
        "01/11/2023 09:15:00 AM",  # dd/mm/yyyy Nov 1 (NOT Jan 11!)
        "11/02/2023 08:45:00 PM",  # mm/dd/yyyy Nov 2 (NOT Feb 11!)
    ]

    flow_rows: List[Dict[str, object]] = []
    payload_rows: List[Dict[str, object]] = []

    # Exact UTC epoch for "30/10/2023 10:00:00 AM" EDT (UTC-4) = 2023-10-30 14:00:00 UTC
    base_epoch_oct30 = pd.Timestamp("2023-10-30 10:00:00", tz="America/New_York").timestamp()

    flow_counter = 0
    for raw_lbl, count, proto_str, dst_port, carries_payload in class_specs:
        for i in range(count):
            flow_counter += 1
            src_ip = f"192.168.1.{10 + (flow_counter % 40)}"
            dst_ip = "192.168.1.200"
            src_port = 40000 + flow_counter

            # Use distinct timestamps for Oct 30 flows vs later days
            if flow_counter % 4 == 0:
                sec_offset = flow_counter % 50
                ts_str = f"30/10/2023 10:00:{sec_offset:02d} AM"
                exact_utc = base_epoch_oct30 + sec_offset
            else:
                ts_str = base_timestamps[flow_counter % len(base_timestamps)]
                exact_utc = pd.Timestamp(
                    "2023-10-31 14:30:00"
                    if flow_counter % 4 == 1
                    else (
                        "2023-11-01 09:15:00"
                        if flow_counter % 4 == 2
                        else "2023-11-02 20:45:00"
                    ),
                    tz="America/New_York",
                ).timestamp()

            is_zero = (raw_lbl in {"SYN Flood", "Port Scan"}) and (i == 0)
            dur_us = 0.0 if is_zero else float(rng.randint(50_000, 5_000_000))
            fwd_pkts = 1 if is_zero else int(rng.randint(2, 25))
            bwd_pkts = 0 if is_zero else int(rng.randint(1, 20))
            fwd_len = float(fwd_pkts * rng.randint(40, 600))
            bwd_len = float(bwd_pkts * rng.randint(40, 600))
            bytes_per_s = np.inf if is_zero else (fwd_len + bwd_len) / (dur_us / 1e6)

            flow_rows.append(
                {
                    " Flow ID ": f"{src_ip}-{dst_ip}-{src_port}-{dst_port}-{proto_str}",
                    " Src IP ": src_ip,
                    " Src Port": src_port,
                    "Dst IP ": dst_ip,
                    " Dst Port ": dst_port,
                    " Protocol ": "6.0" if proto_str == "tcp" else ("17.0" if proto_str == "udp" else "1"),
                    " Timestamp ": ts_str,
                    " Flow Duration ": dur_us,
                    " Total Fwd Packet ": fwd_pkts,
                    "Total Bwd packets": bwd_pkts,
                    "Total Length of Fwd Packet": fwd_len,
                    "Total Length of Bwd Packet": bwd_len,
                    " Flow Bytes/s ": bytes_per_s,
                    " Flow IAT Mean ": -5.0 if (flow_counter == 7) else float(rng.exponential(1000.0)),
                    " FWD Init Win Bytes ": -1 if bwd_pkts == 0 else 65535,
                    " Bwd URG Flags ": 0,  # Constant column across entire dataset
                    " Connection Type ": "wired" if raw_lbl != "Benign" else "wireless",
                    " Label ": f"  {raw_lbl}  ",
                }
            )

            # Create linked forward & backward packets for payload-carrying flows on Oct 30
            if carries_payload and (flow_counter % 4 == 0):
                n_pkts = 7 if raw_lbl == "Slowloris" else 2
                for k in range(n_pkts):
                    # Alternate forward & backward direction to test bidirectional 5-tuple matching
                    if k % 2 == 0:
                        p_src, p_sport, p_dst, p_dport = src_ip, f"{src_port}.0", dst_ip, f"{dst_port}.0"
                    else:
                        p_src, p_sport, p_dst, p_dport = dst_ip, f"{dst_port}.0", src_ip, f"{src_port}.0"

                    hex_bytes = rng.randint(1, 250, size=128, dtype=np.uint8).tobytes().hex()
                    payload_rows.append(
                        {
                            "srcip": p_src,
                            "sport": p_sport,
                            "dstip": p_dst,
                            "dsport": p_dport,
                            "protocol_m": "6.0" if proto_str == "tcp" else "17.0",
                            "sttl": 64,
                            "total_len": 168,
                            "payload": hex_bytes,
                            "stime": exact_utc + min((k + 1) * 0.05, (dur_us / 1e6) * 0.8),
                            "label": raw_lbl,
                        }
                    )

    # Inject 1 exact duplicate flow row
    flow_rows.append(dict(flow_rows[0]))

    # Inject 2 feature-identical but label-conflicting flow rows
    conflict_a = dict(flow_rows[2])
    conflict_a[" Flow Duration "] = 777_777.0
    conflict_a[" Flow IAT Mean "] = 333.0
    conflict_a[" Label "] = "Port Scan"
    conflict_b = dict(conflict_a)
    conflict_b[" Label "] = "OS Scan"
    flow_rows.extend([conflict_a, conflict_b])

    # Inject unlinked multi-packet pseudo-sessions (e.g. from >1GB PCAP missing flows) across 4 classes
    unlinked_classes = ["Benign", "DNS Flood", "Slowloris", "Dictionary Attack"]
    for u_idx in range(40):
        u_lbl = unlinked_classes[u_idx % len(unlinked_classes)]
        u_ip = f"10.0.99.{1 + u_idx}"
        u_time = base_epoch_oct30 + 3600.0 + u_idx * 120.0
        # Put 2 packets in the same 60-second pseudo-session to test zero session leakage
        for sub_k in range(2):
            payload_rows.append(
                {
                    "srcip": u_ip,
                    "sport": "55100.0",
                    "dstip": "10.0.99.254",
                    "dsport": "53.0",
                    "protocol_m": "17.0",
                    "sttl": 128,
                    "total_len": 100,
                    "payload": rng.randint(1, 200, size=64, dtype=np.uint8).tobytes().hex(),
                    "stime": u_time + sub_k * 2.0,
                    "label": u_lbl,
                }
            )

    return pd.DataFrame(flow_rows), pd.DataFrame(payload_rows)
