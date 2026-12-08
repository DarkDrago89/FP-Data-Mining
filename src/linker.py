"""
linker.py — Stage P3: Matching Packets to Their Parent Flows
============================================================
How cross-modal alignment works:
  1. Build a 'canonical bidirectional 5-tuple' so packets going A -> B and B -> A
     share the exact same connection key.
  2. For each packet, search ONLY flows with the same 5-tuple whose time range
     [t_start - 1s, t_end + 1s] covers the packet timestamp `stime`.
  3. NEVER look at the `Label` column while matching (anti-leakage rule!).
  4. After matching, audit linkage rates and label agreement for the report.
"""

import numpy as np
import pandas as pd

from src.config import LINK_DELTA_SEC
from src.flow_cleaner import normalize_protocol_series


def build_canonical_5tuple_series(ip_a, port_a, ip_b, port_b, proto):
    """Create a bidirectional key '(smaller_endpoint <-> larger_endpoint | proto)'."""
    ips_a = ip_a.astype(str).str.strip().tolist()
    ips_b = ip_b.astype(str).str.strip().tolist()
    ports_a = pd.to_numeric(port_a, errors="coerce").fillna(0).round().astype(int).tolist()
    ports_b = pd.to_numeric(port_b, errors="coerce").fillna(0).round().astype(int).tolist()
    protos = normalize_protocol_series(proto).tolist()

    canonical_keys = []
    for src_ip, src_port, dst_ip, dst_port, proto_num in zip(ips_a, ports_a, ips_b, ports_b, protos):
        # ICMP (proto == 1) does not use ports, so normalize both ports to 0
        if proto_num == 1 or src_port < 0 or dst_port < 0:
            src_port, dst_port = 0, 0

        endpoint_1 = (src_ip, src_port)
        endpoint_2 = (dst_ip, dst_port)

        if endpoint_1 <= endpoint_2:
            key = f"{endpoint_1[0]}:{endpoint_1[1]}<->{endpoint_2[0]}:{endpoint_2[1]}|{proto_num}"
        else:
            key = f"{endpoint_2[0]}:{endpoint_2[1]}<->{endpoint_1[0]}:{endpoint_1[1]}|{proto_num}"
        canonical_keys.append(key)

    return pd.Series(canonical_keys, index=ip_a.index, dtype="object")


def _build_flow_lookup_by_5tuple(flows_df):
    """Group flows by 5-tuple and sort each group by start time for fast binary search."""
    lookup = {}
    for key, group in flows_df.groupby("key_canon_str", sort=False):
        group_sorted = group.sort_values("t_start_utc", kind="mergesort")
        starts = group_sorted["t_start_utc"].to_numpy(dtype=np.float64)
        ends = group_sorted["t_end_utc"].to_numpy(dtype=np.float64)
        uids = group_sorted["flow_uid"].to_numpy(dtype=np.int32)
        # Running maximum of end times lets us stop scanning backwards early
        running_max_end = np.maximum.accumulate(ends)
        lookup[str(key)] = (starts, ends, running_max_end, uids)
    return lookup


def _find_best_flow_for_packet(pkt_time, flow_group, delta_sec):
    """Find the best matching flow_uid for one packet timestamp, or -1 if none matches."""
    starts, ends, running_max_end, uids = flow_group

    # Binary search: find all flows that started before (pkt_time + delta_sec)
    right_idx = int(np.searchsorted(starts, pkt_time + delta_sec, side="right"))
    if right_idx == 0:
        return -1

    best_uid = -1
    best_score = None  # Lower tuple is better: (outside_strict_window, distance_to_start, flow_uid)

    # Walk backwards through candidate flows; stop as soon as no earlier flow can reach pkt_time
    for j in range(right_idx - 1, -1, -1):
        if running_max_end[j] + delta_sec < pkt_time:
            break

        if ends[j] + delta_sec >= pkt_time:
            # Prefer flows that strictly contain pkt_time (no tolerance needed)
            strictly_inside = (starts[j] <= pkt_time <= ends[j])
            outside_penalty = 0 if strictly_inside else 1
            start_distance = abs(pkt_time - float(starts[j]))
            candidate_uid = int(uids[j])

            score = (outside_penalty, start_distance, candidate_uid)
            if best_score is None or score < best_score:
                best_score = score
                best_uid = candidate_uid

    return best_uid


def link_packets_to_flows(flows_df, payload_meta_df, delta_sec=LINK_DELTA_SEC):
    """Link each packet in payload_meta_df to its matching flow_uid in flows_df (label-blind)."""
    flows = flows_df.copy()
    pkts = payload_meta_df.copy()

    # Step 1: Ensure both tables have canonical bidirectional 5-tuple keys
    if "key_canon_str" not in flows.columns:
        flows["key_canon_str"] = build_canonical_5tuple_series(
            flows["Src IP"], flows["Src Port"], flows["Dst IP"], flows["Dst Port"], flows["Protocol"]
        )
    if "key_canon_str" not in pkts.columns:
        pkts["key_canon_str"] = build_canonical_5tuple_series(
            pkts["srcip"], pkts["sport"], pkts["dstip"], pkts["dsport"], pkts["protocol_m"]
        )

    # Step 2: Index flows by 5-tuple and match every packet
    flow_lookup = _build_flow_lookup_by_5tuple(flows)
    matched_uids = np.full(len(pkts), -1, dtype=np.int32)

    pkt_keys = pkts["key_canon_str"].tolist()
    pkt_times = pkts["stime"].to_numpy(dtype=np.float64)

    for i, (key, pkt_time) in enumerate(zip(pkt_keys, pkt_times)):
        group = flow_lookup.get(str(key))
        if group is not None:
            matched_uids[i] = _find_best_flow_for_packet(pkt_time, group, delta_sec)

    pkts["flow_uid"] = matched_uids

    # Step 3: Number linked packets chronologically (0, 1, 2, ...) inside each flow
    pkts["pkt_order_in_flow"] = np.int32(-1)
    is_linked = pkts["flow_uid"] >= 0
    if is_linked.any():
        linked_sorted = pkts.loc[is_linked, ["flow_uid", "stime", "pkt_uid"]].sort_values(
            by=["flow_uid", "stime", "pkt_uid"], kind="mergesort"
        )
        pkts.loc[linked_sorted.index, "pkt_order_in_flow"] = (
            linked_sorted.groupby("flow_uid").cumcount().to_numpy(dtype=np.int32)
        )

    # Step 4: Add has_payload (0/1) and n_linked_pkts counts to the Flow table
    counts_per_flow = pkts.loc[is_linked, "flow_uid"].value_counts() if is_linked.any() else pd.Series(dtype=int)
    flows["n_linked_pkts"] = flows["flow_uid"].map(counts_per_flow).fillna(0).astype(np.int32)
    flows["has_payload"] = (flows["n_linked_pkts"] > 0).astype(np.int8)

    # Step 5: Compute diagnostic audit report (linkage rates & cross-modal label agreement)
    audit_report = _build_linkage_audit_report(flows, pkts, is_linked, delta_sec)
    return flows, pkts, audit_report


def _build_linkage_audit_report(flows, pkts, is_linked, delta_sec):
    """Summarize linkage coverage per class and how often Flow & Packet labels agree."""
    flow_by_class = {}
    if len(flows) > 0 and "label_12" in flows.columns:
        for cls_name, grp in flows.groupby("label_12"):
            n_total = len(grp)
            n_has = int(grp["has_payload"].sum())
            flow_by_class[str(cls_name)] = {
                "total_flows": n_total,
                "linked_flows": n_has,
                "linkage_rate": round(n_has / n_total, 6) if n_total > 0 else 0.0,
            }

    pkt_by_class = {}
    if len(pkts) > 0 and "label_12" in pkts.columns:
        for cls_name, grp in pkts.groupby("label_12"):
            n_total = len(grp)
            n_lnk = int((grp["flow_uid"] >= 0).sum())
            pkt_by_class[str(cls_name)] = {
                "total_packets": n_total,
                "linked_packets": n_lnk,
                "linkage_rate": round(n_lnk / n_total, 6) if n_total > 0 else 0.0,
            }

    n_linked_pkts = int(is_linked.sum())
    agreement_rate = 1.0
    mismatch_pairs = {}

    if n_linked_pkts > 0 and "label_12" in flows.columns and "label_12" in pkts.columns:
        flow_label_lookup = flows.set_index("flow_uid")["label_12"]
        linked_df = pkts.loc[is_linked, ["flow_uid", "label_12"]].copy()
        linked_df["flow_label_12"] = linked_df["flow_uid"].map(flow_label_lookup)

        same_label = linked_df["label_12"] == linked_df["flow_label_12"]
        agreement_rate = float(same_label.mean())

        if (~same_label).any():
            for (fl_lbl, pk_lbl), cnt in (
                linked_df.loc[~same_label].groupby(["flow_label_12", "label_12"]).size().items()
            ):
                mismatch_pairs[f"flow:{fl_lbl} != pkt:{pk_lbl}"] = int(cnt)

    return {
        "delta_sec": float(delta_sec),
        "total_flows": int(len(flows)),
        "linked_flows": int(flows["has_payload"].sum()),
        "overall_flow_linkage_rate": round(float(flows["has_payload"].mean()), 6) if len(flows) > 0 else 0.0,
        "total_packets": int(len(pkts)),
        "linked_packets": n_linked_pkts,
        "unlinked_packets": int(len(pkts) - n_linked_pkts),
        "overall_packet_linkage_rate": round(n_linked_pkts / len(pkts), 6) if len(pkts) > 0 else 0.0,
        "cross_modal_label_agreement_rate": round(agreement_rate, 6),
        "cross_modal_label_mismatch_pairs": mismatch_pairs,
        "flow_linkage_by_class": flow_by_class,
        "packet_linkage_by_class": pkt_by_class,
    }
