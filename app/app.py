"""
app.py — MultiFusion-IDS Interactive Dashboard (Scenario S6-C & PCAP Analyzer)
==============================================================================
Run locally:
    .venv\\Scripts\\Activate.ps1
    streamlit run app/app.py
"""

import sys
from pathlib import Path

# Ensure both app/ and repository root are importable when launched via `streamlit run app/app.py`
APP_DIR = Path(__file__).resolve().parent
REPO_ROOT = APP_DIR.parent
for path_entry in (str(APP_DIR), str(REPO_ROOT)):
    if path_entry not in sys.path:
        sys.path.insert(0, path_entry)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from demo_engine import (
    CURATED_SCENARIOS,
    DEMO_FLOW_FEATURES,
    OFFICIAL_S6_EFFICIENCY_TABLE,
    OFFICIAL_S6_TEST_TABLE,
    analyze_pcap_bytes,
    build_demo_models,
    predict_single_sample,
    resolve_models_dir,
)
from src.label_taxonomy import FINE_CLASSES_12, MACRO_CATEGORIES_5
from src.pcap_analyzer import extract_flows_from_pcap_bytes, generate_sample_iot_pcap_bytes

st.set_page_config(
    page_title="MultiFusion-IDS — IoT Intrusion Detection",
    layout="wide",
)


@st.cache_resource(show_spinner="Loading MultiFusion-IDS models and SHAP explainer...")
def get_models(force_demo=False):
    return build_demo_models(force_demo=force_demo)


SAMPLE_PCAP_DIR = APP_DIR / "sample_pcaps"


@st.cache_data(show_spinner=False)
def get_sample_catalog():
    """Sampel bawaan (10 flow campuran) + PCAP dummy per kelas dari app/sample_pcaps/."""
    catalog = {"sample_iot_multifusion.pcap": generate_sample_iot_pcap_bytes()}
    if SAMPLE_PCAP_DIR.exists():
        # campuran dulu, lalu per kelas (urut abjad)
        files = sorted(SAMPLE_PCAP_DIR.glob("*.pcap"), key=lambda f: (not f.stem.startswith("dummy_campuran"), f.name))
        for f in files:
            catalog[f.name] = f.read_bytes()
    return catalog


SCENARIO_DUMMY_PCAP = {
    "Slowloris": "dummy_slowloris.pcap",
    "DNS Flood": "dummy_dns_flood.pcap",
    "Dictionary Attack": "dummy_dictionary_attack.pcap",
    "Vulnerability Scan": "dummy_vulnerability_scan.pcap",
    "SYN Flood": "dummy_syn_flood.pcap",
    "Port Scan": "dummy_port_scan.pcap",
    "ICMP Flood": "dummy_icmp_flood.pcap",
    "Benign": "dummy_benign.pcap",
}

# 10 kolom simulator -> kolom CICFlowMeter yang dibaca model produksi (Idle Max tidak dipakai model deploy)
SIM_TO_CIC = {
    "Flow Duration (ms)": [("Flow Duration", 1000.0)],
    "Total Fwd Packets": [("Total Fwd Packet", 1.0), ("Subflow Fwd Packets", 1.0)],
    "Total Bwd Packets": [("Total Bwd packets", 1.0)],
    "Packet Length Min (B)": [("Packet Length Min", 1.0)],
    "Fwd Header Length (B)": [("Fwd Header Length", 1.0)],
    "SYN Flag Count": [("SYN Flag Count", 1.0)],
    "RST Flag Count": [("RST Flag Count", 1.0)],
    "PSH Flag Count": [("PSH Flag Count", 1.0)],
    "Dst Port": [("Dst Port", 1.0)],
}


@st.cache_data(show_spinner=False)
def get_reference_flow(scenario_name):
    """Flow pertama (1 baris, 89+ kolom CIC) + byte-freq P5c dari PCAP dummy kelas skenario; None bila tak ada."""
    fname = SCENARIO_DUMMY_PCAP.get(scenario_name.split(" — ")[0])
    if fname is None or not (SAMPLE_PCAP_DIR / fname).exists():
        return None
    flows_df, pooled_bf, _ = extract_flows_from_pcap_bytes((SAMPLE_PCAP_DIR / fname).read_bytes())
    if len(flows_df) == 0:
        return None
    return flows_df.iloc[[0]].reset_index(drop=True), pooled_bf[0]


def apply_simulator_overrides(ref_row, default_flow, custom_flow):
    """Salin flow referensi; hanya fitur yang DIUBAH pengguna yang menimpa kolom CIC terkait."""
    row = ref_row.copy()
    for name, default_val, new_val in zip(DEMO_FLOW_FEATURES, default_flow, custom_flow):
        row[name] = new_val
        if abs(new_val - default_val) > 1e-9:
            for cic_col, scale in SIM_TO_CIC.get(name, []):
                if cic_col in row.columns:
                    row[cic_col] = new_val * scale
    return row


def _render_payload_images(res, title_prefix=""):
    """Render 16x16 ByteStack-ID and 32x32 Spatial grayscale payload matrices."""
    if res["has_payload"] == 1:
        fig, axes = plt.subplots(1, 2, figsize=(7, 3.6))
        axes[0].imshow(res["parsed_payload"]["byte_freq_16x16"], cmap="gray", vmin=0, vmax=1)
        axes[0].set_title(f"{title_prefix}ByteStack-ID\n16x16 Byte Frequency")
        axes[0].axis("off")

        axes[1].imshow(res["parsed_payload"]["spatial_32x32"], cmap="gray", vmin=0, vmax=1)
        axes[1].set_title(f"{title_prefix}Spatial Raw Bytes\n32x32 (First 1024B)")
        axes[1].axis("off")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
        st.caption(
            "Brighter pixels in the 16x16 ByteStack-ID matrix indicate dominant byte frequencies across the full packet MTU."
        )
    else:
        st.info(
            "No application payload bytes present (`has_payload = 0`). Header-only traffic is routed to the Flow branch via Modality-Aware Fallback."
        )


def _render_xai_panels(res):
    """Render local TreeSHAP flow feature drivers and dominant payload byte statistics."""
    col_shap, col_byte = st.columns(2)

    with col_shap:
        shap_df = res["shap_df"].head(10).iloc[::-1]
        fig, ax = plt.subplots(figsize=(6.5, 4.2))
        colors = ["#c0392b" if v > 0 else "#2c5f8a" for v in shap_df["SHAP Contribution"]]
        ax.barh(shap_df["Feature"], shap_df["SHAP Contribution"], color=colors)
        ax.axvline(0, color="#333333", linewidth=0.8)
        ax.set_xlabel("SHAP Value (Impact on Predicted Class Log-Odds)")
        ax.set_title("Top Flow Feature Drivers (Red = Positive Contribution)")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
        st.dataframe(res["shap_df"].reset_index(drop=True), width="stretch", height=240)

    with col_byte:
        st.markdown("#### Dominant Payload Byte Distribution")
        top_b = res["parsed_payload"]["top_bytes"]
        if top_b:
            tb_df = pd.DataFrame(top_b)
            fig, ax = plt.subplots(figsize=(6.5, 4.2))
            ax.barh(tb_df["byte"][::-1], tb_df["norm_freq"][::-1], color="#2f6f4e")
            ax.set_xlabel("Packet-Normalized Byte Frequency (0.0 - 1.0)")
            ax.set_title("Top Byte Values (ByteStack-ID 16x16)")
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
            st.dataframe(tb_df, width="stretch", height=240)
        else:
            st.info(
                "No payload bytes to attribute; 100% of this prediction is driven by the Flow branch."
            )


def _render_pcap_analyzer_tab(models_bundle, mode_choice, alpha):
    """PCAP / PCAPNG uploader, batch detector, and per-flow XAI inspector."""
    st.subheader("Network Capture Analyzer (.pcap / .pcapng)")
    st.caption(
        "Decodes Ethernet/VLAN/Raw IP/Linux SLL frames (IPv4, IPv6, ARP, TCP, UDP, ICMP), "
        "aggregates canonical bidirectional 5-tuple flows, pools top-5 chronological packet payloads (Stage P5c), "
        "and runs MultiFusion-IDS inference with zero-payload fallback."
    )

    samples = get_sample_catalog()

    col_up, col_demo = st.columns([2.2, 1.0])
    with col_up:
        uploaded_file = st.file_uploader(
            "Upload a capture file (.pcap, .pcapng, .cap)",
            type=["pcap", "pcapng", "cap"],
        )

    with col_demo:
        st.markdown("**Sample Capture**")
        sample_names = list(samples.keys())
        # Production -> dummy campuran (bentuk flow ACI-IoT); Demo -> sampel bawaan (profil sintetis Demo)
        preferred = (
            "dummy_campuran_semua.pcap"
            if models_bundle.get("engine_mode") == "production"
            else "sample_iot_multifusion.pcap"
        )
        sample_name = st.selectbox(
            "Sample / dummy capture",
            sample_names,
            index=sample_names.index(preferred) if preferred in sample_names else 0,
            key=f"sample_choice_{models_bundle.get('engine_mode')}",
            help="File dummy_* meniru bentuk flow ACI-IoT-2023 per kelas (app/make_dummy_pcaps.py).",
        )
        sample_pcap_bytes = samples[sample_name]
        use_sample = st.checkbox(
            "Analyze selected sample",
            value=(uploaded_file is None),
        )
        st.download_button(
            label="Download sample .pcap",
            data=sample_pcap_bytes,
            file_name=sample_name,
            mime="application/vnd.tcpdump.pcap",
            width="stretch",
        )

    with st.expander("Parser Settings", expanded=False):
        p1, p2 = st.columns(2)
        idle_timeout_sec = p1.number_input(
            "Flow Idle Timeout (seconds)",
            min_value=5.0,
            max_value=600.0,
            value=120.0,
            step=10.0,
        )
        max_packets = p2.number_input(
            "Max Packets to Parse",
            min_value=500,
            max_value=500_000,
            value=100_000,
            step=5_000,
        )

    active_bytes = None
    active_name = ""
    if uploaded_file is not None:
        active_bytes = uploaded_file.getvalue()
        active_name = uploaded_file.name
    elif use_sample:
        active_bytes = sample_pcap_bytes
        active_name = sample_name

    if active_bytes is None:
        st.info("Upload a .pcap / .pcapng capture or enable the built-in IoT sample capture above.")
        return

    try:
        with st.spinner(f"Parsing packets and running inference on {active_name}..."):
            results_df, pooled_byte_freqs, stats = analyze_pcap_bytes(
                models_bundle,
                active_bytes,
                mode=mode_choice,
                alpha=alpha,
                idle_timeout_sec=float(idle_timeout_sec),
                max_packets=int(max_packets),
            )
    except ValueError as err:
        st.error(f"Failed to parse {active_name}: {err}")
        return

    if len(results_df) == 0:
        st.warning(
            f"Read {stats['total_frames']} frames from {active_name}, but no supported IPv4/IPv6/ARP flows were extracted "
            f"({stats['skipped_frames']} frames skipped)."
        )
        return

    st.caption(
        f"Source: `{active_name}` | Parsed {stats['parsed_packets']:,} packets into {stats['total_flows']:,} flows "
        f"in {stats['total_ms']:.1f} ms (parse: {stats['parse_ms']:.1f} ms, inference: {stats['infer_ms']:.1f} ms)."
    )

    # Summary KPI strip
    m1, m2, m3, m4, m5 = st.columns(5)
    alert_pct = (stats["alerts_count"] / max(1, stats["total_flows"])) * 100.0
    m1.metric("Packets Parsed", f"{stats['parsed_packets']:,}")
    m2.metric("Bidirectional Flows", f"{stats['total_flows']:,}")
    m3.metric(
        "Alerts Detected",
        f"{stats['alerts_count']:,}",
        delta=f"{alert_pct:.1f}% of flows",
        delta_color="inverse" if stats["alerts_count"] > 0 else "normal",
    )
    m4.metric("Payload Fused (Track A)", f"{stats['linked_flows']:,}")
    m5.metric("Zero-Payload Fallback", f"{stats['zero_payload_flows']:,}")

    # Distribution charts
    c_chart1, c_chart2 = st.columns(2)
    with c_chart1:
        st.markdown("#### Predicted Class Distribution (12 Fine Classes)")
        cls_counts = results_df["Predicted 12-Class"].value_counts()
        st.bar_chart(cls_counts, height=250)

    with c_chart2:
        st.markdown("#### Macro Category Distribution (5 Categories)")
        macro_counts = results_df["5-Class Category"].value_counts()
        st.bar_chart(macro_counts, height=250)

    # Filterable Flow Results Table
    st.divider()
    st.markdown("#### Extracted Flows and Detection Results")
    f1, f2, f3 = st.columns(3)
    status_filter = f1.selectbox("Status", ["All", "ALERT only", "SAFE only"])
    class_options = ["All"] + sorted(results_df["Predicted 12-Class"].unique().tolist())
    class_filter = f2.selectbox("Predicted Class", class_options)
    payload_filter = f3.selectbox(
        "Modality Routing",
        ["All", "With Payload (Fused)", "Zero-Payload (Fallback)"],
    )

    filtered_df = results_df.copy()
    if status_filter == "ALERT only":
        filtered_df = filtered_df[filtered_df["Status"] == "ALERT"]
    elif status_filter == "SAFE only":
        filtered_df = filtered_df[filtered_df["Status"] == "SAFE"]

    if class_filter != "All":
        filtered_df = filtered_df[filtered_df["Predicted 12-Class"] == class_filter]

    if payload_filter == "With Payload (Fused)":
        filtered_df = filtered_df[filtered_df["has_payload"] == 1]
    elif payload_filter == "Zero-Payload (Fallback)":
        filtered_df = filtered_df[filtered_df["has_payload"] == 0]

    display_cols = [
        "flow_id",
        "Status",
        "Predicted 12-Class",
        "5-Class Category",
        "Confidence",
        "Routing Mode",
        "src_ip",
        "src_port",
        "dst_ip",
        "dst_port",
        "protocol",
        "total_packets",
        "n_linked_pkts",
        "total_payload_bytes",
        "Flow Duration (ms)",
        "Idle Max (ms)",
        "SYN Flag Count",
        "RST Flag Count",
    ]
    st.dataframe(filtered_df[display_cols], width="stretch", hide_index=True, height=320)

    export_cols = display_cols + [c for c in DEMO_FLOW_FEATURES if c not in display_cols]
    csv_bytes = filtered_df[export_cols].to_csv(index=False).encode("utf-8")
    st.download_button(
        label=f"Export Filtered Results to CSV ({len(filtered_df)} flows)",
        data=csv_bytes,
        file_name=f"multifusion_report_{Path(active_name.split()[0]).stem}.csv",
        mime="text/csv",
    )

    # Single-Flow Inspector
    if len(filtered_df) > 0:
        st.divider()
        st.markdown("#### Flow Inspector (Payload Imaging and Local TreeSHAP)")

        flow_indices = filtered_df.index.tolist()

        def _format_flow_opt(row_idx):
            row = results_df.loc[row_idx]
            pay_txt = f"{int(row['total_payload_bytes'])}B payload" if row["has_payload"] == 1 else "0B (Fallback)"
            return (
                f"Flow #{int(row['flow_id'])} | [{row['Status']}] {row['Predicted 12-Class']} "
                f"({row['Confidence'] * 100:.1f}%) | {row['src_ip']}:{int(row['src_port'])} -> "
                f"{row['dst_ip']}:{int(row['dst_port'])} ({row['protocol']}, {int(row['total_packets'])} pkts, {pay_txt})"
            )

        selected_idx = st.selectbox(
            "Select flow to inspect",
            options=flow_indices,
            format_func=_format_flow_opt,
        )

        sel_row = results_df.loc[selected_idx]
        sel_flow_vec = [float(sel_row[col]) for col in DEMO_FLOW_FEATURES]
        sel_res = predict_single_sample(
            models_bundle,
            flow_vec=sel_flow_vec,
            hex_payload=sel_row["hex_payload"],
            mode=mode_choice,
            alpha=alpha,
            precomputed_byte_freq=pooled_byte_freqs[selected_idx],
            flow_row_df=results_df.loc[[selected_idx]],
        )

        d1, d2, d3, d4 = st.columns(4)
        is_atk = sel_res["pred_12_name"] != "Benign"
        d1.metric("Predicted 12-Class", sel_res["pred_12_name"], delta="ALERT" if is_atk else "SAFE", delta_color="inverse" if is_atk else "normal")
        d2.metric("5-Class Category", sel_res["pred_5_name"])
        d3.metric("Confidence", f"{sel_res['confidence'] * 100:.2f}%")
        d4.metric("Linked Payload Pkts (P5c)", f"{int(sel_row['n_linked_pkts'])} pkts ({int(sel_row['total_payload_bytes'])} B)")

        st.caption(f"Routing Path: {sel_res['route_label']}")

        col_p, col_i = st.columns([1.2, 1.0])
        with col_p:
            st.markdown("##### Branch Probability Comparison (12 Classes)")
            prob_df = pd.DataFrame({
                "Class": list(FINE_CLASSES_12),
                "Flow Branch": sel_res["p_flow"],
                "Payload Branch": sel_res["p_payload"],
                "Final Output": sel_res["p_final"],
            }).set_index("Class")
            st.bar_chart(prob_df, height=300)

        with col_i:
            st.markdown("##### Payload Grayscale Representations")
            _render_payload_images(sel_res, title_prefix="P5c ")

        st.markdown(f"##### Local TreeSHAP and Byte Attribution — Flow #{int(sel_row['flow_id'])} ({sel_res['pred_12_name']})")
        _render_xai_panels(sel_res)


def main():
    st.title("MultiFusion-IDS")
    st.caption(
        "Multimodal IoT Network Intrusion Detection — Kelompok 8, Departemen Teknik Informatika ITS | Dataset: ACI-IoT-2023"
    )

    force_demo = False
    if resolve_models_dir() is not None:
        with st.sidebar:
            engine_choice = st.radio(
                "Model Engine",
                ["Production (ACI-IoT-2023)", "Demo (synthetic profiles)"],
                help=(
                    "Production: LightGBM flow + RF payload yang dilatih pada ACI-IoT-2023 (tanpa kolom Idle bertimestamp). "
                    "Demo: model kecil yang dilatih pada profil trafik sintetis bawaan app; berguna untuk peragaan "
                    "karena PCAP/skenario sintetis berbeda distribusi dengan flow CICFlowMeter ACI-IoT."
                ),
            )
        force_demo = engine_choice.startswith("Demo")

    models_bundle = get_models(force_demo=force_demo)
    is_prod = models_bundle.get("engine_mode") == "production"

    # -------------------------------------------------------------------------
    # Sidebar Controls
    # -------------------------------------------------------------------------
    with st.sidebar:
        st.header("Inference Configuration")
        has_e2 = models_bundle.get("s5_e2_model") is not None
        if is_prod:
            st.caption(
                f"Active Models: ACI-IoT-2023 Production ({len(models_bundle['feature_names'])} flow features + 259-dim ByteStack Payload RF)"
            )
            if has_e2:
                mode_options = ["multifusion", "late_l2", "payload_only", "fast_lgbm"]
            else:
                # Tanpa model S5-E2, mode utama = Late Fusion L2 (alpha dari validasi) + fallback
                mode_options = ["multifusion", "payload_only", "fast_lgbm"]
            mode_labels = {
                "multifusion": (
                    "S5-H1 Early Fusion + Fallback (Primary)"
                    if has_e2
                    else "S5-L2 Late Fusion + Fallback (Primary)"
                ),
                "late_l2": "S5-L2 Late Soft Voting (Adjustable alpha)",
                "payload_only": "Payload-Only RF (ByteStack-ID 259-dim)",
                "fast_lgbm": "Fast Edge Mode (Flow LightGBM · 0.95 ms)",
            }
        else:
            st.caption("Active Models: Built-in Lightweight Baseline Engine")
            mode_options = ["multifusion", "payload_only", "fast_lgbm"]
            mode_labels = {
                "multifusion": "MultiFusion-IDS (Flow + Payload + Fallback)",
                "payload_only": "Payload-Only RF (ByteStack-ID + Fallback)",
                "fast_lgbm": "Fast Edge Mode (Flow LightGBM)",
            }

        mode_choice = st.radio(
            "Deployment Profile",
            options=mode_options,
            format_func=lambda m: mode_labels[m],
        )

        alpha_disabled = mode_choice not in ("multifusion", "late_l2") or (
            is_prod and has_e2 and mode_choice == "multifusion"
        )
        alpha = st.slider(
            "Late Fusion Flow Weight (alpha)",
            min_value=0.0,
            max_value=1.0,
            value=float(models_bundle.get("default_alpha", 0.59)),
            step=0.01,
            disabled=alpha_disabled,
            help="Flow vs. Payload weighting for Late Fusion S5-L2 (default from Validation tuning).",
        )

        st.divider()
        st.header("Manual Flow Simulator")
        scenario_name = st.selectbox("Reference Traffic Profile", list(CURATED_SCENARIOS.keys()))
        scenario = CURATED_SCENARIOS[scenario_name]
        st.caption(scenario["description"])

        # Production: mulai dari flow CICFlowMeter lengkap (89 fitur) hasil parsing PCAP dummy kelas ini,
        # bukan dari 10 angka saja — model produksi butuh header/window/IAT yang realistis.
        ref = get_reference_flow(scenario_name) if is_prod else None
        if ref is not None:
            ref_row, ref_bf = ref
            default_flow = [float(ref_row[c].iloc[0]) for c in DEMO_FLOW_FEATURES]
            default_hex = str(ref_row["hex_payload"].iloc[0])
            st.caption("Nilai awal = flow pertama dari `" + SCENARIO_DUMMY_PCAP[scenario_name.split(" — ")[0]] + "`.")
        else:
            default_flow, default_hex = list(scenario["flow"]), scenario["hex_payload"]
        key_tag = "prod" if ref is not None else "demo"

        with st.expander("Edit Flow Features and Hex Payload", expanded=False):
            custom_flow = []
            for idx, feat_name in enumerate(DEMO_FLOW_FEATURES):
                val = st.number_input(
                    feat_name,
                    min_value=0.0,
                    value=float(default_flow[idx]),
                    format="%.2f",
                    key=f"feat_{key_tag}_{scenario_name}_{idx}",
                )
                custom_flow.append(val)

            custom_hex = st.text_area(
                "Packet Payload (Hex String; leave blank for zero-payload fallback)",
                value=default_hex,
                height=110,
                key=f"hex_{key_tag}_{scenario_name}",
            )

    sim_kwargs = {}
    if ref is not None:
        sim_kwargs["flow_row_df"] = apply_simulator_overrides(ref_row, default_flow, custom_flow)
        if custom_hex.strip() == default_hex.strip():
            sim_kwargs["precomputed_byte_freq"] = ref_bf  # payload tak diubah: pakai pooling P5c asli
    res = predict_single_sample(
        models_bundle,
        flow_vec=custom_flow,
        hex_payload=custom_hex,
        mode=mode_choice,
        alpha=alpha,
        **sim_kwargs,
    )

    # -------------------------------------------------------------------------
    # Tabs
    # -------------------------------------------------------------------------
    tab_pcap, tab1, tab2, tab3 = st.tabs([
        "PCAP Analyzer",
        "Manual Flow Simulator",
        "Explainable AI (SHAP)",
        "S1-S6 Test Benchmarks",
    ])

    with tab_pcap:
        _render_pcap_analyzer_tab(models_bundle, mode_choice, alpha)

    with tab1:
        k1, k2, k3, k4 = st.columns(4)
        is_attack = res["pred_12_name"] != "Benign"
        k1.metric("Predicted 12-Class", res["pred_12_name"], delta="ALERT" if is_attack else "SAFE", delta_color="inverse" if is_attack else "normal")
        k2.metric("5-Class Macro Category", res["pred_5_name"])
        k3.metric("Confidence", f"{res['confidence'] * 100:.2f}%")
        k4.metric("Inference Latency", f"{res['latency_ms']:.2f} ms")

        if res["has_payload"] == 0:
            st.caption(f"Routing Path: {res['route_label']} (0 payload bytes).")
        else:
            st.caption(f"Routing Path: {res['route_label']} ({res['parsed_payload']['orig_len']} payload bytes parsed).")

        col_prob, col_img = st.columns([1.25, 1.0])

        with col_prob:
            st.subheader("Branch Probability Comparison (12 Fine Classes)")
            prob_df = pd.DataFrame({
                "Class": list(FINE_CLASSES_12),
                "Flow Branch": res["p_flow"],
                "Payload Branch": res["p_payload"],
                "Final Output": res["p_final"],
            }).set_index("Class")
            st.bar_chart(prob_df, height=340)

            st.subheader("5-Category Macro Probabilities")
            macro_df = pd.DataFrame({
                "Macro Category": list(MACRO_CATEGORIES_5),
                "Probability": res["p_macro_5"],
            }).set_index("Macro Category")
            st.bar_chart(macro_df, height=200)

        with col_img:
            st.subheader("Packet Payload Grayscale Representations")
            _render_payload_images(res)

    with tab2:
        st.subheader(f"Local TreeSHAP Explanation — {res['pred_12_name']}")
        _render_xai_panels(res)

        st.divider()
        st.markdown(
            "**S6-B Modality Transparency (`docs/S6.md`):** On payload-linked flows (Track A), Early Fusion (`S5-E2`) derives **95.2%** of its TreeSHAP attribution from Flow features and **4.7%** from Payload representations (peaking at 14.5% on Slowloris), while Late Fusion (`S5-L2`) retains explicit branch weights (**59% Flow / 41% Payload**)."
        )

    with tab3:
        st.subheader("Official Pre-Registered Test Set Results (`docs/S6.md`)")
        st.caption("Evaluated once on the locked 15% Test Set (176,274 flows, 55,211 packets; Track A = 5,506 linked flows).")
        st.dataframe(OFFICIAL_S6_TEST_TABLE, width="stretch", hide_index=True)

        st.markdown(
            """
            **Summary Findings:**
            - **Primary System (`S5-H1`):** Macro-F1 robust **0.9909**, 5-Class Macro-F1 **0.9987**, Benign FPR **0.50%**, ROC-AUC **0.99998**.
            - **Granularity (`S6-A`):** **0 intra-category errors** and **0 cross-attack-category errors**; all misclassifications occur strictly between `Benign` and `Attack`.
            - **Statistical Significance:** Flow stacking (`h_flow`) outperformed single LightGBM on per-sample accuracy (**52 vs 31** flows, McNemar `p = 0.028`) and reduced missed attacks (`86 -> 70`). On linked Test flows, multimodal `S5-H1` tied Flow-only (`1 rescued / 1 regressed`, `p = 1.00`) as Flow already approached ~99.9%.
            """
        )

        st.subheader("Deployment Efficiency Trade-Off (`S6-C`, CPU)")
        st.dataframe(OFFICIAL_S6_EFFICIENCY_TABLE, width="stretch", hide_index=True)


if __name__ == "__main__":
    main()
