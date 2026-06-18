"""
=============================================================================
  GSK / Nuvalent — Oncology MoA Tagging  |  Streamlit Web Demo
  Full Pipeline: Ingestion → L3 Synthesis → Gate → HITL → Evaluator
  Mode: MOCK (no API key needed — expert pre-filled tags)
=============================================================================
  REQUIREMENTS:
      pip install streamlit langgraph pandas

  RUN LOCALLY:
      python -m streamlit run moa_tagging_app.py

  DEPLOY (free shareable link):
      1. Push this file to a GitHub repo (public or private)
      2. Go to https://share.streamlit.io → "New app" → pick your repo
      3. Set Main file path: moa_tagging_app.py
      4. Click Deploy → share the URL
=============================================================================
"""

import time, json
from datetime import datetime
from typing import TypedDict, Optional
import streamlit as st
import pandas as pd
from langgraph.graph import StateGraph, END

# ─────────────────────────────────────────────────────────────────────────────
#  PAGE CONFIG
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="MoA Tagging Demo — GSK / Nuvalent",
    page_icon="🧬",
    layout="wide",
)

st.markdown("""
<style>
  .block-container { padding-top: 1.5rem; }
  .stDataFrame { font-size: 13px; }
  .drug-card {
    background: #f8f9fa; border-radius: 10px;
    padding: 14px 18px; margin-bottom: 10px;
    border-left: 4px solid #4a90d9;
  }
  .drug-card:hover { background: #eef4fc; cursor: pointer; }
  .pill {
    display: inline-block; padding: 2px 10px; border-radius: 12px;
    font-size: 12px; font-weight: 600; margin: 2px;
  }
  .sme  { background: #f3e5f5; color: #6a1b9a; }
  .auto { background: #e8f5e9; color: #1b5e20; }
  .t1   { background: #e3f2fd; color: #0d47a1; }
  .t3   { background: #fff3e0; color: #bf360c; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
#  DRUG CORPUS
# ─────────────────────────────────────────────────────────────────────────────
DRUG_CORPUS = [
    {
        "drug_name": "Zidesamtinib",
        "brand": "NVL-520 (GSK / Nuvalent)",
        "source_tier": "T3",
        "dev_stage": "NDA filed (FDA review — PDUFA Sep 2026)",
        "indication": "ROS1+ NSCLC (1L and 2L+)",
        "raw_source_text": (
            "Macrocyclic small molecule designed using structure-based drug design "
            "to achieve high ROS1 selectivity. Covers G2032R solvent front resistance "
            "mutation. Enhanced CNS penetration vs crizotinib. "
            "Also active against NTRK1 and ALK (secondary). "
            "FDA Breakthrough Therapy Designation."
        ),
        "mock_llm_output": {
            "L1": "Small Molecule Kinase Inhibitor (SMKI) — Macrocyclic",
            "L2": "ROS1 (primary) · NTRK1, ALK (secondary)",
            "L3": "Next-gen ROS1 · Macrocyclic · CNS-penetrant · G2032R solvent-front coverage · High selectivity",
            "clinical_moa_tag": "ROS1 SMKI (Next-gen · macrocyclic · CNS-penetrant · G2032R coverage)",
            "self_conf": 0.72,
            "conf_rationale": "T3 source — PubMed + ClinicalTrials only, no FDA label yet. G2032R coverage confirmed in Cancer Discovery 2022 but single source.",
        },
        "gold_standard": {
            "L1": "Small Molecule Kinase Inhibitor (SMKI) — Macrocyclic",
            "L2": "ROS1 (primary) · NTRK1, ALK (secondary)",
            "L3": "Next-gen ROS1 · Macrocyclic · CNS-penetrant · G2032R solvent-front coverage · High selectivity",
            "clinical_moa_tag": "ROS1 SMKI (Next-gen · macrocyclic · CNS-penetrant · G2032R coverage)",
            "confidence_tier": "HIGH",
        },
        "novel_bispecific_flag": True,
    },
    {
        "drug_name": "Neladalkib",
        "brand": "NVL-655 (GSK / Nuvalent)",
        "source_tier": "T3",
        "dev_stage": "NDA filed (FDA review — PDUFA Nov 2026)",
        "indication": "ALK+ NSCLC (1L and 2L+ post-lorlatinib)",
        "raw_source_text": (
            "Macrocyclic structure-based design targeting ALK with high selectivity. "
            "Covers G1202R compound mutations and additional compound resistance variants "
            "that emerge after lorlatinib treatment. Enhanced CNS penetration. "
            "Designed to reduce off-target toxicity vs lorlatinib."
        ),
        "mock_llm_output": {
            "L1": "Small Molecule Kinase Inhibitor (SMKI) — Macrocyclic",
            "L2": "ALK (primary) — all mutation variants incl. EML4-ALK fusions",
            "L3": "Next-gen ALK · Macrocyclic · CNS-penetrant · G1202R compound mutation coverage · High selectivity",
            "clinical_moa_tag": "ALK SMKI (Next-gen · macrocyclic · CNS-penetrant · compound mutation coverage)",
            "self_conf": 0.68,
            "conf_rationale": "T3 source — Nature Medicine 2024 single paper. G1202R compound mutation coverage is the key BD differentiator but appears in limited sources.",
        },
        "gold_standard": {
            "L1": "Small Molecule Kinase Inhibitor (SMKI) — Macrocyclic",
            "L2": "ALK (primary) — all mutation variants incl. EML4-ALK fusions",
            "L3": "Next-gen ALK · Macrocyclic · CNS-penetrant · G1202R compound mutation coverage · High selectivity",
            "clinical_moa_tag": "ALK SMKI (Next-gen · macrocyclic · CNS-penetrant · compound mutation coverage)",
            "confidence_tier": "HIGH",
        },
        "novel_bispecific_flag": False,
    },
    {
        "drug_name": "Lorlatinib",
        "brand": "Lorbrena (Pfizer)",
        "source_tier": "T1",
        "dev_stage": "Launched (FDA approved 2021)",
        "indication": "ALK+ NSCLC (1L — CROWN trial)",
        "raw_source_text": (
            "Macrocyclic ATP-competitive kinase inhibitor. 3rd generation ALK/ROS1. "
            "Broadest approved mutation coverage including G1202R single mutation. "
            "CNS-penetrant. Does NOT cover G1202R compound mutations. "
            "Source: FDA Lorbrena Prescribing Information 2023."
        ),
        "mock_llm_output": {
            "L1": "Small Molecule Kinase Inhibitor (SMKI) — Macrocyclic",
            "L2": "ALK (primary) · ROS1 (secondary)",
            "L3": "3rd-gen ALK/ROS1 · Macrocyclic · CNS-penetrant · Broad single-mutation coverage · G1202R single-mutation active",
            "clinical_moa_tag": "ALK/ROS1 SMKI (3rd gen · macrocyclic · CNS-penetrant · broad single-mutation coverage)",
            "self_conf": 0.95,
            "conf_rationale": "T1 FDA label — multi-source agreement. Generation, scaffold, CNS penetration and mutation coverage all confirmed across label + CROWN trial NEJM 2020.",
        },
        "gold_standard": {
            "L1": "Small Molecule Kinase Inhibitor (SMKI) — Macrocyclic",
            "L2": "ALK (primary) · ROS1 (secondary)",
            "L3": "3rd-gen ALK/ROS1 · Macrocyclic · CNS-penetrant · Broad single-mutation coverage · G1202R single-mutation active",
            "clinical_moa_tag": "ALK/ROS1 SMKI (3rd gen · macrocyclic · CNS-penetrant · broad single-mutation coverage)",
            "confidence_tier": "HIGH",
        },
        "novel_bispecific_flag": False,
    },
    {
        "drug_name": "Crizotinib",
        "brand": "Xalkori (Pfizer)",
        "source_tier": "T1",
        "dev_stage": "Launched (FDA approved 2011)",
        "indication": "ALK+ NSCLC, ROS1+ NSCLC, MET exon 14 NSCLC",
        "raw_source_text": (
            "First-generation ALK/ROS1/MET inhibitor. Multi-kinase, not selective. "
            "No CNS penetration. Primary resistance via L1196M (ALK) and G2032R (ROS1). "
            "Source: FDA Xalkori Prescribing Information 2021."
        ),
        "mock_llm_output": {
            "L1": "Small Molecule Kinase Inhibitor (SMKI) — Non-macrocyclic (aminopyridine-based)",
            "L2": "ALK + ROS1 + MET (1st gen — multi-kinase, not selective)",
            "L3": "1st-gen ALK/ROS1/MET · Non-selective multi-kinase · NOT CNS-penetrant · Primary resistance L1196M / G2032R",
            "clinical_moa_tag": "ALK/ROS1/MET SMKI (1st gen · multi-kinase · NOT CNS-penetrant · primary resistance L1196M/G2032R)",
            "self_conf": 0.97,
            "conf_rationale": "T1 FDA label — highest confidence. All L3 fields confirmed across FDA label, PROFILE 1001 NEJM 2010.",
        },
        "gold_standard": {
            "L1": "Small Molecule Kinase Inhibitor (SMKI) — Non-macrocyclic (aminopyridine-based)",
            "L2": "ALK + ROS1 + MET (1st gen — multi-kinase, not selective)",
            "L3": "1st-gen ALK/ROS1/MET · Non-selective multi-kinase · NOT CNS-penetrant · Primary resistance L1196M / G2032R",
            "clinical_moa_tag": "ALK/ROS1/MET SMKI (1st gen · multi-kinase · NOT CNS-penetrant · primary resistance L1196M/G2032R)",
            "confidence_tier": "HIGH",
        },
        "novel_bispecific_flag": False,
    },
]

CORPUS_LOOKUP = {d["drug_name"].lower(): d for d in DRUG_CORPUS}

# ─────────────────────────────────────────────────────────────────────────────
#  LANGGRAPH STATE + NODES
# ─────────────────────────────────────────────────────────────────────────────
class DrugState(TypedDict):
    drug: dict
    L1: Optional[str]
    L2: Optional[str]
    L3: Optional[str]
    clinical_moa_tag: Optional[str]
    self_conf: Optional[float]
    gate_decision: Optional[str]
    gate_reason: Optional[str]
    sme_correction: Optional[str]
    final_tag: Optional[str]
    trace_log: list

CONF_THRESHOLDS = {"T1": 0.85, "T2": 0.70, "T3": 0.60}

def node_ingest(state: DrugState) -> DrugState:
    drug = state["drug"]
    tier_map = {"T1": "HIGH (FDA label)", "T2": "MEDIUM (CT.gov)", "T3": "PROVISIONAL (PubMed/ChEMBL)"}
    expected_conf = {"T1": 0.90, "T2": 0.70, "T3": 0.50}
    state["trace_log"].append({
        "span": "01_ingest",
        "timestamp": datetime.now().strftime("%H:%M:%S.%f")[:-3],
        "latency_ms": 3,
        "inputs": {"drug": drug["drug_name"]},
        "outputs": {
            "source_tier": drug["source_tier"],
            "expected_confidence": expected_conf[drug["source_tier"]],
            "tier_label": tier_map[drug["source_tier"]],
        },
    })
    return state

def node_l3_synthesis(state: DrugState) -> DrugState:
    drug = state["drug"]
    t0 = time.time()
    time.sleep(0.4)
    parsed = drug["mock_llm_output"]
    ms = int((time.time() - t0) * 1000)
    state["L1"] = parsed["L1"]
    state["L2"] = parsed["L2"]
    state["L3"] = parsed["L3"]
    state["clinical_moa_tag"] = parsed["clinical_moa_tag"]
    state["self_conf"] = parsed["self_conf"]
    state["trace_log"].append({
        "span": "02_l3_synthesis",
        "timestamp": datetime.now().strftime("%H:%M:%S.%f")[:-3],
        "latency_ms": ms,
        "inputs": {"drug": drug["drug_name"], "tier": drug["source_tier"]},
        "outputs": {"L3": parsed["L3"], "self_conf": parsed["self_conf"]},
    })
    return state

def node_gate(state: DrugState) -> DrugState:
    drug = state["drug"]
    t0 = time.time()
    tier = drug["source_tier"]
    self_conf = state.get("self_conf", 0.0)
    threshold = CONF_THRESHOLDS[tier]
    novel_flag = drug.get("novel_bispecific_flag", False)
    if novel_flag:
        decision = "SME_INTERRUPT"
        reason = "Novel bispecific / multi-target flag — deterministic SME override"
    elif self_conf >= threshold:
        decision = "AUTO_PASS"
        reason = f"self_conf {self_conf:.2f} ≥ threshold {threshold} for {tier}"
    else:
        decision = "SME_INTERRUPT"
        reason = f"self_conf {self_conf:.2f} < threshold {threshold} for {tier} — routes to SME queue"
    ms = int((time.time() - t0) * 1000) + 1
    state["gate_decision"] = decision
    state["gate_reason"] = reason
    state["trace_log"].append({
        "span": "03_gate",
        "timestamp": datetime.now().strftime("%H:%M:%S.%f")[:-3],
        "latency_ms": ms,
        "inputs": {"self_conf": self_conf, "tier": tier, "novel_flag": novel_flag},
        "outputs": {"decision": decision, "reason": reason},
    })
    return state

def node_hitl(state: DrugState) -> DrugState:
    state["sme_correction"] = None
    state["final_tag"] = state.get("clinical_moa_tag")
    state["trace_log"].append({
        "span": "04_hitl_interrupt",
        "timestamp": datetime.now().strftime("%H:%M:%S.%f")[:-3],
        "latency_ms": 1,
        "inputs": {"presented_tag": state.get("clinical_moa_tag")},
        "outputs": {"action": "SME_ACCEPTED (awaiting SME input)"},
    })
    return state

def node_autopass(state: DrugState) -> DrugState:
    state["final_tag"] = state.get("clinical_moa_tag")
    state["sme_correction"] = None
    state["trace_log"].append({
        "span": "05_auto_pass",
        "timestamp": datetime.now().strftime("%H:%M:%S.%f")[:-3],
        "latency_ms": 1,
        "inputs": {"self_conf": state.get("self_conf")},
        "outputs": {"final_tag": state["final_tag"]},
    })
    return state

def route_gate(state: DrugState) -> str:
    return "hitl" if state["gate_decision"] == "SME_INTERRUPT" else "autopass"

@st.cache_resource
def build_pipeline():
    g = StateGraph(DrugState)
    g.add_node("ingest",   node_ingest)
    g.add_node("l3_synth", node_l3_synthesis)
    g.add_node("gate",     node_gate)
    g.add_node("hitl",     node_hitl)
    g.add_node("autopass", node_autopass)
    g.set_entry_point("ingest")
    g.add_edge("ingest",   "l3_synth")
    g.add_edge("l3_synth", "gate")
    g.add_conditional_edges("gate", route_gate, {"hitl": "hitl", "autopass": "autopass"})
    g.add_edge("hitl",     END)
    g.add_edge("autopass", END)
    return g.compile()

# ─────────────────────────────────────────────────────────────────────────────
#  EVALUATOR
# ─────────────────────────────────────────────────────────────────────────────
def score_tag(predicted: str, gold: str):
    if not predicted or not gold:
        return 0.0, "MISSING"
    pred_tokens = set(predicted.lower().replace("·", " ").split())
    gold_tokens = set(gold.lower().replace("·", " ").split())
    if not gold_tokens:
        return 0.0, "EMPTY_GOLD"
    score = len(pred_tokens & gold_tokens) / len(gold_tokens)
    label = "✅ PASS" if score >= 0.6 else ("⚠️ PARTIAL" if score >= 0.3 else "❌ FAIL")
    return round(score, 2), label

# ─────────────────────────────────────────────────────────────────────────────
#  UI HELPERS
# ─────────────────────────────────────────────────────────────────────────────
def gate_badge(decision):
    if decision == "SME_INTERRUPT":
        return "🟣 SME_INTERRUPT"
    return "🟢 AUTO_PASS"

def conf_bar(val):
    pct = int(val * 100)
    color = "#4caf50" if val >= 0.85 else ("#ff9800" if val >= 0.60 else "#f44336")
    return f"""
    <div style="background:#eee;border-radius:6px;height:10px;width:100%;margin-top:4px;">
      <div style="width:{pct}%;background:{color};height:10px;border-radius:6px;"></div>
    </div>
    <small style="color:{color};font-weight:600;">{pct}% confidence</small>
    """

def run_single(drug):
    pipeline = build_pipeline()
    initial_state: DrugState = {
        "drug": drug,
        "L1": None, "L2": None, "L3": None,
        "clinical_moa_tag": None, "self_conf": None,
        "gate_decision": None, "gate_reason": None,
        "sme_correction": None, "final_tag": None,
        "trace_log": [],
    }
    return pipeline.invoke(initial_state)

# ─────────────────────────────────────────────────────────────────────────────
#  MAIN APP
# ─────────────────────────────────────────────────────────────────────────────
st.title("🧬 GSK / Nuvalent — Oncology MoA Tagging")
st.caption("Agentic Ops Demo  ·  LangGraph Pipeline  ·  Simulated LangSmith Tracing  ·  **MOCK mode** (no API key needed)")

st.markdown("""
> **Pipeline:** Ingestion → L3 Synthesis Agent → Deterministic Gate → HITL Interrupt → Evaluator  
> T1 drugs (FDA label) → 🟢 **AUTO_PASS** · T3 drugs (PubMed only) or novel targets → 🟣 **SME_INTERRUPT**
""")

st.divider()

# ── Drug Search Box ──────────────────────────────────────────────────────────
st.subheader("🔎 Search a Drug")

col_input, col_btn = st.columns([4, 1])
with col_input:
    drug_input = st.text_input(
        "Enter drug name",
        placeholder="e.g. Lorlatinib, Crizotinib, Zidesamtinib, Neladalkib",
        label_visibility="collapsed"
    )
with col_btn:
    search_btn = st.button("▶  Run", type="primary", use_container_width=True)

# Available drugs hint
st.caption(f"Available in this demo: **{', '.join(d['drug_name'] for d in DRUG_CORPUS)}**")

# ── Handle Search ────────────────────────────────────────────────────────────
if search_btn and drug_input:
    matched = CORPUS_LOOKUP.get(drug_input.strip().lower())

    if not matched:
        st.error(
            f"❌ **'{drug_input}'** is not in the demo corpus.  \n"
            f"Available drugs: **Zidesamtinib, Neladalkib, Lorlatinib, Crizotinib**"
        )
        st.stop()

    with st.spinner(f"Running pipeline for {matched['drug_name']}…"):
        state = run_single(matched)

    st.session_state["last_drug"]  = matched
    st.session_state["last_state"] = state

# ── Show Result ───────────────────────────────────────────────────────────────
if "last_state" in st.session_state:
    drug  = st.session_state["last_drug"]
    state = st.session_state["last_state"]
    gate  = state.get("gate_decision", "—")

    st.divider()
    st.subheader(f"Results — {drug['drug_name']}")

    # Drug metadata strip
    m1, m2, m3, m4 = st.columns(4)
    m1.markdown(f"**Brand**  \n{drug['brand']}")
    m2.markdown(f"**Source Tier**  \n`{drug['source_tier']}`")
    m3.markdown(f"**Dev Stage**  \n{drug['dev_stage']}")
    m4.markdown(f"**Indication**  \n{drug['indication']}")

    st.divider()

    # ── Pipeline Output ───────────────────────────────────────────────────────
    tab1, tab2, tab3 = st.tabs(["📋 Pipeline Output", "🔍 LangSmith Trace", "📊 Evaluator"])

    with tab1:
        c1, c2, c3 = st.columns([2, 2, 1])
        with c1:
            st.markdown(f"**L1 — Therapeutic Modality**")
            st.info(state.get("L1", "—"))
            st.markdown(f"**L2 — Biological Target**")
            st.info(state.get("L2", "—"))
        with c2:
            st.markdown(f"**L3 — Mechanism Class**")
            st.info(state.get("L3", "—"))
            st.markdown(f"**Clinical MoA Tag**")
            st.success(f"`{state.get('clinical_moa_tag', '—')}`")
        with c3:
            st.markdown("**Confidence**")
            st.markdown(conf_bar(state.get("self_conf", 0)), unsafe_allow_html=True)
            st.markdown(f"**Gate Decision**")
            if gate == "SME_INTERRUPT":
                st.warning(gate_badge(gate))
            else:
                st.success(gate_badge(gate))

        # Gate reason
        st.markdown(f"**Gate reason:** {state.get('gate_reason', '—')}")

        # SME correction box (only if SME_INTERRUPT)
        if gate == "SME_INTERRUPT":
            st.divider()
            st.markdown("🟣 **SME Review Required** — review the pipeline tag below and correct if needed.")
            correction = st.text_input(
                "SME Correction (leave blank to accept pipeline tag):",
                key="sme_correction_input",
                placeholder="Type a corrected MoA tag here…"
            )
            if correction:
                state["sme_correction"] = correction
                state["final_tag"] = correction
                st.success(f"✏️ Correction saved: `{correction}`")
            else:
                st.caption("No correction entered — pipeline tag will be used as final tag.")

        st.divider()
        st.markdown(f"**Final Tag:** `{state.get('final_tag', '—')}`")

    # ── LangSmith Trace ───────────────────────────────────────────────────────
    with tab2:
        st.subheader(f"🔍 Execution Trace — {drug['drug_name']}")
        rows = []
        for s in state["trace_log"]:
            key_out = str(next(iter(s["outputs"].values()), "—"))[:120]
            rows.append({
                "Span": s["span"],
                "Timestamp": s["timestamp"],
                "Latency (ms)": s["latency_ms"],
                "Key Output": key_out,
            })
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    # ── Evaluator ─────────────────────────────────────────────────────────────
    with tab3:
        gold = drug["gold_standard"]
        l3_score,  l3_label  = score_tag(state.get("L3", ""),        gold["L3"])
        tag_score, tag_label = score_tag(state.get("final_tag", ""), gold["clinical_moa_tag"])

        e1, e2 = st.columns(2)
        e1.metric("L3 Score vs Gold", f"{l3_label} ({l3_score})")
        e2.metric("Tag Score vs Gold", f"{tag_label} ({tag_score})")

        st.markdown("**Pipeline L3**")
        st.code(state.get("L3", "—"))
        st.markdown("**Gold Standard L3**")
        st.code(gold["L3"])

        st.markdown("**Pipeline MoA Tag**")
        st.code(state.get("final_tag", "—"))
        st.markdown("**Gold Standard MoA Tag**")
        st.code(gold["clinical_moa_tag"])

        st.caption("Scoring: token-overlap vs Gold Standard · ✅ PASS ≥ 60% · ⚠️ PARTIAL ≥ 30% · ❌ FAIL < 30%")

        # Download
        annotated = {
            "drug_name":        drug["drug_name"],
            "brand":            drug["brand"],
            "source_tier":      drug["source_tier"],
            "gate_decision":    state.get("gate_decision"),
            "gate_reason":      state.get("gate_reason"),
            "pipeline_L1":      state.get("L1"),
            "pipeline_L2":      state.get("L2"),
            "pipeline_L3":      state.get("L3"),
            "pipeline_moa_tag": state.get("clinical_moa_tag"),
            "self_conf":        state.get("self_conf"),
            "sme_correction":   state.get("sme_correction"),
            "final_tag":        state.get("final_tag"),
            "gold_L3":          gold["L3"],
            "gold_moa_tag":     gold["clinical_moa_tag"],
            "l3_overlap_score": l3_score,
            "tag_overlap_score":tag_score,
            "annotation_ts":    datetime.now().isoformat(),
        }
        st.download_button(
            "⬇️ Download result as JSON",
            data=json.dumps(annotated, indent=2),
            file_name=f"{drug['drug_name']}_annotated.json",
            mime="application/json",
        )

else:
    # Landing state — show available drugs as cards
    st.markdown("### Available drugs in this demo")
    cols = st.columns(4)
    for i, drug in enumerate(DRUG_CORPUS):
        tier_color = "#0d47a1" if drug["source_tier"] == "T1" else "#bf360c"
        with cols[i]:
            st.markdown(f"""
            <div class="drug-card">
              <strong>{drug['drug_name']}</strong><br>
              <small>{drug['brand']}</small><br><br>
              <span style="color:{tier_color};font-weight:600;">{drug['source_tier']}</span>
              &nbsp;·&nbsp; <small>{drug['indication']}</small><br>
              <small style="color:#666;">{drug['dev_stage']}</small>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("---")
    cols2 = st.columns(5)
    cols2[0].info("**Node 1**\nIngestion + source tier stamping")
    cols2[1].info("**Node 2**\nL3 Synthesis Agent")
    cols2[2].info("**Node 3**\nDeterministic Gate")
    cols2[3].warning("**Node 4**\nHITL Interrupt")
    cols2[4].success("**Node 5**\nAuto-pass")
