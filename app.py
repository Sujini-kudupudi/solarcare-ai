from __future__ import annotations

import html
import io
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import streamlit as st

from src.config import AppConfig, get_config
from src.embeddings import get_embedder
from src.hybrid_search import HybridRetriever
from src.ingestion import IngestionService
from src.llm import answer_from_chunks
from src.reporting import build_report_pdf
from src.reranker import get_reranker
from src.utils import configure_logging, safe_filename
from src.vector_store import VectorStore

APP_TITLE = "SolarCare AI"
NAV_ITEMS = [
    ("Dashboard", ":material/dashboard:"),
    ("Documents", ":material/folder_open:"),
    ("Ask AI", ":material/chat:"),
    ("Compare", ":material/compare:"),
    ("Reports", ":material/description:"),
    ("Settings", ":material/settings:"),
]


# --------------------------------------------------------------------------- #
# Page setup
# --------------------------------------------------------------------------- #
st.set_page_config(
    page_title=APP_TITLE,
    page_icon="☀️",
    layout="wide",
    initial_sidebar_state="expanded",
)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def esc(value: Any) -> str:
    return html.escape(str(value if value is not None else ""))


def fmt_date(value: Any) -> str:
    text = str(value or "").strip()
    if not text:
        return "Not recorded"
    try:
        return datetime.fromisoformat(text.replace("Z", "+00:00")).strftime("%d %b %Y, %H:%M")
    except ValueError:
        return text[:19]


def tone_class(tone: str) -> str:
    return {
        "emerald": "tone-emerald",
        "navy": "tone-navy",
        "amber": "tone-amber",
        "red": "tone-red",
        "slate": "tone-slate",
    }.get(tone, "tone-slate")


def badge(label: str, tone: str = "slate") -> str:
    return f'<span class="badge {tone_class(tone)}">{esc(label)}</span>'


def empty_state(title: str, text: str, icon: str = "Search") -> str:
    return f"""
    <div class="empty-state">
      <div class="empty-icon">{esc(icon)}</div>
      <h3>{esc(title)}</h3>
      <p>{esc(text)}</p>
    </div>
    """


def notice(text: str, tone: str = "info") -> str:
    return f'<div class="notice notice-{tone}">{esc(text)}</div>'


def page_header(eyebrow: str, title: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="page-header">
          <div class="page-eyebrow">{esc(eyebrow)}</div>
          <h1>{esc(title)}</h1>
          <p>{esc(subtitle)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def inject_css() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

        :root {
            --navy: #0B1F3A;
            --navy-2: #102A4C;
            --emerald: #059669;
            --emerald-2: #10B981;
            --bg: #F5F7FA;
            --card: #FFFFFF;
            --border: #E2E8F0;
            --text: #0F172A;
            --muted: #64748B;
            --danger: #DC2626;
            --warning: #D97706;
        }

        html, body, [class*="css"] {
            font-family: "Inter", "Segoe UI", "Helvetica Neue", Arial, sans-serif;
        }

        .stApp {
            background: linear-gradient(180deg, #F5F7FA 0%, #EEF2F7 100%);
            color: var(--text);
        }

        .block-container {
            padding-top: 1.1rem;
            padding-bottom: 2.5rem;
            max-width: 1520px;
        }

        header[data-testid="stHeader"] {
            background: transparent;
        }

        [data-testid="stToolbar"] {
            display: none;
        }

        /* ---------------- Sidebar ---------------- */
        section[data-testid="stSidebar"] {
            background: linear-gradient(180deg, #0B1F3A 0%, #102A4C 100%);
            border-right: 1px solid rgba(255, 255, 255, 0.08);
        }

        section[data-testid="stSidebar"] > div {
            padding-top: 1.2rem;
        }

        section[data-testid="stSidebar"] * {
            color: #E2E8F0;
        }

        section[data-testid="stSidebar"] h1,
        section[data-testid="stSidebar"] h2,
        section[data-testid="stSidebar"] h3 {
            color: #FFFFFF;
        }

        .sidebar-brand {
            display: flex;
            align-items: center;
            gap: 0.85rem;
            padding: 0 0.35rem 1.2rem 0.35rem;
            border-bottom: 1px solid rgba(255, 255, 255, 0.1);
            margin-bottom: 1rem;
        }

        .sidebar-logo {
            width: 44px;
            height: 44px;
            border-radius: 12px;
            background: linear-gradient(135deg, #059669, #10B981);
            display: flex;
            align-items: center;
            justify-content: center;
            box-shadow: 0 8px 20px rgba(5, 150, 105, 0.35);
            flex-shrink: 0;
        }

        .sidebar-logo svg {
            width: 24px;
            height: 24px;
            fill: #FFFFFF;
        }

        .sidebar-brand-title {
            font-size: 1.05rem;
            font-weight: 800;
            color: #FFFFFF;
            line-height: 1.1;
        }

        .sidebar-brand-sub {
            font-size: 0.72rem;
            color: #94A3B8;
            margin-top: 0.15rem;
        }

        section[data-testid="stSidebar"] .stButton > button {
            width: 100%;
            justify-content: flex-start;
            background: transparent;
            color: #CBD5E1;
            border: 1px solid transparent;
            border-radius: 10px;
            font-weight: 600;
            padding: 0.62rem 0.85rem;
            margin-bottom: 0.25rem;
            transition: all 0.18s ease;
        }

        section[data-testid="stSidebar"] .stButton > button:hover {
            background: rgba(255, 255, 255, 0.08);
            color: #FFFFFF;
            border-color: rgba(255, 255, 255, 0.12);
            transform: translateX(2px);
        }

        section[data-testid="stSidebar"] .stButton > button[kind="primary"],
        section[data-testid="stSidebar"] button[data-testid="stBaseButton-primary"] {
            background: linear-gradient(135deg, #059669, #10B981);
            color: #FFFFFF;
            border-color: transparent;
            box-shadow: 0 8px 18px rgba(5, 150, 105, 0.28);
        }

        .sidebar-status {
            margin-top: 1rem;
            padding: 0.9rem;
            border-radius: 12px;
            background: rgba(255, 255, 255, 0.06);
            border: 1px solid rgba(255, 255, 255, 0.1);
        }

        .sidebar-status-row {
            display: flex;
            justify-content: space-between;
            align-items: center;
            font-size: 0.78rem;
            margin-bottom: 0.45rem;
        }

        .sidebar-status-row:last-child {
            margin-bottom: 0;
        }

        .sidebar-status-label {
            color: #94A3B8;
        }

        .metric-grid {
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 1rem;
            margin-bottom: 1rem;
        }

        @media (max-width: 1100px) {
            .metric-grid {
                grid-template-columns: repeat(2, minmax(0, 1fr));
            }
        }

        @media (max-width: 640px) {
            .metric-grid {
                grid-template-columns: 1fr;
            }
        }

        /* ---------------- Main components ---------------- */
        .page-header {
            margin-bottom: 1.35rem;
        }

        .page-eyebrow {
            color: var(--emerald);
            font-size: 0.72rem;
            font-weight: 800;
            letter-spacing: 0.12em;
            text-transform: uppercase;
            margin-bottom: 0.35rem;
        }

        .page-header h1 {
            color: var(--navy);
            font-size: 2rem;
            font-weight: 800;
            line-height: 1.1;
            margin: 0 0 0.35rem 0;
        }

        .page-header p {
            color: var(--muted);
            font-size: 0.98rem;
            margin: 0;
            max-width: 980px;
        }

        .metric-card {
            background: var(--card);
            border: 1px solid var(--border);
            border-radius: 16px;
            padding: 1rem;
            display: flex;
            gap: 0.9rem;
            align-items: center;
            box-shadow: 0 10px 24px rgba(15, 23, 42, 0.05);
            min-height: 96px;
        }

        .metric-icon {
            width: 46px;
            height: 46px;
            border-radius: 13px;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 0.82rem;
            font-weight: 800;
            flex-shrink: 0;
        }

        .metric-label {
            color: var(--muted);
            font-size: 0.76rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.05em;
        }

        .metric-value {
            color: var(--navy);
            font-size: 1.55rem;
            font-weight: 800;
            line-height: 1.1;
            margin: 0.15rem 0;
        }

        .metric-hint {
            color: var(--muted);
            font-size: 0.78rem;
        }

        .sc-card {
            background: var(--card);
            border: 1px solid var(--border);
            border-radius: 16px;
            padding: 1.15rem 1.25rem;
            box-shadow: 0 10px 24px rgba(15, 23, 42, 0.05);
            margin-bottom: 1rem;
        }

        .card-title {
            color: var(--navy);
            font-size: 1rem;
            font-weight: 800;
            margin-bottom: 0.75rem;
        }

        .card-subtitle {
            color: var(--muted);
            font-size: 0.82rem;
            margin-bottom: 0.85rem;
        }

        .doc-card {
            background: var(--card);
            border: 1px solid var(--border);
            border-radius: 16px;
            padding: 1rem 1.1rem;
            margin-bottom: 0.85rem;
            box-shadow: 0 8px 20px rgba(15, 23, 42, 0.04);
        }

        .doc-title {
            color: var(--navy);
            font-size: 1rem;
            font-weight: 800;
            margin: 0 0 0.2rem 0;
        }

        .doc-meta {
            color: var(--muted);
            font-size: 0.8rem;
            margin-bottom: 0.65rem;
        }

        .answer-card {
            background: var(--card);
            border: 1px solid var(--border);
            border-left: 4px solid var(--emerald);
            border-radius: 16px;
            padding: 1.15rem 1.25rem;
            box-shadow: 0 10px 24px rgba(15, 23, 42, 0.05);
            margin-bottom: 1rem;
        }

        .answer-question {
            color: var(--navy);
            font-size: 0.95rem;
            font-weight: 700;
            margin-bottom: 0.75rem;
        }

        .answer-body {
            color: var(--text);
            font-size: 0.95rem;
            line-height: 1.65;
            white-space: pre-wrap;
        }

        .answer-meta {
            color: var(--muted);
            font-size: 0.78rem;
            margin-top: 0.85rem;
        }

        .empty-state {
            text-align: center;
            padding: 2.6rem 1.5rem;
            background: var(--card);
            border: 1px dashed var(--border);
            border-radius: 18px;
        }

        .empty-icon {
            font-size: 0.85rem;
            font-weight: 800;
            color: var(--emerald);
            margin-bottom: 0.6rem;
            letter-spacing: 0.08em;
            text-transform: uppercase;
        }

        .empty-state h3 {
            color: var(--navy);
            font-size: 1.15rem;
            font-weight: 800;
            margin: 0 0 0.4rem 0;
        }

        .empty-state p {
            color: var(--muted);
            font-size: 0.9rem;
            margin: 0 auto;
            max-width: 620px;
        }

        .notice {
            border-radius: 12px;
            padding: 0.85rem 1rem;
            font-size: 0.88rem;
            margin: 0.75rem 0;
            border: 1px solid transparent;
        }

        .notice-info {
            background: #EFF6FF;
            color: #1E3A8A;
            border-color: #BFDBFE;
        }

        .notice-warning {
            background: #FFFBEB;
            color: #92400E;
            border-color: #FDE68A;
        }

        .notice-error {
            background: #FEF2F2;
            color: #991B1B;
            border-color: #FECACA;
        }

        .notice-success {
            background: #ECFDF5;
            color: #065F46;
            border-color: #A7F3D0;
        }

        .badge {
            display: inline-flex;
            align-items: center;
            padding: 0.22rem 0.62rem;
            border-radius: 999px;
            font-size: 0.72rem;
            font-weight: 700;
            margin: 0.1rem 0.25rem 0.1rem 0;
            border: 1px solid transparent;
        }

        .tone-emerald { background: #D1FAE5; color: #065F46; border-color: #A7F3D0; }
        .tone-navy { background: #DBEAFE; color: #1E3A8A; border-color: #BFDBFE; }
        .tone-amber { background: #FEF3C7; color: #92400E; border-color: #FDE68A; }
        .tone-red { background: #FEE2E2; color: #991B1B; border-color: #FECACA; }
        .tone-slate { background: #E2E8F0; color: #334155; border-color: #CBD5E1; }

        .source-card {
            background: #F8FAFC;
            border: 1px solid var(--border);
            border-radius: 12px;
            padding: 0.85rem 0.95rem;
            margin-bottom: 0.65rem;
        }

        .source-title {
            color: var(--navy);
            font-size: 0.84rem;
            font-weight: 700;
            margin-bottom: 0.25rem;
        }

        .source-meta {
            color: var(--muted);
            font-size: 0.76rem;
            margin-bottom: 0.45rem;
        }

        .source-text {
            color: var(--text);
            font-size: 0.84rem;
            line-height: 1.5;
            white-space: pre-wrap;
        }

        .stButton > button {
            border-radius: 10px;
            font-weight: 600;
        }

        .stButton > button[kind="primary"] {
            background: linear-gradient(135deg, #059669, #10B981);
            border: none;
            color: #FFFFFF;
        }

        .stTextInput input, .stTextArea textarea, .stSelectbox div[data-baseweb="select"] > div, .stMultiSelect div[data-baseweb="select"] > div {
            border-radius: 10px;
        }

        .stTabs [data-baseweb="tab-list"] {
            gap: 0.35rem;
            border-bottom: 1px solid var(--border);
        }

        .stTabs [data-baseweb="tab"] {
            border-radius: 10px 10px 0 0;
            padding: 0.55rem 0.9rem;
            font-weight: 600;
            color: var(--muted);
        }

        .stTabs [aria-selected="true"] {
            color: var(--navy);
            background: #FFFFFF;
            border-bottom: 2px solid var(--emerald);
        }

        .stFileUploader section {
            border-radius: 14px;
            border: 1.5px dashed #94A3B8;
            background: #FFFFFF;
        }

        .stDataFrame, .stTable {
            border-radius: 14px;
            overflow: hidden;
        }

        .stExpander {
            border: 1px solid var(--border);
            border-radius: 12px;
            background: #FFFFFF;
        }

        .stProgress > div > div > div {
            background: linear-gradient(90deg, #059669, #10B981);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


# --------------------------------------------------------------------------- #
# State and services
# --------------------------------------------------------------------------- #
def init_state() -> None:
    st.session_state.setdefault("page", "Dashboard")
    st.session_state.setdefault("config_overrides", {})
    st.session_state.setdefault("ask_history", [])
    st.session_state.setdefault("comparison_result", None)
    st.session_state.setdefault("report_bytes", None)
    st.session_state.setdefault("report_name", "solarcare-report.pdf")
    st.session_state.setdefault("last_ingestion_results", None)


def get_app_config() -> AppConfig:
    config = get_config()
    overrides = dict(st.session_state.get("config_overrides", {}))
    session_key = st.session_state.get("session_api_key")
    if session_key:
        overrides["gemini_api_key"] = session_key
    if overrides:
        config = config.with_overrides(**overrides)
    return config


@st.cache_resource(show_spinner=False)
def get_vector_store(path_str: str) -> VectorStore:
    return VectorStore(path_str)


@st.cache_resource(show_spinner=False)
def get_cached_embedder(model_name: str):
    return get_embedder(model_name)


@st.cache_resource(show_spinner=False)
def get_cached_reranker(model_name: str):
    return get_reranker(model_name)


def get_services() -> tuple[AppConfig, VectorStore, IngestionService, HybridRetriever]:
    config = get_app_config()
    config.ensure_dirs()
    vector_store = get_vector_store(str(config.chroma_path))
    embedder = get_cached_embedder(config.embedding_model)
    reranker = get_cached_reranker(config.reranker_model) if config.enable_reranker else None
    ingestion = IngestionService(vector_store, embedder, config)
    retriever = HybridRetriever(vector_store, embedder, reranker, config)
    return config, vector_store, ingestion, retriever


# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #
def render_sidebar(config: AppConfig, ingestion: IngestionService) -> None:
    stats = ingestion.get_stats()
    with st.sidebar:
        st.markdown(
            """
            <div class="sidebar-brand">
              <div class="sidebar-logo">
                <svg viewBox="0 0 24 24" xmlns="http://www.w3.org/2000/svg">
                  <path d="M12 2l2.4 4.9 5.4.8-3.9 3.8.9 5.4L12 14.3 7.2 16.9l.9-5.4L4.2 7.7l5.4-.8L12 2z"/>
                </svg>
              </div>
              <div>
                <div class="sidebar-brand-title">SolarCare AI</div>
                <div class="sidebar-brand-sub">Inverter documentation assistant</div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        for label, icon in NAV_ITEMS:
            if st.button(
                label,
                icon=icon,
                width="stretch",
                type="primary" if st.session_state.page == label else "secondary",
                key=f"nav_{label}",
            ):
                st.session_state.page = label
                st.rerun()

        st.markdown(
            f"""
            <div class="sidebar-status">
              <div class="sidebar-status-row">
                <span class="sidebar-status-label">Documents</span>
                <strong>{stats['documents']}</strong>
              </div>
              <div class="sidebar-status-row">
                <span class="sidebar-status-label">Indexed chunks</span>
                <strong>{stats['chunks']}</strong>
              </div>
              <div class="sidebar-status-row">
                <span class="sidebar-status-label">Manufacturers</span>
                <strong>{stats['manufacturers']}</strong>
              </div>
              <div class="sidebar-status-row">
                <span class="sidebar-status-label">Gemini API</span>
                <strong>{'Configured' if config.has_api_key else 'Not set'}</strong>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if st.session_state.ask_history:
            if st.button("Clear conversation", icon=":material/delete:", width="stretch"):
                st.session_state.ask_history = []
                st.rerun()

        st.caption("Local retrieval uses sentence-transformers and ChromaDB.")


# --------------------------------------------------------------------------- #
# Dashboard
# --------------------------------------------------------------------------- #
def render_dashboard(config: AppConfig, ingestion: IngestionService, vector_store: VectorStore) -> None:
    page_header(
        "Operations overview",
        "Documentation intelligence dashboard",
        "Live statistics are calculated from the PDFs indexed in ChromaDB and the local registry.",
    )

    stats = ingestion.get_stats()
    docs = ingestion.list_documents()
    health = vector_store.health_check()

# Metric cards using Streamlit native components (no unsafe_allow_html needed)
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric(
            label="Indexed manuals",
            value=stats["documents"],
            help="PDFs in the local registry",
        )
    with c2:
        st.metric(
            label="Indexed chunks",
            value=stats["chunks"],
            help="Searchable passages",
        )
    with c3:
        st.metric(
            label="Manufacturers",
            value=stats["manufacturers"] or 0,
            help=", ".join(stats["manufacturer_names"]) or "None yet",
        )
    with c4:
        st.metric(
            label="Models covered",
            value=stats["models"] or 0,
            help=", ".join(stats["model_names"]) or "None yet",
        )

    st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)

    left, right = st.columns([1.55, 1], gap="large")

    with left:
        st.markdown('<div class="sc-card"><div class="card-title">Chunks by manual</div>', unsafe_allow_html=True)
        if docs:
            df = pd.DataFrame(docs)
            fig = px.bar(
                df.sort_values("chunks"),
                x="chunks",
                y="filename",
                orientation="h",
                color="manufacturer",
                color_discrete_sequence=["#0B1F3A", "#059669", "#D97706", "#7C3AED", "#0891B2"],
                labels={"chunks": "Chunks", "filename": "Manual", "manufacturer": "Manufacturer"},
            )
            fig.update_layout(
                height=360,
                margin=dict(l=10, r=10, t=10, b=10),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                showlegend=True,
                legend_title_text="Manufacturer",
                yaxis_title=None,
            )
            fig.update_traces(marker_line_width=0)
            st.plotly_chart(fig, width="stretch")
        else:
            st.markdown(empty_state("No indexed manuals", "Upload PDF manuals to see chunk distribution.", "PDF"), unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown('<div class="sc-card"><div class="card-title">Recent manuals</div>', unsafe_allow_html=True)
        if docs:
            recent = pd.DataFrame(docs)[["filename", "manufacturer", "model", "doc_type", "page_count", "chunks", "ingested_at"]].head(8)
            recent = recent.rename(
                columns={
                    "filename": "Manual",
                    "manufacturer": "Manufacturer",
                    "model": "Model",
                    "doc_type": "Type",
                    "page_count": "Pages",
                    "chunks": "Chunks",
                    "ingested_at": "Indexed",
                }
            )
            recent["Indexed"] = recent["Indexed"].map(fmt_date)
            st.dataframe(recent, width="stretch", hide_index=True, height=300)
        else:
            st.markdown(empty_state("No recent manuals", "Your indexed manuals will appear here.", "PDF"), unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with right:
        st.markdown('<div class="sc-card"><div class="card-title">Corpus composition</div>', unsafe_allow_html=True)
        if docs:
            df = pd.DataFrame(docs)
            fig = px.pie(
                df,
                names="manufacturer",
                values="chunks",
                hole=0.62,
                color_discrete_sequence=["#0B1F3A", "#059669", "#D97706", "#7C3AED", "#0891B2", "#DC2626"],
            )
            fig.update_layout(
                height=260,
                margin=dict(l=10, r=10, t=10, b=10),
                paper_bgcolor="rgba(0,0,0,0)",
                showlegend=True,
            )
            st.plotly_chart(fig, width="stretch")
        else:
            st.markdown(empty_state("No corpus yet", "Upload at least one manual to build the corpus.", "COR"), unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown('<div class="sc-card"><div class="card-title">System health</div>', unsafe_allow_html=True)
        health_rows = [
            ("Vector database", "Healthy" if health.get("ok") else "Unavailable", "emerald" if health.get("ok") else "red"),
            ("Chroma collection", health.get("collection", "solarcare_chunks"), "navy"),
            ("Stored vectors", str(health.get("chunks", 0)), "slate"),
            ("Embedding model", config.embedding_model.split("/")[-1], "slate"),
            ("Reranker", "Enabled" if config.enable_reranker else "Disabled", "emerald" if config.enable_reranker else "amber"),
            ("Gemini API", "Configured" if config.has_api_key else "Not configured", "emerald" if config.has_api_key else "amber"),
        ]
        for label, value, tone in health_rows:
            st.markdown(
                f"<div style='display:flex;justify-content:space-between;align-items:center;padding:0.45rem 0;border-bottom:1px solid #E2E8F0;'>"
                f"<span style='color:#64748B;font-size:0.84rem;font-weight:600;'>{esc(label)}</span>"
                f"<span>{badge(value, tone)}</span></div>",
                unsafe_allow_html=True,
            )
        if not health.get("ok"):
            st.markdown(notice(health.get("message", "ChromaDB health check failed."), "error"), unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown('<div class="sc-card"><div class="card-title">Quick actions</div>', unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        if c1.button("Upload manuals", icon=":material/upload:", width="stretch"):
            st.session_state.page = "Documents"
            st.rerun()
        if c2.button("Ask a question", icon=":material/chat:", width="stretch"):
            st.session_state.page = "Ask AI"
            st.rerun()
        if c1.button("Compare manuals", icon=":material/compare:", width="stretch"):
            st.session_state.page = "Compare"
            st.rerun()
        if c2.button("Generate report", icon=":material/description:", width="stretch"):
            st.session_state.page = "Reports"
            st.rerun()
        st.markdown("</div>", unsafe_allow_html=True)


# --------------------------------------------------------------------------- #
# Documents
# --------------------------------------------------------------------------- #
def render_documents(config: AppConfig, ingestion: IngestionService) -> None:
    page_header(
        "Document library",
        "Upload, index and manage manuals",
        "Files are parsed locally with PyMuPDF, chunked by page, embedded locally, and stored in persistent ChromaDB.",
    )

    last_results = st.session_state.get("last_ingestion_results")
    if last_results:
        with st.expander("Latest upload results", expanded=True):
            for filename, result in last_results:
                tone = "success" if getattr(result, "ok", False) else ("warning" if result.status == "duplicate" else "error")
                st.markdown(
                    f"<div class='notice notice-{tone if tone != 'success' else 'success'}'>"
                    f"<strong>{esc(filename)}</strong>: {esc(result.message)}</div>",
                    unsafe_allow_html=True,
                )
                if result.status == "ingested" or result.status == "updated":
                    st.caption(
                        f"Manufacturer: {result.manufacturer} | Model: {result.model} | "
                        f"Type: {result.doc_type} | Chunks: {result.chunks}"
                    )

    st.markdown('<div class="sc-card"><div class="card-title">Upload PDF manuals</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="card-subtitle">Maximum 100 MB per file. Scanned PDFs without a text layer are reported as needing OCR.</div>',
        unsafe_allow_html=True,
    )

    with st.form("upload_form", clear_on_submit=True):
        files = st.file_uploader(
            "Select one or more PDF files",
            type=["pdf"],
            accept_multiple_files=True,
            help="Duplicate PDFs are detected by SHA-256 and are not re-indexed.",
        )
        with st.expander("Optional metadata overrides", expanded=False):
            c1, c2, c3 = st.columns(3)
            manufacturer_override = c1.text_input("Manufacturer", placeholder="Leave blank for auto-detect")
            model_override = c2.text_input("Model", placeholder="Leave blank for auto-detect")
            doc_type_override = c3.selectbox(
                "Document type",
                ["Auto-detect", "manual", "maintenance_guide", "maintenance_record", "datasheet", "quick_guide"],
            )
        submitted = st.form_submit_button("Index selected manuals", type="primary", width="stretch")

    if submitted:
        if not files:
            st.markdown(notice("Select at least one PDF before indexing.", "warning"), unsafe_allow_html=True)
        else:
            overrides = {
                "manufacturer": manufacturer_override.strip() or None,
                "model": model_override.strip() or None,
                "doc_type": None if doc_type_override == "Auto-detect" else doc_type_override,
            }
            results = []
            progress = st.progress(0, text="Preparing upload...")
            for i, uploaded in enumerate(files, start=1):
                progress.progress((i - 1) / len(files), text=f"Indexing {uploaded.name} ({i}/{len(files)})")
                status = st.status(f"{uploaded.name}", expanded=False)
                with status:
                    st.write("Reading PDF bytes and extracting text...")
                    data = uploaded.getvalue()
                    if not data:
                        result = None
                        status.update(label=f"{uploaded.name}: empty file", state="error")
                    else:
                        target = config.raw_dir / safe_filename(uploaded.name)
                        existed = target.exists()
                        try:
                            target.parent.mkdir(parents=True, exist_ok=True)
                            target.write_bytes(data)
                            st.write("Creating embeddings and writing to ChromaDB...")
                            result = ingestion.ingest_pdf_bytes(
                                data,
                                uploaded.name,
                                manufacturer=overrides["manufacturer"],
                                model=overrides["model"],
                                doc_type=overrides["doc_type"],
                                source_path=str(target),
                            )
                            if result.ok:
                                status.update(label=f"{uploaded.name}: {result.message}", state="complete")
                            elif result.status == "duplicate":
                                status.update(label=f"{uploaded.name}: already indexed", state="complete")
                            else:
                                status.update(label=f"{uploaded.name}: {result.message}", state="error")
                                if not existed and target.exists():
                                    target.unlink(missing_ok=True)
                        except Exception as exc:  # noqa: BLE001
                            result = None
                            status.update(label=f"{uploaded.name}: unexpected error", state="error")
                            st.write(str(exc))
                            if not existed and target.exists():
                                target.unlink(missing_ok=True)
                    results.append((uploaded.name, result if result is not None else _failed_result(uploaded.name, "Upload failed.")))
                progress.progress(i / len(files), text=f"Finished {uploaded.name}")
            progress.empty()
            st.session_state.last_ingestion_results = results
            st.rerun()

    st.markdown("</div>", unsafe_allow_html=True)

    docs = ingestion.list_documents()
    st.markdown('<div class="sc-card"><div class="card-title">Indexed manuals</div>', unsafe_allow_html=True)

    if not docs:
        st.markdown(empty_state("No manuals indexed yet", "Upload a PDF above to build the searchable corpus.", "PDF"), unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)
        return

    filter_col1, filter_col2, filter_col3 = st.columns([2, 1, 1])
    search_text = filter_col1.text_input("Search manuals", placeholder="Filename, model, manufacturer or section")
    manufacturers = ["All"] + sorted({str(d.get("manufacturer", "Unknown")) for d in docs})
    selected_manufacturer = filter_col2.selectbox("Manufacturer", manufacturers)
    doc_types = ["All"] + sorted({str(d.get("doc_type", "manual")) for d in docs})
    selected_type = filter_col3.selectbox("Type", doc_types)

    filtered = []
    needle = search_text.strip().lower()
    for doc in docs:
        haystack = " ".join(str(doc.get(k, "")) for k in ("filename", "title", "manufacturer", "model", "doc_type")).lower()
        if needle and needle not in haystack:
            continue
        if selected_manufacturer != "All" and doc.get("manufacturer") != selected_manufacturer:
            continue
        if selected_type != "All" and doc.get("doc_type") != selected_type:
            continue
        filtered.append(doc)

    st.caption(f"Showing {len(filtered)} of {len(docs)} manuals")

    for doc in filtered:
        doc_hash = str(doc.get("document_hash", ""))
        with st.container(border=True):
            title = str(doc.get("title") or doc.get("filename") or "Untitled manual")
            st.markdown(f"<div class='doc-title'>{esc(title)}</div>", unsafe_allow_html=True)
            st.markdown(
                f"<div class='doc-meta'>{esc(doc.get('filename'))} | "
                f"{esc(doc.get('manufacturer', 'Unknown'))} | {esc(doc.get('model', 'Unknown'))} | "
                f"{esc(doc.get('doc_type', 'manual'))} | {doc.get('page_count', 0)} pages | "
                f"{doc.get('chunks', doc.get('vector_chunks', 0))} chunks | Indexed {esc(fmt_date(doc.get('ingested_at')))}</div>",
                unsafe_allow_html=True,
            )
            badges = []
            if doc.get("status") == "vectors_missing":
                badges.append(badge("Vectors missing", "red"))
            else:
                badges.append(badge("Indexed", "emerald"))
            badges.append(badge(str(doc.get("doc_type", "manual")), "navy"))
            st.markdown("".join(badges), unsafe_allow_html=True)

            with st.expander("Manage", expanded=False):
                source_path = str(doc.get("source_path") or "")
                if source_path and Path(source_path).exists():
                    data = Path(source_path).read_bytes()
                    st.download_button(
                        "Download original PDF",
                        data=data,
                        file_name=str(doc.get("filename", "manual.pdf")),
                        mime="application/pdf",
                        key=f"download_{doc_hash}",
                    )
                else:
                    st.caption("Original PDF is not available for download.")

                confirm_key = f"confirm_delete_{doc_hash}"
                if st.session_state.get(confirm_key):
                    st.warning("Delete this manual from the index and registry? This cannot be undone.")
                    c1, c2 = st.columns(2)
                    if c1.button("Confirm delete", type="primary", key=f"confirm_yes_{doc_hash}"):
                        ok, message = ingestion.delete_document(doc_hash)
                        if ok:
                            st.success(message)
                        else:
                            st.error(message)
                        st.session_state.pop(confirm_key, None)
                        st.rerun()
                    if c2.button("Cancel", key=f"confirm_no_{doc_hash}"):
                        st.session_state.pop(confirm_key, None)
                        st.rerun()
                else:
                    if st.button("Delete manual", key=f"delete_{doc_hash}"):
                        st.session_state[confirm_key] = True
                        st.rerun()

    st.markdown("</div>", unsafe_allow_html=True)


def _failed_result(filename: str, message: str):
    from src.ingestion import IngestionResult

    return IngestionResult(filename=filename, status="failed", message=message)


# --------------------------------------------------------------------------- #
# Ask AI
# --------------------------------------------------------------------------- #
def render_ask(config: AppConfig, ingestion: IngestionService, retriever: HybridRetriever) -> None:
    page_header(
        "Question answering",
        "Ask your manuals",
        "Answers are generated only from retrieved evidence and include source citations. "
        "Questions outside the indexed manuals are reported as unanswerable.",
    )

    docs = ingestion.list_documents()
    if not docs:
        st.markdown(empty_state("No manuals indexed", "Upload at least one manual before asking questions.", "PDF"), unsafe_allow_html=True)
        if st.button("Go to Documents", type="primary"):
            st.session_state.page = "Documents"
            st.rerun()
        return

    scope_col, doc_col = st.columns([1, 2])
    scope = scope_col.radio("Search scope", ["All manuals", "Selected manual"], horizontal=True)
    selected_hash = None
    if scope == "Selected manual":
        labels = [f"{d.get('filename')} ({d.get('model', 'Unknown')})" for d in docs]
        selected_label = doc_col.selectbox("Manual", labels)
        selected_hash = docs[labels.index(selected_label)].get("document_hash")

    filters = {"document_hash": selected_hash} if selected_hash else None

    sample_questions = _sample_questions(docs, ingestion)
    if sample_questions:
        st.markdown('<div class="card-subtitle">Try a question based on your indexed manuals:</div>', unsafe_allow_html=True)
        cols = st.columns(min(3, len(sample_questions)))
        for i, question in enumerate(sample_questions[:3]):
            if cols[i % len(cols)].button(question, key=f"sample_{i}", width="stretch"):
                st.session_state.pending_question = question
                st.rerun()

    if "ask_input" not in st.session_state:
        st.session_state.ask_input = ""
    if st.session_state.get("pending_question"):
        st.session_state.ask_input = st.session_state.pop("pending_question")

    with st.form("ask_form", clear_on_submit=True):
        question = st.text_area(
            "Question",
            key="ask_input",
            height=95,
            placeholder="Example: What does error E05 mean and how do I reset the inverter?",
        )
        ask_submitted = st.form_submit_button("Get answer", type="primary", width="stretch")

    if ask_submitted and question.strip():
        _run_ask(config, retriever, question.strip(), filters)

    history = list(st.session_state.ask_history)
    if not history:
        st.markdown(empty_state("No questions yet", "Ask a question to see an evidence-based answer and citations.", "ASK"), unsafe_allow_html=True)
        return

    for turn in reversed(history):
        retrieval = turn["retrieval"]
        answer = turn["answer"]
        st.markdown('<div class="answer-card">', unsafe_allow_html=True)
        st.markdown(f"<div class='answer-question'>Q: {esc(turn['question'])}</div>", unsafe_allow_html=True)

        if answer.text:
            st.markdown(f"<div class='answer-body'>{esc(answer.text)}</div>", unsafe_allow_html=True)
        elif answer.error:
            if answer.error.startswith("Not enough evidence"):
                st.markdown(notice("I could not find enough evidence in the indexed manuals to answer this question.", "warning"), unsafe_allow_html=True)
            elif answer.error == "GEMINI_API_KEY is not configured.":
                st.markdown(notice("Retrieval found relevant evidence, but Gemini is not configured. Add an API key in Settings to generate a written answer.", "warning"), unsafe_allow_html=True)
            else:
                st.markdown(notice(answer.error, "error"), unsafe_allow_html=True)
        else:
            st.markdown(notice("No answer was returned.", "error"), unsafe_allow_html=True)

        if answer.citations:
            st.markdown("<div style='margin-top:0.7rem;'>" + "".join(badge(f"{c['document']} p.{c['page']}", "emerald") for c in answer.citations) + "</div>", unsafe_allow_html=True)
        elif answer.text:
            st.markdown(notice("The model did not include citations in its answer.", "warning"), unsafe_allow_html=True)

        with st.expander("Sources used", expanded=False):
            included = answer.included or retrieval.chunks
            if included:
                for i, chunk in enumerate(included, start=1):
                    st.markdown(
                        f"<div class='source-card'>"
                        f"<div class='source-title'>[S{i}] {esc(chunk.filename)} | Page {chunk.page}</div>"
                        f"<div class='source-meta'>Model: {esc(chunk.model)} | Manufacturer: {esc(chunk.manufacturer)} | "
                        f"Section: {esc(chunk.section)} | Semantic: {_fmt_score(chunk.semantic_score)} | "
                        f"BM25: {_fmt_score(chunk.bm25_score)} | Rerank: {_fmt_score(chunk.rerank_score)}</div>"
                        f"<div class='source-text'>{esc(chunk.text[:1200])}</div></div>",
                        unsafe_allow_html=True,
                    )
            else:
                st.caption("No source passages were returned.")

        with st.expander("Retrieval details", expanded=False):
            st.write(f"Mode: {'cross-encoder reranking' if retrieval.used_reranker else 'fusion order'}")
            st.write(f"Evidence status: {'sufficient' if retrieval.sufficient else 'insufficient'} ({retrieval.reason})")
            st.write(f"Candidates considered: {retrieval.candidates_considered}")
            if retrieval.notes:
                st.write("Notes: " + "; ".join(retrieval.notes))
            if not retrieval.sufficient and retrieval.chunks:
                st.caption("Closest passages are shown above for transparency.")

        st.markdown(f"<div class='answer-meta'>Asked {esc(fmt_date(turn.get('timestamp')))}</div>", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)


def _run_ask(config, retriever, question, filters):
    with st.status("Retrieving evidence and generating answer...", expanded=True) as status:
        st.write("Running semantic search, BM25 keyword search, fusion and reranking...")
        retrieval = retriever.retrieve(question, top_k=config.retrieval_top_k, filters=filters)
        answer = answer_from_chunks(
            config,
            question,
            retrieval.chunks,
            history=st.session_state.ask_history,
            sufficient=retrieval.sufficient,
            reason=retrieval.reason,
        )
        status.update(label="Answer ready" if retrieval.sufficient else "Evidence check complete", state="complete")
    st.session_state.ask_history.append(
        {"question": question, "retrieval": retrieval, "answer": answer, "timestamp": datetime.now().isoformat()}
    )


def _sample_questions(docs, ingestion):
    questions = []
    stats = ingestion.get_stats()
    for model in stats.get("model_names", [])[:2]:
        questions.append(f"What maintenance steps are listed for the {model} manual?")
    # Add a question based on an error code found in indexed text.
    try:
        from src.vector_store import VectorStore
        vs = ingestion.vector_store
        chunks = vs.get_all_chunks()
        codes = set()
        import re

        for chunk in chunks:
            for match in re.findall(r"\b[EFCWPAU]\d{2,4}\b", chunk.get("text", "")):
                codes.add(match)
        for code in sorted(codes)[:2]:
            questions.append(f"What does error code {code} mean and how is it fixed?")
    except Exception:  # noqa: BLE001
        pass
    # De-duplicate while preserving order.
    unique = []
    for q in questions:
        if q not in unique:
            unique.append(q)
    return unique[:4]


def _fmt_score(value):
    if value is None:
        return "-"
    try:
        return f"{float(value):.3f}"
    except (TypeError, ValueError):
        return str(value)


# --------------------------------------------------------------------------- #
# Compare
# --------------------------------------------------------------------------- #
def render_compare(config: AppConfig, ingestion: IngestionService, retriever: HybridRetriever) -> None:
    page_header(
        "Manual comparison",
        "Compare multiple PDF manuals",
        "Each manual is queried independently. Results are based on actual indexed content and source passages.",
    )

    docs = ingestion.list_documents()
    if len(docs) < 2:
        st.markdown(empty_state("At least two manuals are required", "Index two or more manuals to compare their content.", "CMP"), unsafe_allow_html=True)
        if st.button("Go to Documents", type="primary"):
            st.session_state.page = "Documents"
            st.rerun()
        return

    labels = [f"{d.get('filename')} ({d.get('manufacturer', 'Unknown')} {d.get('model', 'Unknown')})" for d in docs]
    selected_labels = st.multiselect("Manuals to compare", labels, default=labels[: min(3, len(labels))])
    selected_docs = [docs[labels.index(label)] for label in selected_labels]

    question = st.text_input(
        "Comparison question",
        value="What maintenance and troubleshooting steps are described?",
        placeholder="Ask one question to compare across the selected manuals",
    )

    if st.button("Compare manuals", type="primary", width="stretch"):
        if len(selected_docs) < 2:
            st.markdown(notice("Select at least two manuals.", "warning"), unsafe_allow_html=True)
        elif not question.strip():
            st.markdown(notice("Enter a comparison question.", "warning"), unsafe_allow_html=True)
        else:
            _run_compare(config, retriever, selected_docs, question.strip())

    result = st.session_state.get("comparison_result")
    if not result:
        return

    if not config.has_api_key:
        st.markdown(notice("Written answers need GEMINI_API_KEY. Evidence retrieval and excerpts are still shown below.", "warning"), unsafe_allow_html=True)

    profile_rows = []
    for item in result["items"]:
        doc = item["doc"]
        retrieval = item["retrieval"]
        top = retrieval.chunks[0] if retrieval.chunks else None
        profile_rows.append(
            {
                "Manual": doc.get("filename"),
                "Manufacturer": doc.get("manufacturer", "Unknown"),
                "Model": doc.get("model", "Unknown"),
                "Pages": doc.get("page_count", 0),
                "Chunks": doc.get("chunks", 0),
                "Best evidence page": top.page if top else "-",
                "Relevance": _fmt_score(top.rerank_score if top else None),
            }
        )
    st.markdown('<div class="sc-card"><div class="card-title">Comparison summary</div>', unsafe_allow_html=True)
    st.dataframe(pd.DataFrame(profile_rows), width="stretch", hide_index=True)
    st.markdown("</div>", unsafe_allow_html=True)

    for item in result["items"]:
        doc = item["doc"]
        retrieval = item["retrieval"]
        answer = item["answer"]
        top = retrieval.chunks[0] if retrieval.chunks else None
        st.markdown('<div class="sc-card">', unsafe_allow_html=True)
        st.markdown(f"<div class='card-title'>{esc(doc.get('filename'))}</div>", unsafe_allow_html=True)
        st.markdown(
            f"<div class='card-subtitle'>{esc(doc.get('manufacturer', 'Unknown'))} | "
            f"{esc(doc.get('model', 'Unknown'))} | {doc.get('page_count', 0)} pages | "
            f"{doc.get('chunks', 0)} chunks</div>",
            unsafe_allow_html=True,
        )

        if answer and answer.text:
            st.markdown(f"<div class='answer-body'>{esc(answer.text)}</div>", unsafe_allow_html=True)
            if answer.citations:
                st.markdown("".join(badge(f"{c['document']} p.{c['page']}", "emerald") for c in answer.citations), unsafe_allow_html=True)
        elif answer and answer.error:
            st.markdown(notice(answer.error if not answer.error.startswith("Not enough") else "No relevant evidence was found in this manual.", "warning"), unsafe_allow_html=True)
        else:
            st.markdown(notice("No answer available.", "warning"), unsafe_allow_html=True)

        if top:
            st.markdown(
                f"<div class='source-card'><div class='source-title'>Best evidence: page {top.page}, {esc(top.section)}</div>"
                f"<div class='source-meta'>Relevance: {_fmt_score(top.rerank_score)} | Semantic: {_fmt_score(top.semantic_score)} | "
                f"BM25: {_fmt_score(top.bm25_score)}</div>"
                f"<div class='source-text'>{esc(top.text[:900])}</div></div>",
                unsafe_allow_html=True,
            )
        else:
            st.caption("No relevant evidence found for this manual.")
        st.markdown("</div>", unsafe_allow_html=True)


def _run_compare(config, retriever, selected_docs, question):
    items = []
    progress = st.progress(0, text="Comparing manuals...")
    for i, doc in enumerate(selected_docs, start=1):
        progress.progress((i - 1) / len(selected_docs), text=f"Querying {doc.get('filename')}...")
        doc_hash = str(doc.get("document_hash"))
        retrieval = retriever.retrieve(question, top_k=config.comparison_top_k, filters={"document_hash": doc_hash})
        answer = answer_from_chunks(
            config,
            question,
            retrieval.chunks,
            sufficient=retrieval.sufficient,
            reason=retrieval.reason,
            instruction="Answer only for this one manual. Do not compare it with other manuals.",
        )
        items.append({"doc": doc, "retrieval": retrieval, "answer": answer})
        progress.progress(i / len(selected_docs), text=f"Finished {doc.get('filename')}")
    progress.empty()
    st.session_state.comparison_result = {"question": question, "items": items, "created_at": datetime.now().isoformat()}


# --------------------------------------------------------------------------- #
# Reports
# --------------------------------------------------------------------------- #
def render_reports(config: AppConfig, ingestion: IngestionService) -> None:
    page_header(
        "Reports",
        "Generate documentation reports",
        "Reports are built from the manuals currently stored in the registry and ChromaDB.",
    )

    docs = ingestion.list_documents()
    if not docs:
        st.markdown(empty_state("No data to report", "Index manuals before generating a report.", "REP"), unsafe_allow_html=True)
        if st.button("Go to Documents", type="primary"):
            st.session_state.page = "Documents"
            st.rerun()
        return

    labels = [f"{d.get('filename')} ({d.get('model', 'Unknown')})" for d in docs]
    selected_labels = st.multiselect("Manuals to include", labels, default=labels)
    selected_docs = [docs[labels.index(label)] for label in selected_labels]

    title = st.text_input("Report title", value="SolarCare Maintenance Documentation Report")
    include_qa = st.checkbox("Include latest Ask AI result", value=bool(st.session_state.ask_history))
    include_comparison = st.checkbox("Include latest manual comparison", value=bool(st.session_state.comparison_result))

    if st.button("Generate PDF report", type="primary", width="stretch"):
        if not selected_docs:
            st.markdown(notice("Select at least one manual.", "warning"), unsafe_allow_html=True)
        else:
            qa_payload = None
            if include_qa and st.session_state.ask_history:
                last = st.session_state.ask_history[-1]
                answer = last["answer"]
                qa_payload = {
                    "question": last["question"],
                    "answer": answer.text if answer.text else (answer.error or "No answer available."),
                    "citations": answer.citations,
                }
            comparison_payload = None
            if include_comparison and st.session_state.comparison_result:
                comparison_payload = []
                for item in st.session_state.comparison_result["items"]:
                    doc = item["doc"]
                    top = item["retrieval"].chunks[0] if item["retrieval"].chunks else None
                    answer = item["answer"]
                    comparison_payload.append(
                        {
                            "filename": doc.get("filename"),
                            "model": doc.get("model", "Unknown"),
                            "evidence": top.text[:260] if top else "No relevant evidence",
                            "score": _fmt_score(top.rerank_score if top else None),
                        }
                    )
            pdf_bytes = build_report_pdf(
                title=title.strip() or "SolarCare Report",
                config=config,
                stats=ingestion.get_stats(),
                documents=selected_docs,
                question_answer=qa_payload,
                comparison=comparison_payload,
            )
            safe_title = "".join(ch if ch.isalnum() or ch in "-_" else "-" for ch in (title.strip() or "solarcare-report"))
            st.session_state.report_bytes = pdf_bytes
            st.session_state.report_name = f"{safe_title}.pdf"
            st.success("Report generated.")

    if st.session_state.report_bytes:
        st.download_button(
            "Download PDF report",
            data=st.session_state.report_bytes,
            file_name=st.session_state.report_name,
            mime="application/pdf",
            width="stretch",
        )

    st.markdown('<div class="sc-card"><div class="card-title">Document inventory export</div>', unsafe_allow_html=True)
    export_df = pd.DataFrame(docs)[
        ["filename", "manufacturer", "model", "doc_type", "page_count", "chunks", "ingested_at"]
    ].rename(
        columns={
            "filename": "Manual",
            "manufacturer": "Manufacturer",
            "model": "Model",
            "doc_type": "Type",
            "page_count": "Pages",
            "chunks": "Chunks",
            "ingested_at": "Indexed",
        }
    )
    st.dataframe(export_df, width="stretch", hide_index=True)
    csv_bytes = export_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download CSV inventory",
        data=csv_bytes,
        file_name="solarcare-document-inventory.csv",
        mime="text/csv",
        width="stretch",
    )
    st.markdown("</div>", unsafe_allow_html=True)


# --------------------------------------------------------------------------- #
# Settings
# --------------------------------------------------------------------------- #
def render_settings(config: AppConfig, vector_store: VectorStore) -> None:
    page_header(
        "Settings",
        "Configuration and system health",
        "Secrets are never displayed. Session-only settings are kept in memory and are not written to .env.",
    )

    st.markdown('<div class="sc-card"><div class="card-title">Gemini API key</div>', unsafe_allow_html=True)
    if config.has_api_key:
        st.markdown(notice("Gemini is configured. The key value is not shown.", "success"), unsafe_allow_html=True)
    else:
        st.markdown(notice("Gemini is not configured. Written answers and report Q&A are unavailable.", "warning"), unsafe_allow_html=True)

    with st.form("api_key_form"):
        new_key = st.text_input("Gemini API key", type="password", placeholder="Paste key for this session")
        c1, c2 = st.columns(2)
        apply_key = c1.form_submit_button("Use key this session", width="stretch")
        clear_key = c2.form_submit_button("Clear session key", width="stretch")

    if apply_key:
        key = new_key.strip()
        if key:
            st.session_state.session_api_key = key
            st.session_state.config_overrides = {**st.session_state.config_overrides, "gemini_api_key": key}
            st.success("Session key applied. It is kept in memory only.")
            st.rerun()
        else:
            st.warning("Enter a key before applying.")
    if clear_key:
        st.session_state.pop("session_api_key", None)
        overrides = dict(st.session_state.config_overrides)
        overrides.pop("gemini_api_key", None)
        st.session_state.config_overrides = overrides
        st.success("Session key cleared.")
        st.rerun()
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="sc-card"><div class="card-title">Runtime settings</div>', unsafe_allow_html=True)
    with st.form("runtime_form"):
        top_k = st.slider("Answers: passages returned", 1, 10, int(config.retrieval_top_k))
        comparison_k = st.slider("Comparison: passages per manual", 1, 8, int(config.comparison_top_k))
        enable_reranker = st.toggle("Enable cross-encoder reranker", value=bool(config.enable_reranker))
        show_scores = st.toggle("Show retrieval scores in source cards", value=bool(st.session_state.get("show_scores", True)))
        submitted = st.form_submit_button("Apply runtime settings", width="stretch")
    if submitted:
        st.session_state.config_overrides = {
            **st.session_state.config_overrides,
            "retrieval_top_k": top_k,
            "comparison_top_k": comparison_k,
            "enable_reranker": enable_reranker,
        }
        st.session_state.show_scores = show_scores
        st.success("Runtime settings applied.")
        st.rerun()
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="sc-card"><div class="card-title">System health</div>', unsafe_allow_html=True)
    if st.button("Run health check", icon=":material/health_and_safety:", width="stretch"):
        health = vector_store.health_check()
        if health.get("ok"):
            st.success(health.get("message", "ChromaDB is healthy."))
        else:
            st.error(health.get("message", "ChromaDB health check failed."))
        st.json(health)
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="sc-card"><div class="card-title">Effective configuration</div>', unsafe_allow_html=True)
    config_rows = [
        ("Gemini model", config.gemini_model),
        ("Embedding model", config.embedding_model),
        ("Reranker model", config.reranker_model),
        ("Chunk size", config.chunk_size),
        ("Chunk overlap", config.chunk_overlap),
        ("Retrieval top K", config.retrieval_top_k),
        ("Semantic candidates", config.semantic_candidates),
        ("BM25 candidates", config.bm25_candidates),
        ("Rerank candidates", config.rerank_candidates),
        ("Comparison top K", config.comparison_top_k),
        ("Chroma path", str(config.chroma_path)),
        ("Raw data path", str(config.raw_dir)),
        ("Processed data path", str(config.processed_dir)),
        ("Evaluation path", str(config.evaluation_dir)),
        ("Log level", config.log_level),
    ]
    st.dataframe(pd.DataFrame(config_rows, columns=["Setting", "Value"]).astype(str), width="stretch", hide_index=True)
    st.markdown("</div>", unsafe_allow_html=True)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> None:
    init_state()
    inject_css()
    config, vector_store, ingestion, retriever = get_services()
    configure_logging(config.log_level, [config.gemini_api_key])
    render_sidebar(config, ingestion)

    page = st.session_state.page
    if page == "Dashboard":
        render_dashboard(config, ingestion, vector_store)
    elif page == "Documents":
        render_documents(config, ingestion)
    elif page == "Ask AI":
        render_ask(config, ingestion, retriever)
    elif page == "Compare":
        render_compare(config, ingestion, retriever)
    elif page == "Reports":
        render_reports(config, ingestion)
    elif page == "Settings":
        render_settings(config, vector_store)
    else:
        st.session_state.page = "Dashboard"
        st.rerun()


if __name__ == "__main__":
    main()
