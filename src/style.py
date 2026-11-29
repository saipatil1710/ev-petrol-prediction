"""Page styling shared in spirit with the Funnel Analyzer (same layout, green EV accent)."""
import streamlit as st

PALETTE = {"ev": "#16A34A", "petrol": "#64748B", "diesel": "#94A3B8", "accent": "#0F766E",
           "warn": "#D97706", "bad": "#DC2626", "ink": "#0F172A", "muted": "#64748B"}
SEQ = ["#16A34A", "#0F766E", "#2563EB", "#D97706", "#7C3AED", "#DC2626"]

CSS = """
<style>
.block-container {padding-top: 1.6rem; padding-bottom: 2rem; max-width: 1250px;}
.hero {background: linear-gradient(120deg,#052E16 0%,#166534 100%); color:#fff;
       padding: 1.3rem 1.6rem; border-radius: 14px; margin-bottom: 1.1rem;}
.hero h1 {color:#fff; font-size: 1.8rem; margin:0 0 .25rem 0; padding:0;}
.hero p {color:#BBF7D0; margin:0; font-size:.95rem;}
.sec {font-size:1.15rem; font-weight:700; color:#0F172A; margin:1.4rem 0 .15rem 0;
      padding-left:.6rem; border-left:4px solid #16A34A;}
.sec-sub {color:#64748B; font-size:.88rem; margin:0 0 .7rem .75rem;}
.kpi {background:#fff; border:1px solid #E2E8F0; border-radius:12px; padding:.9rem 1rem;
      box-shadow:0 1px 2px rgba(15,23,42,.05); height:100%; min-height:122px;}
.kpi .lbl {color:#64748B; font-size:.78rem; text-transform:uppercase; letter-spacing:.04em;}
.kpi .val {color:#0F172A; font-size:1.55rem; font-weight:700; line-height:1.25;}
.kpi .sub {color:#64748B; font-size:.8rem;}
.kpi.accent {border-top:4px solid var(--c);}
.note {background:#F0FDF4; border:1px solid #BBF7D0; color:#14532D; border-radius:10px;
       padding:.6rem .9rem; font-size:.88rem;}
.warnbox {background:#FFFBEB; border:1px solid #FDE68A; color:#78350F; border-radius:10px;
       padding:.6rem .9rem; font-size:.88rem;}
.result {border-radius:14px; padding:1.1rem 1.3rem; border:2px solid var(--c); background:#fff;}
.result .cls {font-size:1.6rem; font-weight:800; color:var(--c);}
.footer {color:#64748B; font-size:.82rem; margin-top:2rem; border-top:1px solid #E2E8F0; padding-top:.8rem;}
</style>
"""


def apply_style():
    st.markdown(CSS, unsafe_allow_html=True)


def hero(title: str, subtitle: str):
    st.markdown(f'<div class="hero"><h1>{title}</h1><p>{subtitle}</p></div>', unsafe_allow_html=True)


def section(title: str, subtitle: str = ""):
    st.markdown(f'<div class="sec">{title}</div>', unsafe_allow_html=True)
    if subtitle:
        st.markdown(f'<div class="sec-sub">{subtitle}</div>', unsafe_allow_html=True)


def kpi(col, label: str, value: str, sub: str = "", color: str = "#16A34A"):
    col.markdown(
        f'<div class="kpi accent" style="--c:{color}"><div class="lbl">{label}</div>'
        f'<div class="val">{value}</div><div class="sub">{sub}</div></div>',
        unsafe_allow_html=True,
    )


def note(text: str, warn: bool = False):
    st.markdown(f'<div class="{"warnbox" if warn else "note"}">{text}</div>', unsafe_allow_html=True)
