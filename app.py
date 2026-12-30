"""Campus Helpdesk AI — Streamlit Web Application.

Functional reference preserving preprocessing, model loading, and prediction
behavior from ``final_model_package`` without retraining in the UI.
"""

from __future__ import annotations

import html
import os
from pathlib import Path
from typing import Any

import streamlit as st

from inference import (
    ENV_MODEL_DIR,
    ModelAssetError,
    PredictionResult,
    REQUIRED_TEAM_MAPPING,
    clean_text,
    load_assets as _load_model_assets,
    predict,
    predict_ticket,
    resolve_package_dir,
)

# Configurable model package directory (override via CAMPUS_HELPDESK_MODEL_DIR).
PACKAGE_DIR = str(resolve_package_dir())


@st.cache_resource(show_spinner="Loading trained Campus Helpdesk AI model...")
def load_assets(package_dir: str | None = None):
    """Load and cache trained model artifacts from ``final_model_package``."""
    target_dir = package_dir or os.environ.get(ENV_MODEL_DIR) or PACKAGE_DIR
    return _load_model_assets(target_dir)


def _inject_styles() -> None:
    """Apply clean, high-contrast, mobile-responsive academic helpdesk CSS."""
    st.markdown(
        """
        <style>
        .block-container {
            max-width: 780px;
            padding-top: 2rem;
            padding-bottom: 2.5rem;
        }
        .helpdesk-header {
            background: #FFFFFF;
            border: 1px solid #CBD5E1;
            border-top: 5px solid #1E3A5F;
            border-radius: 12px;
            padding: 1.4rem 1.5rem;
            margin-bottom: 1.25rem;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.06);
        }
        .helpdesk-title {
            color: #0F172A;
            font-size: 1.9rem;
            font-weight: 700;
            line-height: 1.2;
            margin: 0 0 0.45rem 0;
        }
        .helpdesk-subtitle {
            color: #334155;
            font-size: 1rem;
            line-height: 1.5;
            margin: 0 0 0.85rem 0;
        }
        .model-badge {
            display: inline-block;
            background: #E2E8F0;
            color: #0F172A;
            border: 1px solid #CBD5E1;
            border-radius: 999px;
            font-size: 0.82rem;
            font-weight: 600;
            padding: 0.25rem 0.75rem;
        }
        .result-grid {
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 0.85rem;
            margin: 0.9rem 0 1rem 0;
        }
        .result-card {
            background: #FFFFFF;
            border: 1px solid #CBD5E1;
            border-radius: 10px;
            padding: 1rem 1.1rem;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.05);
        }
        .result-card--primary {
            border-left: 4px solid #1E3A5F;
        }
        .result-label {
            color: #334155;
            font-size: 0.8rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.03em;
            margin-bottom: 0.35rem;
        }
        .result-value {
            color: #0F172A;
            font-size: 1.28rem;
            font-weight: 700;
            line-height: 1.25;
            word-break: break-word;
        }
        .alert-box {
            border-radius: 10px;
            padding: 0.95rem 1.1rem;
            margin: 0.75rem 0 1.1rem 0;
            font-size: 0.95rem;
            line-height: 1.5;
        }
        .alert-warning {
            background: #FFFBEB;
            border: 1px solid #F59E0B;
            border-left: 5px solid #B45309;
            color: #78350F;
        }
        .alert-info {
            background: #EFF6FF;
            border: 1px solid #93C5FD;
            border-left: 5px solid #1D4ED8;
            color: #1E3A8A;
        }
        .prob-section {
            background: #FFFFFF;
            border: 1px solid #CBD5E1;
            border-radius: 10px;
            padding: 1rem 1.15rem;
            margin-bottom: 1rem;
        }
        .prob-heading {
            color: #0F172A;
            font-size: 0.95rem;
            font-weight: 700;
            margin: 0 0 0.75rem 0;
        }
        .prob-row {
            margin-bottom: 0.65rem;
        }
        .prob-row:last-child {
            margin-bottom: 0;
        }
        .prob-meta {
            display: flex;
            justify-content: space-between;
            align-items: center;
            font-size: 0.9rem;
            color: #0F172A;
            margin-bottom: 0.25rem;
        }
        .prob-track {
            width: 100%;
            height: 10px;
            background: #E2E8F0;
            border-radius: 999px;
            overflow: hidden;
        }
        .prob-fill {
            height: 100%;
            border-radius: 999px;
            background: #64748B;
        }
        .prob-fill--top {
            background: #1E3A5F;
        }
        .staff-footer {
            background: #EDF2F7;
            border: 1px solid #CBD5E1;
            border-radius: 10px;
            padding: 0.85rem 1rem;
            margin-top: 1.5rem;
            color: #1E293B;
            font-size: 0.88rem;
            line-height: 1.45;
        }
        .stTextArea label {
            color: #0F172A !important;
            font-weight: 600 !important;
            font-size: 0.98rem !important;
        }
        .stTextArea textarea {
            background-color: #FFFFFF !important;
            color: #0F172A !important;
            border: 1.5px solid #94A3B8 !important;
            border-radius: 8px !important;
            font-size: 1rem !important;
        }
        .stTextArea textarea:focus {
            border-color: #1E3A5F !important;
            box-shadow: 0 0 0 2px rgba(30, 58, 95, 0.2) !important;
        }
        .stButton > button[kind="primary"] {
            min-height: 46px;
            font-weight: 600;
            font-size: 1rem;
            border-radius: 8px;
        }
        .token-chip {
            display: inline-block;
            background: #E2E8F0;
            color: #0F172A;
            border-radius: 6px;
            padding: 0.15rem 0.5rem;
            margin: 0.15rem 0.25rem 0.15rem 0;
            font-family: monospace;
            font-size: 0.84rem;
        }
        @media (max-width: 640px) {
            .block-container {
                padding-top: 1rem;
                padding-left: 0.85rem;
                padding-right: 0.85rem;
            }
            .helpdesk-title {
                font-size: 1.55rem;
            }
            .result-grid {
                grid-template-columns: 1fr;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _render_result(result: PredictionResult, teams: dict[str, str]) -> None:
    """Render prediction cards, threshold notice, and real NLP breakdown."""
    safe_category = html.escape(result.category)
    safe_team = html.escape(result.team)
    prob_pct = f"{result.confidence:.1%}"
    threshold_pct = f"{result.threshold:.0%}"

    st.markdown(
        f"""
        <section aria-label="Ticket Prediction Results">
            <div class="result-grid">
                <div class="result-card result-card--primary">
                    <div class="result-label">Predicted Category</div>
                    <div class="result-value">{safe_category}</div>
                </div>
                <div class="result-card result-card--primary">
                    <div class="result-label">Suggested Support Team</div>
                    <div class="result-value">{safe_team}</div>
                </div>
                <div class="result-card">
                    <div class="result-label">Highest Model Probability</div>
                    <div class="result-value">{prob_pct}</div>
                </div>
            </div>
        </section>
        """,
        unsafe_allow_html=True,
    )

    if result.manual_review:
        st.markdown(
            f"""
            <div class="alert-box alert-warning" role="alert">
                <strong>Manual Review Recommended:</strong> The highest model probability
                (<strong>{prob_pct}</strong>) is below <strong>{threshold_pct}</strong>.
                Please ask a staff member to review this ticket before routing it.
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f"""
            <div class="alert-box alert-info" role="status">
                <strong>AI Suggestion:</strong> The model suggests routing this ticket to
                <strong>{safe_team}</strong>. Staff should review the query and make the final decision.
            </div>
            """,
            unsafe_allow_html=True,
        )

    rows_html = []
    for cls_name, prob in result.probabilities.items():
        safe_cls = html.escape(cls_name)
        width_pct = max(0.0, min(100.0, prob * 100.0))
        fill_class = "prob-fill prob-fill--top" if cls_name == result.category else "prob-fill"
        weight_label = "<strong>" if cls_name == result.category else ""
        weight_end = "</strong>" if cls_name == result.category else ""
        rows_html.append(
            f"""
            <div class="prob-row">
                <div class="prob-meta">
                    <span>{weight_label}{safe_cls}{weight_end}</span>
                    <span>{weight_label}{prob:.1%}{weight_end}</span>
                </div>
                <div class="prob-track" role="progressbar" aria-valuenow="{width_pct:.1f}" aria-valuemin="0" aria-valuemax="100" aria-label="{safe_cls} probability">
                    <div class="{fill_class}" style="width: {width_pct:.2f}%;"></div>
                </div>
            </div>
            """
        )

    st.markdown(
        f"""
        <div class="prob-section">
            <div class="prob-heading">Category Probability Distribution</div>
            {''.join(rows_html)}
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.expander("NLP Preprocessing & Category Mapping Details", expanded=False):
        safe_model = html.escape(result.model_name)
        safe_technique = html.escape(
            str(result.nlp_details.get("technique", result.model_name))
        )
        safe_cleaned = html.escape(result.cleaned_text)
        st.markdown(
            f'<p><strong>Active Model:</strong> <code class="token-chip">{safe_model}</code></p>'
            f'<p><strong>Technique:</strong> {safe_technique}</p>'
            f'<p><strong>Normalized Query:</strong> <code class="token-chip">{safe_cleaned}</code></p>',
            unsafe_allow_html=True,
        )

        if result.model_type == "logistic_regression":
            matched = result.nlp_details.get("matched_features", [])
            matched_count = result.nlp_details.get("matched_feature_count", 0)
            vocab_size = result.nlp_details.get("vocabulary_size", 0)
            st.markdown(
                f"**Matched TF-IDF Features:** {matched_count} out of {vocab_size:,} learned vocabulary terms"
            )
            if matched:
                chips = "".join(
                    f'<span class="token-chip">{html.escape(term)}</span>'
                    for term in matched[:25]
                )
                st.markdown(chips, unsafe_allow_html=True)
            else:
                st.caption("No vocabulary terms from training matched this query.")
        else:
            st.markdown(
                f"**Token Sequence Length:** {result.nlp_details.get('token_count', 0)} "
                f"(padded to {result.nlp_details.get('max_length', 40)}, "
                f"out-of-vocabulary tokens: {result.nlp_details.get('oov_count', 0)})"
            )

        st.markdown("**Supported Category to Support Team Mapping**")
        mapping_rows = [
            {"Category": cat, "Suggested Support Team": team_name}
            for cat, team_name in teams.items()
        ]
        st.table(mapping_rows)


def main() -> None:
    st.set_page_config(
        page_title="Campus Helpdesk AI",
        page_icon="🎓",
        layout="centered",
    )
    _inject_styles()

    try:
        meta, model, label_encoder, vectorizer, tokenizer = load_assets()
    except ModelAssetError as exc:
        st.markdown(
            """
            <div class="helpdesk-header">
                <h1 class="helpdesk-title">🎓 Campus Helpdesk AI</h1>
                <p class="helpdesk-subtitle">
                    Enter a student helpdesk query to predict a ticket category and suggested support team.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.error(
            f"Model files could not be loaded.\n\n{exc}\n\n"
            "Please verify that the 'final_model_package' folder is present next to app.py "
            f"(or configure '{ENV_MODEL_DIR}') and restart the application."
        )
        st.stop()
    except Exception as exc:
        st.error(f"Unexpected error while loading model assets: {exc}")
        st.stop()

    selected_model_name = html.escape(
        str(meta.get("selected_model_name", "TF-IDF + Logistic Regression"))
    )
    teams: dict[str, str] = meta.get("teams") or REQUIRED_TEAM_MAPPING

    st.markdown(
        f"""
        <header class="helpdesk-header">
            <h1 class="helpdesk-title">🎓 Campus Helpdesk AI</h1>
            <p class="helpdesk-subtitle">
                Enter a student helpdesk query below. The trained NLP classifier predicts one of four
                categories and suggests the appropriate campus support team to assist staff.
            </p>
            <span class="model-badge">Active Model: {selected_model_name}</span>
        </header>
        """,
        unsafe_allow_html=True,
    )

    message = st.text_area(
        "Describe the student's issue",
        placeholder="Example: My approved leave still appears as an absence in the attendance register.",
        height=150,
    )

    analyze_clicked = st.button(
        "Analyze Ticket",
        type="primary",
        width="stretch",
    )

    if analyze_clicked:
        if not message.strip():
            st.warning(
                "Please enter a helpdesk query before clicking Analyze Ticket."
            )
        else:
            result = predict_ticket(
                message=message,
                meta=meta,
                model=model,
                label_encoder=label_encoder,
                vectorizer=vectorizer,
                tokenizer=tokenizer,
            )
            _render_result(result, teams)

    st.markdown(
        """
        <footer class="staff-footer">
            <strong>Staff Decision Notice:</strong> Campus Helpdesk AI output is an automated
            suggestion designed to assist college staff. It does not replace staff judgement—college
            staff should review the ticket and make the final routing decision.
        </footer>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
