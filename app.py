"""Skin-clinic front-desk triage screener built with Streamlit.

This tool flags the likely dermatology lesion group from 5 front-desk clinical
features so the patient can be routed to the right specialist first.
It is a triage aid only, not a diagnostic tool.
"""

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import streamlit as st

MODEL_PATH = Path(__file__).resolve().parent / "skin_triage_model.joblib"

SEVERITY_LEVELS = ["none", "mild", "moderate", "severe"]
FAMILY_HISTORY_LEVELS = ["no", "yes"]

DISCLAIMER_TEXT = (
    "This is a triage aid only, not a diagnosis. "
    "A qualified dermatologist must confirm the diagnosis."
)
LOW_CONFIDENCE_TEXT = "Low confidence — route to a general dermatologist."
DATA_CITATION = (
    "Data source: UCI Dermatology Dataset (Ilter & Güvenir, 1998, CC BY 4.0), "
    'accessed via Kaggle ("Dermatology Dataset (Multi-class classification)" by olcaybolat1).'
)


@st.cache_resource
def load_model_bundle(model_path: str = str(MODEL_PATH)) -> dict[str, Any]:
    """Load the serialized triage model bundle from disk without retraining."""
    return joblib.load(model_path)


def predict_triage(
    bundle: dict[str, Any],
    erythema: str,
    scaling: str,
    itching: str,
    family_history: str,
    age: int,
) -> dict[str, Any]:
    """Run front-desk triage prediction using the saved model bundle.

    Parameters
    ----------
    bundle:
        Dictionary loaded from ``skin_triage_model.joblib`` containing the
        fitted estimator, ``feature_order``, ``severity_to_int``,
        and ``family_history_to_int``.
    erythema, scaling, itching:
        Severity strings (``none``, ``mild``, ``moderate``, ``severe``).
    family_history:
        ``yes`` or ``no``.
    age:
        Patient age in years (0 to 75).

    Returns
    -------
    dict
        Predicted group, top probability, second-most-likely group and its
        probability, low-confidence flag, and a DataFrame of all six class
        probabilities indexed by group name.
    """
    severity_to_int = bundle["severity_to_int"]
    fh_to_int = bundle["family_history_to_int"]
    feature_order = bundle["feature_order"]
    model = bundle["model"]

    def _encode_severity(val: str, name: str) -> int:
        key = str(val).strip().lower()
        if key not in severity_to_int:
            raise ValueError(f"Invalid {name} value: {val!r}")
        return int(severity_to_int[key])

    fh_key = str(family_history).strip().lower()
    if fh_key not in fh_to_int:
        raise ValueError(f"Invalid family_history value: {family_history!r}")

    clipped_age = int(np.clip(round(float(age)), 0, 75))

    row = {
        "erythema": _encode_severity(erythema, "erythema"),
        "scaling": _encode_severity(scaling, "scaling"),
        "itching": _encode_severity(itching, "itching"),
        "family_history": int(fh_to_int[fh_key]),
        "age": clipped_age,
    }
    X_input = pd.DataFrame([row], columns=feature_order)

    probs = model.predict_proba(X_input)[0]
    classes = list(model.classes_)

    order = np.argsort(probs)[::-1]
    top_idx = int(order[0])
    second_idx = int(order[1])

    top_group = str(classes[top_idx])
    top_prob = float(probs[top_idx])
    second_group = str(classes[second_idx])
    second_prob = float(probs[second_idx])

    prob_df = pd.DataFrame(
        {"Probability": [float(p) for p in probs]},
        index=classes,
    ).sort_values("Probability", ascending=False)

    return {
        "predicted_group": top_group,
        "top_probability": top_prob,
        "second_group": second_group,
        "second_probability": second_prob,
        "low_confidence": bool(top_prob < 0.50),
        "probabilities": {str(c): float(p) for c, p in zip(classes, probs)},
        "prob_df": prob_df,
    }


def main() -> None:
    """Render the Streamlit front-desk skin triage application."""
    st.set_page_config(
        page_title="Skin Clinic Front-Desk Triage Screener",
        page_icon="🩺",
        layout="centered",
    )

    with st.sidebar:
        st.header("Triage Notice")
        st.info(DISCLAIMER_TEXT)
        st.markdown(
            "**How to use:** Enter the 5 front-desk clinical intake fields "
            "and click **Screen patient** to route the patient to the most "
            "likely specialist queue first."
        )
        st.caption(
            "Five surface features cannot distinguish all erythematosquamous "
            "conditions with certainty; clinical examination and biopsy remain "
            "essential."
        )

    st.title("Skin Clinic Front-Desk Triage Screener")
    st.markdown(
        "Flag the likely lesion group from 5 intake features so the right "
        "specialist sees the patient first."
    )

    bundle = load_model_bundle()

    st.subheader("Patient Intake Features")
    erythema = st.radio(
        "Erythema (redness)",
        options=SEVERITY_LEVELS,
        index=2,
        horizontal=True,
    )
    scaling = st.radio(
        "Scaling",
        options=SEVERITY_LEVELS,
        index=2,
        horizontal=True,
    )
    itching = st.radio(
        "Itching",
        options=SEVERITY_LEVELS,
        index=1,
        horizontal=True,
    )
    family_history = st.radio(
        "Family history of similar skin condition",
        options=FAMILY_HISTORY_LEVELS,
        index=0,
        horizontal=True,
    )
    age = st.slider("Age (years)", min_value=0, max_value=75, value=35)

    if st.button("Screen patient", type="primary"):
        result = predict_triage(
            bundle=bundle,
            erythema=erythema,
            scaling=scaling,
            itching=itching,
            family_history=family_history,
            age=age,
        )

        st.divider()
        st.subheader("Triage Routing Result")
        st.info(DISCLAIMER_TEXT)

        if result["low_confidence"]:
            st.warning(LOW_CONFIDENCE_TEXT)

        col1, col2 = st.columns(2)
        with col1:
            st.metric(
                label="Likely Lesion Group (First Route)",
                value=result["predicted_group"],
                delta=f"{result['top_probability']:.1%} probability",
            )
        with col2:
            st.metric(
                label="Second-Most-Likely Group",
                value=result["second_group"],
                delta=f"{result['second_probability']:.1%} probability",
            )

        st.markdown("**Estimated Triage Probabilities Across All Six Lesion Groups**")
        st.bar_chart(result["prob_df"])

    st.divider()
    st.caption(DATA_CITATION)


if __name__ == "__main__":
    main()
