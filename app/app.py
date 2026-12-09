"""Barangay Flood Risk Classifier, CS 105 final project.

Streamlit app that loads the saved pipeline from the notebook and predicts the
flood risk level of a barangay. Run it from the project folder with:
    streamlit run app/app.py
"""
import json
from datetime import datetime
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

APP_DIR = Path(__file__).parent
RISK_ORDER = ["Low", "Moderate", "High", "Severe"]

# Colour-blind safe colours, based on the Okabe-Ito palette. They get darker as the risk goes up,
# and the level name is always shown as text too, so nothing depends on colour alone.
# The dark theme uses a lighter Severe colour so it stays visible on a dark background.
COLORS = {
    "light": {"Low": "#009E73", "Moderate": "#E69F00", "High": "#D55E00", "Severe": "#882255",
              "accent": "#1A3A6B", "text": "#1B1B1B", "card": "#FFFFFF",
              "cells": ["#F1F2F4", "#1A3A6B"], "cell_text": ["#1B1B1B", "#FFFFFF"]},
    "dark": {"Low": "#009E73", "Moderate": "#E69F00", "High": "#D55E00", "Severe": "#C2477A",
             "accent": "#8FB3E8", "text": "#E5E7EB", "card": "#16213A",
             "cells": ["#1F2937", "#8FB3E8"], "cell_text": ["#F9FAFB", "#0F172A"]},
}
NAVY, GOLD = "#1A3A6B", "#F2C230"

LEVEL_MEANING = {"Low": "Serious flooding unlikely", "Moderate": "Some flooding possible",
                 "High": "Serious flooding likely", "Severe": "Severe flooding very likely"}
RESULT_TEXT = {
    "Low": "Flooding is unlikely to be serious under these conditions.",
    "Moderate": "Some flooding is possible. Monitor the weather and keep drainage clear.",
    "High": "Serious flooding is likely. Prepare for possible evacuation of low-lying areas.",
    "Severe": "Severe flooding is very likely. Treat this barangay as a priority for preparation.",
}

DISCLAIMER = ("**For educational use only.** This model was trained on a synthetic dataset made for a "
              "class project. Its predictions must not be used for real disaster, evacuation or "
              "planning decisions.")

# Every number input: label, allowed range, step, number format and help text.
NUMBER_FIELDS = {
    "elevation_m": ("Elevation (m above sea level)", 0.0, 300.0, 1.0, "%.1f",
                    "Height of the barangay above sea level. Low-lying areas flood more easily."),
    "slope_deg": ("Slope of the land (degrees)", 0.0, 60.0, 0.5, "%.1f",
                  "Average steepness of the land. Flat land drains rainwater more slowly."),
    "dist_to_river_m": ("Distance to the nearest river (m)", 0.0, 20000.0, 50.0, "%.0f",
                        "Straight-line distance from the barangay centre to the nearest river."),
    "dist_to_coast_m": ("Distance to the coast (m)", 0.0, 50000.0, 100.0, "%.0f",
                        "Straight-line distance from the barangay centre to the coastline."),
    "rainfall_24h_mm": ("Rainfall in the last 24 hours (mm)", 0.0, 600.0, 5.0, "%.0f",
                        "Total rain that fell in the last 24 hours."),
    "past_flood_events_5yr": ("Floods in the past 5 years", 0, 20, 1, "%d",
                              "Number of flood events recorded in the barangay in the past 5 years. Whole number."),
    "population_density": ("Population density (people per km²)", 0.0, 60000.0, 100.0, "%.0f",
                           "Number of residents per square kilometre."),
    "impervious_surface_ratio": ("Share of paved or built-up ground (0 to 1)", 0.0, 1.0, 0.05, "%.2f",
                                 "Share of the ground covered by roads, roofs and pavement, where rain cannot soak in."),
}
SHORT_NAMES = {"elevation_m": "Elevation", "slope_deg": "Slope", "dist_to_river_m": "Distance to river",
               "dist_to_coast_m": "Distance to coast", "rainfall_24h_mm": "Rainfall, 24 h",
               "past_flood_events_5yr": "Past floods, 5 yr", "population_density": "Population density",
               "impervious_surface_ratio": "Paved or built-up ground", "drainage_condition": "Drainage",
               "soil_type": "Soil type", "high_tide_during_rain": "High tide during rain"}
UNITS = {"elevation_m": " m", "dist_to_river_m": " m", "dist_to_coast_m": " m", "rainfall_24h_mm": " mm",
         "population_density": " per km²", "slope_deg": "°"}

# Examples use the same column names as the model.
EXAMPLES = {
    "Low-risk example": {"elevation_m": 60.0, "slope_deg": 8.0, "dist_to_river_m": 3000.0, "dist_to_coast_m": 9000.0,
                         "rainfall_24h_mm": 40.0, "past_flood_events_5yr": 0, "population_density": 500.0,
                         "impervious_surface_ratio": 0.2, "soil_type": "Sandy", "drainage_condition": "Good",
                         "high_tide_during_rain": 0},
    "High-risk example": {"elevation_m": 18.2, "slope_deg": 11.0, "dist_to_river_m": 953.0, "dist_to_coast_m": 3162.0,
                          "rainfall_24h_mm": 143.0, "past_flood_events_5yr": 1, "population_density": 1212.0,
                          "impervious_surface_ratio": 0.66, "soil_type": "Clay", "drainage_condition": "Poor",
                          "high_tide_during_rain": 1},
}

MAX_BATCH_ROWS = 5000

# Page styling. Containers with a key get a CSS class named st-key-<key>, which is how the header
# and the cards are styled. If Streamlit changes, the app still works and only loses these looks.
PAGE_CSS = """<style>
/* Hide the + and - buttons on number boxes. */
[data-testid="stNumberInputStepUp"], [data-testid="stNumberInputStepDown"] {display: none;}
/* Page width and side spacing, shared with the header so they line up. */
[data-testid="stMain"] {overflow-x: hidden;}
[data-testid="stMainBlockContainer"] {padding: 0 2rem 3rem 2rem; max-width: 1250px;}
/* Keep Streamlit's top toolbar (Share, star, GitHub, menu) in a matching navy strip at the top
   with empty areas click-through; .st-key-app_header adds top padding so nav links sit below it. */
header[data-testid="stHeader"] {background: NAVY !important; pointer-events: none !important;}
header[data-testid="stHeader"] * {pointer-events: none !important;}
header[data-testid="stHeader"] button, header[data-testid="stHeader"] button *, header[data-testid="stHeader"] a, header[data-testid="stHeader"] a *, header[data-testid="stHeader"] [role="button"], header[data-testid="stHeader"] [role="button"] * {pointer-events: auto !important; color: #FFFFFF !important;}
/* Navy header across the full width, with a gold line under it. */
.st-key-app_header {background: NAVY; border-bottom: 3px solid GOLD;
    width: 100vw !important; max-width: none !important; margin: -1rem 0 0.6rem calc(50% - 50vw);
    padding: 4.2rem max(2rem, calc(50vw - 625px + 2rem)) 1.1rem max(2rem, calc(50vw - 625px + 2rem));}
.st-key-app_header p {margin: 0;}
.st-key-app_header .kicker {font-size: 0.7rem; letter-spacing: 0.08em; color: #C9D4E6; line-height: 1.4;}
.st-key-app_header .title {font-size: 1.25rem; font-weight: 600; color: #FFFFFF; line-height: 1.3;}
.st-key-app_header a {background: transparent; border-radius: 4px; padding: 0.25rem 0.7rem;}
.st-key-app_header a p {color: #DCE4F0 !important; white-space: nowrap;}
.st-key-app_header a:hover {background: rgba(255,255,255,0.12);}
.st-key-app_header .st-key-nav_on a {background: #FFFFFF;}
.st-key-app_header .st-key-nav_on a p {color: NAVY !important; font-weight: 600;}
/* Cards: tint from currentColor so light/dark toggles stay readable immediately without a rerun. */
[class*="st-key-card_"] {background: color-mix(in srgb, currentColor 4%, transparent); border-radius: 6px;}
/* Score boxes get the same theme-adaptive fill and small capital labels. */
[data-testid="stMetric"] {background: color-mix(in srgb, currentColor 4%, transparent);}
[data-testid="stMetricLabel"] p {text-transform: uppercase; font-size: 0.72rem; letter-spacing: 0.04em;}
/* Numbered circles on section titles. */
.num {display: inline-flex; align-items: center; justify-content: center; width: 1.4rem; height: 1.4rem;
    border-radius: 50%; background: ACCENT; color: NUMTEXT; font-size: 0.8rem; font-weight: 600; margin-right: 0.5rem;}
</style>"""


# ---------------------------------------------------------------- model helpers

@st.cache_resource
def load_model():
    model = joblib.load(APP_DIR / "flood_model.joblib")
    with open(APP_DIR / "model_info.json") as f:
        info = json.load(f)
    return model, info


def levels_from_proba(proba, threshold):
    """Decision rule from notebook Section 4.6. If the chances of High and Severe together reach
    the threshold, the barangay is flagged as whichever of the two is likelier."""
    proba = np.atleast_2d(proba)
    if threshold is None:
        return proba.argmax(axis=1)
    flagged = proba[:, 2] + proba[:, 3] >= threshold
    upper = np.where(proba[:, 3] > proba[:, 2], 3, 2)
    lower = np.where(proba[:, 1] > proba[:, 0], 1, 0)
    return np.where(flagged, upper, lower)


def explain(model, row, info, level, top=3):
    """Replace one input at a time with a typical value and measure how much the chance of the
    predicted level falls. The biggest falls are the inputs pushing the barangay toward it."""
    base = model.predict_proba(row)[0][level]
    effects = {}
    for col in row.columns:
        changed = row.copy()
        changed[col] = info["reference_values"][col]
        effects[col] = base - model.predict_proba(changed)[0][level]
    effects = pd.Series(effects).sort_values(ascending=False)
    return effects[effects > 0.01].head(top)


def show_value(col, value):
    if col == "high_tide_during_rain":
        return "Yes" if value == 1 else "No"
    if col == "impervious_surface_ratio":
        return f"{value:.0%}"
    if isinstance(value, str):
        return value
    number = f"{value:,.0f}" if float(value).is_integer() else f"{value:,.1f}"
    return number + UNITS.get(col, "")


def palette():
    """Colours for the light or dark theme the viewer is using."""
    return COLORS["dark"] if st.context.theme.type == "dark" else COLORS["light"]


# ---------------------------------------------------------------- small display pieces

def page_css():
    colors = palette()
    num_text = "#FFFFFF" if colors is COLORS["light"] else "#0F172A"
    css = PAGE_CSS
    for name, value in [("NAVY", NAVY), ("GOLD", GOLD), ("ACCENT", colors["accent"]),
                        ("NUMTEXT", num_text)]:
        css = css.replace(name, value)
    st.markdown(css, unsafe_allow_html=True)


def app_header(pages, current):
    """Navy bar with the title on the left and the page links on the right."""
    with st.container(key="app_header", horizontal=True, vertical_alignment="center"):
        st.markdown('<div class="kicker">CS 105 CLASS PROJECT</div>'
                    '<div class="title">Barangay Flood Risk Assessment</div>', unsafe_allow_html=True, width="stretch")
        with st.container(horizontal=True, horizontal_alignment="right", width="content", gap="small"):
            for i, page in enumerate(pages):
                key = "nav_on" if page.title == current.title else f"nav_{i}"
                st.container(key=key, width="content").page_link(page, label=page.title)


def intro(text):
    st.caption(text)


def card(name):
    """A bordered box. The key gives it the card style from PAGE_CSS."""
    return st.container(border=True, key=f"card_{name}")


def card_title(text, number=None):
    circle = f'<span class="num">{number}</span>' if number else ""
    st.markdown(f'<div style="font-weight:600; font-size:1.02rem; margin-bottom:0.2rem;">{circle}{text}</div>',
                unsafe_allow_html=True)


def footer():
    st.divider()
    st.caption(DISCLAIMER)


def swatch(color):
    return (f'<span style="display:inline-block; width:0.8rem; height:0.8rem; border-radius:3px; '
            f'background:{color}; margin-right:0.5rem; vertical-align:middle;"></span>')


def result_card(name):
    # The text colour is not set, so it follows the light or dark theme.
    color = palette()[name]
    st.markdown(
        f"""<div style="border-left:7px solid {color}; background:{color}14; padding:0.8rem 1.1rem;
        border-radius:4px; margin-bottom:0.4rem;">
        <div style="font-size:0.72rem; letter-spacing:0.05em; opacity:0.75;">ASSESSMENT RESULT</div>
        <div style="font-size:1.9rem; font-weight:700; letter-spacing:0.02em; line-height:1.25;">{name.upper()} RISK</div>
        <div>{RESULT_TEXT[name]}</div></div>""",
        unsafe_allow_html=True)


def empty_state():
    colors = palette()
    legend = "".join(f'<div style="margin:0.35rem 0;">{swatch(colors[lvl])}<b>{lvl}</b>: {LEVEL_MEANING[lvl]}</div>'
                     for lvl in RISK_ORDER)
    st.markdown(
        f"""<div style="border:1px dashed rgba(128,128,128,0.55); border-radius:6px; padding:1.2rem 1.4rem;">
        <div style="font-weight:600; font-size:1.05rem;">Your result will appear here</div>
        <div style="opacity:0.8; margin-bottom:0.8rem;">Fill in the three sections or try an example, then press Assess.</div>
        {legend}</div>""",
        unsafe_allow_html=True)


def level_bar_chart(values, title, fmt=".0%", height=170):
    colors = palette()
    data = pd.DataFrame({"Level": RISK_ORDER, "Value": values})
    scale = alt.Scale(domain=[0, max(1, max(values))]) if fmt == ".0%" else alt.Undefined
    base = alt.Chart(data).encode(y=alt.Y("Level:N", sort=RISK_ORDER, title=None, axis=alt.Axis(labelOverlap=False)),
                                  x=alt.X("Value:Q", title=title, axis=alt.Axis(format=fmt), scale=scale))
    bars = base.mark_bar(cornerRadiusEnd=4).encode(
        color=alt.Color("Level:N", scale=alt.Scale(domain=RISK_ORDER, range=[colors[l] for l in RISK_ORDER]),
                        legend=None),
        tooltip=["Level", alt.Tooltip("Value:Q", format=fmt)])
    # Mid-slate label color stays readable on both light and dark chart canvases before a rerun.
    labels = base.mark_text(align="left", dx=4, color="#767E8A", fontWeight=600).encode(
        text=alt.Text("Value:Q", format=fmt))
    return (bars + labels).properties(height=height)


# ---------------------------------------------------------------- input checks

def check_values(values):
    """Return a list of problems with one barangay's inputs. Empty list means the inputs are fine."""
    problems = []
    for col, (label, low, high, *_rest) in NUMBER_FIELDS.items():
        value = values.get(col)
        if value is None or pd.isna(value):
            problems.append(f"{label} is required.")
        elif not low <= value <= high:
            problems.append(f"{label} must be between {low:g} and {high:g}.")
        elif col == "past_flood_events_5yr" and float(value) != int(value):
            problems.append(f"{label} must be a whole number.")
    return problems


def outside_training(row, info):
    return [SHORT_NAMES[c] for c, (lo, hi) in info["training_ranges"].items() if not lo <= row[c].iloc[0] <= hi]


# ---------------------------------------------------------------- predict page

def fill_form(values):
    """Put one barangay's values into the form. Paved ground is shown as a percent slider."""
    st.session_state.update({c: values[c] for c in NUMBER_FIELDS if c != "impervious_surface_ratio"})
    st.session_state["paved_pct"] = int(round(values["impervious_surface_ratio"] * 100))
    st.session_state["soil_type"] = values["soil_type"]
    st.session_state["drainage_condition"] = values["drainage_condition"]
    st.session_state["high_tide"] = "Yes" if values["high_tide_during_rain"] == 1 else "No"


def clear_form(info):
    """Empty the number boxes. The two sliders go back to the typical barangay."""
    ref = info["reference_values"]
    st.session_state.update({c: None for c in NUMBER_FIELDS})
    st.session_state["slope_deg"] = round(ref["slope_deg"] * 2) / 2
    st.session_state["paved_pct"] = int(round(ref["impervious_surface_ratio"] * 100))


def number_box(col, box, info):
    label, _lo, _hi, step, fmt, help_text = NUMBER_FIELDS[col]
    box.number_input(label, step=step, format=fmt, help=help_text, key=col)
    box.caption(f"Typical: {show_value(col, info['reference_values'][col])}")


def predict_page(model, info):
    intro("Estimate a barangay's flood risk level from its location, land, weather and history. "
          "Fill in the three sections or start from an example.")
    ref = info["reference_values"]

    # Starting values, set once per session.
    if "paved_pct" not in st.session_state:
        clear_form(info)
        st.session_state["soil_type"] = info["categories"]["soil_type"][0]
        st.session_state["drainage_condition"] = info["categories"]["drainage_condition"][0]
        st.session_state["high_tide"] = "No"
    st.session_state.setdefault("history", [])

    left, right = st.columns([1.15, 1], gap="large")
    with left:
        b1, b2, b3 = st.columns([1.3, 1.3, 0.8])
        for button, label in [(b1, "Low-risk example"), (b2, "High-risk example")]:
            if button.button(label, width="stretch"):
                fill_form(EXAMPLES[label])
                st.session_state.pop("last_result", None)
        if b3.button("Clear", width="stretch"):
            clear_form(info)
            st.session_state.pop("last_result", None)

        with st.form("inputs", border=False):
            with card("land"):
                card_title("Location and land", 1)
                c1, c2 = st.columns(2)
                number_box("elevation_m", c1, info)
                number_box("dist_to_river_m", c2, info)
                number_box("dist_to_coast_m", c1, info)
                c2.slider(NUMBER_FIELDS["slope_deg"][0], 0.0, 60.0, step=0.5, format="%.1f°", key="slope_deg",
                          help=NUMBER_FIELDS["slope_deg"][5])
                c2.caption(f"Typical: {show_value('slope_deg', ref['slope_deg'])}")
                c1.selectbox("Soil type", info["categories"]["soil_type"], key="soil_type",
                             help="Clay holds water and floods more easily. Sandy soil drains fastest.")
                c2.selectbox("Drainage condition", info["categories"]["drainage_condition"], key="drainage_condition",
                             help="General state of canals and drains in the barangay.")

            with card("weather"):
                card_title("Weather and history", 2)
                c3, c4 = st.columns(2)
                number_box("rainfall_24h_mm", c3, info)
                number_box("past_flood_events_5yr", c4, info)
                c3.radio("High tide during the rain?", ["No", "Yes"], horizontal=True, key="high_tide",
                         help="Whether the rain fell while the tide was high.")

            with card("people"):
                card_title("People and buildings", 3)
                c5, c6 = st.columns(2)
                number_box("population_density", c5, info)
                c6.slider("Paved or built-up ground (%)", 0, 100, step=1, format="%d%%", key="paved_pct",
                          help=NUMBER_FIELDS["impervious_surface_ratio"][5])
                c6.caption(f"Typical: {show_value('impervious_surface_ratio', ref['impervious_surface_ratio'])}")

            submitted = st.form_submit_button("Assess flood risk", type="primary", width="stretch")

        problems = []
        if submitted:
            values = {col: st.session_state[col] for col in NUMBER_FIELDS if col != "impervious_surface_ratio"}
            values["impervious_surface_ratio"] = st.session_state["paved_pct"] / 100
            problems = check_values(values)
            if problems:
                st.session_state.pop("last_result", None)
            else:
                make_prediction(model, info, values)

        show_history()

    with right:
        if problems:
            st.error("Please fix the following before assessing:\n\n" + "\n".join(f"- {p}" for p in problems))
        elif "last_result" in st.session_state:
            show_result(st.session_state["last_result"], info)
        else:
            empty_state()


def make_prediction(model, info, values):
    row = pd.DataFrame([{
        **{col: float(values[col]) for col in NUMBER_FIELDS if col != "past_flood_events_5yr"},
        "past_flood_events_5yr": int(values["past_flood_events_5yr"]),
        "drainage_condition": st.session_state["drainage_condition"],
        "soil_type": st.session_state["soil_type"],
        "high_tide_during_rain": 1 if st.session_state["high_tide"] == "Yes" else 0}])[model.feature_names_in_]
    try:
        proba = model.predict_proba(row)[0]
        level = int(levels_from_proba(proba, info["decision_threshold"])[0])
        reasons = explain(model, row, info, level)
    except Exception:
        st.error("Sorry, the prediction could not be made. Please check your inputs and try again.")
        return
    st.session_state["last_result"] = {"row": row, "proba": proba, "level": level, "reasons": reasons}
    st.session_state["history"].append({
        "Time": datetime.now().strftime("%H:%M:%S"),
        "Rainfall (mm)": row["rainfall_24h_mm"].iloc[0], "Elevation (m)": row["elevation_m"].iloc[0],
        "Drainage": row["drainage_condition"].iloc[0],
        "High tide": st.session_state["high_tide"],
        "Predicted level": RISK_ORDER[level], "Chance of that level": f"{proba[level]:.0%}"})


def show_result(result, info):
    row, proba, level, reasons = result["row"], result["proba"], result["level"], result["reasons"]
    name = RISK_ORDER[level]

    unusual = outside_training(row, info)
    if unusual:
        st.warning("Some values are outside the range the model was trained on, so this prediction is less "
                   "reliable: " + ", ".join(unusual) + ".", icon=":material/warning:")

    with card("result"):
        result_card(name)
        m1, m2 = st.columns(2)
        m1.metric(f"Chance of {name}", f"{proba[level]:.0%}", border=True)
        m2.metric("High or Severe", f"{proba[2] + proba[3]:.0%}", border=True,
                  help="The chances of High and Severe added together.")
        if level >= 2 and proba[level] < proba.max():
            st.info(f"Flagged as {name} because the chances of High and Severe together reach "
                    f"{proba[2] + proba[3]:.0%}. The model flags a barangay once this combined chance reaches "
                    f"{info['decision_threshold']:.0%}, so that fewer dangerous barangays are missed.",
                    icon=":material/info:")

    with card("chances"):
        card_title("Chance of each level")
        st.altair_chart(level_bar_chart(list(proba), "Chance", height=180), width="stretch")

    with card("why"):
        card_title("Why this result")
        if reasons.empty:
            st.write("No single input stands out. The result comes from several inputs together.")
        else:
            for col, effect in reasons.items():
                st.markdown(f"**{SHORT_NAMES[col]}: {show_value(col, row[col].iloc[0])}**, typical "
                            f"{show_value(col, info['reference_values'][col])}. Raises the chance of {name} by "
                            f"{effect:.0%}.")
            st.caption("Each input was swapped for a typical value to see how much the chance of this level changes.")


def show_history():
    history = st.session_state.get("history", [])
    if not history:
        return
    with st.expander(f"Predictions this session ({len(history)})", icon=":material/history:"):
        table = pd.DataFrame(history)
        st.dataframe(table, hide_index=True, width="stretch")
        c1, c2 = st.columns(2)
        c1.download_button("Download as CSV", table.to_csv(index=False), "prediction_history.csv", "text/csv",
                           width="stretch")
        if c2.button("Clear history", width="stretch"):
            st.session_state["history"] = []
            st.rerun()
        st.caption("History is kept only in this browser tab and is deleted when you close it. Nothing is stored on a server.")


# ---------------------------------------------------------------- batch page

def batch_page(model, info):
    intro("Assess many barangays at once from a CSV file.")
    columns = list(model.feature_names_in_)

    s1, s2, s3 = st.columns(3)
    with s1, card("step1"):
        card_title("Get the template", 1)
        st.caption("11 columns, one barangay per row. Extra columns such as a name are kept.")
        template = pd.DataFrame([{c: EXAMPLES[e][c] for c in columns} for e in EXAMPLES])
        template.insert(0, "barangay_name", ["Example A", "Example B"])
        st.download_button("Template CSV", template.to_csv(index=False), "batch_template.csv", "text/csv",
                           icon=":material/download:", width="stretch")
    with s2, card("step2"):
        card_title("Upload your file", 2)
        uploaded = st.file_uploader("Upload CSV", type="csv", label_visibility="collapsed")
    with s3:
        step3 = card("step3")
    with step3:
        card_title("Download the results", 3)

    with st.expander("What each column needs"):
        guide = pd.DataFrame({"Column": columns,
                              "What to enter": [NUMBER_FIELDS[c][0] if c in NUMBER_FIELDS else
                                                {"drainage_condition": "Good, Fair or Poor",
                                                 "soil_type": "Clay, Loam or Sandy",
                                                 "high_tide_during_rain": "1 for yes, 0 for no"}[c] for c in columns]})
        st.dataframe(guide, hide_index=True, width="stretch")

    if uploaded is None:
        step3.caption("Upload a file first.")
        footer()
        return
    results, valid = predict_file(model, info, uploaded, columns)
    if results is None:
        step3.caption("Fix the file and upload it again.")
        footer()
        return

    step3.caption("Your file plus the predicted level and a Problem column.")
    step3.download_button("Results CSV", results.to_csv(index=False), "flood_risk_predictions.csv", "text/csv",
                          type="primary", icon=":material/download:", width="stretch")

    n_valid = int(valid.sum())
    if n_valid < len(results):
        st.warning(f"{len(results) - n_valid} of {len(results)} rows could not be predicted. See the Problem column.",
                   icon=":material/warning:")
    if n_valid > 0:
        counts = results.loc[valid, "Predicted level"].value_counts().reindex(RISK_ORDER, fill_value=0)
        left, right = st.columns([1, 1.3])
        with left, card("summary"):
            card_title("Summary")
            r1 = st.columns(2)
            r2 = st.columns(2)
            for box, level in zip(r1 + r2, RISK_ORDER):
                box.metric(level, int(counts[level]), border=True)
        with right, card("counts"):
            card_title("Barangays by predicted level")
            st.altair_chart(level_bar_chart([int(v) for v in counts.values], "Barangays", fmt="d"), width="stretch")

    with card("results"):
        card_title("Results")
        st.dataframe(results, hide_index=True, width="stretch")
    footer()


def predict_file(model, info, uploaded, columns):
    """Read, check and predict an uploaded CSV. Returns the results table and which rows were valid,
    or None if the file itself cannot be used."""
    try:
        data = pd.read_csv(uploaded)
    except Exception:
        st.error("This file could not be read as a CSV. Please save it as CSV and try again.")
        return None, None
    if data.empty:
        st.error("The file has no rows.")
        return None, None
    if len(data) > MAX_BATCH_ROWS:
        st.error(f"Please upload at most {MAX_BATCH_ROWS:,} rows at a time.")
        return None, None
    missing = [c for c in columns if c not in data.columns]
    if missing:
        st.error("The file is missing these columns: " + ", ".join(missing) + ". Download the template to see the format.")
        return None, None

    # Clean and check every row.
    clean = data.copy()
    for c in NUMBER_FIELDS:
        clean[c] = pd.to_numeric(clean[c], errors="coerce")
    tide = clean["high_tide_during_rain"].astype(str).str.strip().str.lower()
    clean["high_tide_during_rain"] = tide.map({"1": 1, "0": 0, "1.0": 1, "0.0": 0, "yes": 1, "no": 0})
    for c in ["drainage_condition", "soil_type"]:
        clean[c] = clean[c].astype(str).str.strip().str.title()

    reasons = []
    for _, r in clean.iterrows():
        problems = check_values(r.to_dict())
        if r["drainage_condition"] not in info["categories"]["drainage_condition"]:
            problems.append("Drainage must be Good, Fair or Poor.")
        if r["soil_type"] not in info["categories"]["soil_type"]:
            problems.append("Soil type must be Clay, Loam or Sandy.")
        if pd.isna(r["high_tide_during_rain"]):
            problems.append("High tide must be 1 or 0.")
        reasons.append(" ".join(problems))
    valid = np.array([reason == "" for reason in reasons])

    results = data.copy()
    results["Predicted level"] = "Not predicted"
    results["Chance of that level"] = ""
    results["Chance of High or Severe"] = ""
    results["Problem"] = reasons
    if valid.any():
        try:
            proba = model.predict_proba(clean.loc[valid, columns])
        except Exception:
            st.error("Sorry, the predictions could not be made. Please check the file and try again.")
            return None, None
        levels = levels_from_proba(proba, info["decision_threshold"])
        results.loc[valid, "Predicted level"] = [RISK_ORDER[l] for l in levels]
        results.loc[valid, "Chance of that level"] = [f"{p[l]:.0%}" for p, l in zip(proba, levels)]
        results.loc[valid, "Chance of High or Severe"] = [f"{p[2] + p[3]:.0%}" for p in proba]
    return results, valid


# ---------------------------------------------------------------- about page

def confusion_chart(info):
    colors = palette()
    cm = pd.DataFrame([(RISK_ORDER[t], RISK_ORDER[p], n) for t, row in enumerate(info["confusion_matrix"])
                       for p, n in enumerate(row)], columns=["True level", "Predicted level", "Barangays"])
    half = cm["Barangays"].max() / 2
    base = alt.Chart(cm).encode(x=alt.X("Predicted level:N", sort=RISK_ORDER, axis=alt.Axis(labelAngle=0)),
                                y=alt.Y("True level:N", sort=RISK_ORDER))
    heat = base.mark_rect(cornerRadius=3).encode(
        color=alt.Color("Barangays:Q", scale=alt.Scale(range=colors["cells"]), legend=None),
        tooltip=["True level", "Predicted level", "Barangays"])
    # Dark text on light cells and light text on dark cells.
    text = base.mark_text(fontSize=14).encode(
        text="Barangays:Q",
        color=alt.condition(alt.datum.Barangays > half, alt.value(colors["cell_text"][1]),
                            alt.value(colors["cell_text"][0])))
    return (heat + text).properties(height=320)


def about_page(info):
    intro(f"How well the model did on {info['test_rows']} barangays it never saw during training.")
    m = info["test_metrics"]
    cm_rows = np.array(info["confusion_matrix"])
    flagged = cm_rows[2:, 2:].sum() / cm_rows[2:].sum()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Accuracy", f"{m['accuracy']:.1%}", border=True)
    c2.metric("Macro F1", f"{m['f1_macro']:.3f}", border=True,
              help="The average F1 score over the four levels, so each level counts equally.")
    c3.metric("Macro ROC AUC", f"{m['roc_auc_macro_ovr']:.3f}", border=True,
              help="How well the model ranks each level above the others. 0.5 is guessing and 1 is perfect.")
    c4.metric("High or Severe flagged", f"{flagged:.0%}", border=True,
              help="Truly High or Severe test barangays that the model flagged as High or Severe.")

    g1, g2, g3 = st.columns(3)
    with g1, card("recall"):
        card_title("Recall by level")
        st.altair_chart(level_bar_chart([info["per_class_recall"][l] for l in RISK_ORDER], "Share correct",
                                        height=320), width="stretch")
        st.caption("Share of each true level the model got right.")
    with g2, card("matrix"):
        card_title("Confusion matrix")
        st.altair_chart(confusion_chart(info), width="stretch")
        st.caption("Rows are the true levels, columns are the predictions.")
    with g3, card("importance"):
        card_title("What the model relies on")
        imp = pd.DataFrame({"Input": [SHORT_NAMES[c] for c in info["permutation_importance"]],
                            "Drop in macro F1": list(info["permutation_importance"].values())})
        chart = alt.Chart(imp).mark_bar(color=palette()["accent"], cornerRadiusEnd=4).encode(
            y=alt.Y("Input:N", sort="-x", title=None, axis=alt.Axis(labelOverlap=False, labelLimit=170)),
            x=alt.X("Drop in macro F1:Q"),
            tooltip=["Input", alt.Tooltip("Drop in macro F1:Q", format=".3f")])
        st.altair_chart(chart.properties(height=320), width="stretch")
        st.caption("How much macro F1 falls when each input is shuffled. Longer bars matter more.")

    t1, t2, t3 = st.columns(3)
    with t1, card("model"):
        card_title("The model")
        st.write(f"{info['model_name']}, an ensemble of 300 decision trees with balanced class weights, inside a "
                 "pipeline that fills blanks, scales numbers and encodes categories. It was chosen from five models "
                 "using repeated cross validation and a weighted decision matrix of performance, safety, stability, "
                 "explainability and speed.")
        st.write(f"A barangay is flagged as High or Severe once the chances of those two levels together reach "
                 f"{info['decision_threshold']:.0%}. This catches more dangerous barangays at the cost of a few more "
                 "false alarms.")
    with t2, card("data"):
        card_title("The data")
        st.write(f"S3 Barangay Flood Risk: a synthetic dataset of 1,800 barangays in a Western Visayas setting, "
                 f"provided by the CS 105 instructor. {info['train_rows']:,} were used for training and "
                 f"{info['test_rows']} were kept aside for one final test.")
        st.write("Light or dark mode can be changed from the menu at the top right, under Settings.")
    with t3, card("limits"):
        card_title("Limitations")
        st.markdown(
            "- The data is synthetic, so the patterns the model learned are not real-world facts.\n"
            "- About one in five truly High or Severe test barangays was still predicted Low or Moderate. "
            "These looked safe on rainfall, elevation and drainage.\n"
            "- Moderate is the hardest level to recognise because it overlaps with Low and High.\n"
            "- The model should support the judgement of DRRM officers and never replace it.")
    footer()


# ---------------------------------------------------------------- main

def main():
    st.set_page_config(page_title="Barangay Flood Risk Classifier", page_icon="🌊", layout="wide")
    page_css()

    try:
        model, info = load_model()
    except Exception:
        st.error("The model files could not be loaded. Make sure flood_model.joblib and model_info.json are in the "
                 "app folder.")
        st.caption(DISCLAIMER)
        return

    def predict():
        predict_page(model, info)
        footer()

    def batch():
        batch_page(model, info)

    def about():
        about_page(info)

    # Streamlit's own menu is hidden. The page links are drawn inside the navy header instead.
    pages = [st.Page(predict, title="Predict", default=True),
             st.Page(batch, title="Batch prediction", url_path="batch"),
             st.Page(about, title="About the model", url_path="about")]
    page = st.navigation(pages, position="hidden")
    app_header(pages, page)
    page.run()


main()
