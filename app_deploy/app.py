"""Redirect page for the original Streamlit dashboard.

The dashboard moved to a static page on 29 Dec 2026. CVs already sent link to this
Streamlit app, so it stays up and points visitors to the new page. The original
dashboard code is in git history (app_deploy/app.py at commit ceef528).
"""
import streamlit as st

NEW_URL = "https://rodrigofch7.github.io/nyc-property-tax/"
REPO_URL = "https://github.com/Rodrigofch7/nyc_property_taxes_local"

st.set_page_config(page_title="NYC Property Tax Assessment", layout="centered")

st.title("This dashboard has moved")
st.write(
    "The NYC property tax horizontal-equity audit now lives on Rodrigo França Chaves's website, "
    "with the current results and a lookup of 1,000 sample properties."
)
st.link_button("Open the dashboard", NEW_URL, type="primary")
st.caption(f"New address: [{NEW_URL}]({NEW_URL}). Code and method: [GitHub repository]({REPO_URL}).")
st.caption("A course project by Ahmed Raza Khan Lodhi, Muhammad Faizan Imran and Rodrigo França Chaves.")
