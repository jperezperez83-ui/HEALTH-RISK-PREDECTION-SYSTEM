"""Dengue Risk Prediction System for Caraga (Region XIII), 2016-2020."""
from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, recall_score

FEATURES = ["month_num", "cases", "prev_cases", "avg_3"]

st.set_page_config(page_title="Caraga Dengue Risk", layout="wide")


@st.cache_data
def load_data():
    df = pd.read_csv(Path(__file__).parent / "ph_dengue_cases2016-2020.csv")
    df = df[df["Region"] == "Region XIII"].copy()
    df["date"] = pd.to_datetime(df["Month"] + " " + df["Year"].astype(str), format="%B %Y")
    return df.sort_values("date").reset_index(drop=True)


def to_csv(df):
    return df.to_csv(index=False).encode("utf-8-sig")


st.title("Dengue Risk Prediction System")
st.caption("Caraga (Region XIII), 2016-2020. Regional data, not specific to Bunawan.")

if not st.session_state.get("logged_in"):
    st.subheader("Log in")
    user = st.text_input("Username")
    pw = st.text_input("Password", type="password")
    if st.button("Log in"):
        if user == "healthworker" and pw == "demo123":
            st.session_state["logged_in"] = True
            st.rerun()
        st.error("Wrong username or password.")
    st.caption("Demo login: healthworker / demo123")
    st.stop()

raw = load_data()
columns = ["Year", "Month", "Region", "Dengue_Cases", "Dengue_Deaths"]
data = raw.copy()
data["month_num"] = data["date"].dt.month
data["cases"] = data["Dengue_Cases"]
data["prev_cases"] = data["cases"].shift(1)
data["avg_3"] = data["cases"].rolling(3).mean()
data["next_cases"] = data["cases"].shift(-1)
data["next_date"] = data["date"].shift(-1)
data = data.dropna(subset=["prev_cases", "avg_3"])
known = data.dropna(subset=["next_cases"])
train = known[known["next_date"] < "2019-01-01"]
test = known[known["next_date"] >= "2019-01-01"]

# "High" = next month is above the 2016-2018 average
average = train["next_cases"].mean()
y_train = train["next_cases"] > average
y_test = test["next_cases"] > average
model = RandomForestClassifier(n_estimators=200, min_samples_leaf=3, random_state=42)
model.fit(train[FEATURES], y_train)
pred = model.predict(test[FEATURES])

page = st.sidebar.radio("Menu", ["Dashboard", "Predict risk", "Reports"])
st.sidebar.download_button("Download all Caraga data (CSV)", to_csv(raw[columns]),
                           "caraga_dengue_2016_2020.csv", "text/csv")
if st.sidebar.button("Log out"):
    st.session_state["logged_in"] = False
    st.rerun()

if page == "Dashboard":
    first, last = st.slider("Years", 2016, 2020, (2016, 2020))
    view = raw[raw["Year"].between(first, last)]
    peak = view.loc[view["Dengue_Cases"].idxmax()]
    a, b, c = st.columns(3)
    a.metric("Total cases", f"{view['Dengue_Cases'].sum():,}")
    b.metric("Total deaths (as recorded)", f"{view['Dengue_Deaths'].sum():,}")
    c.metric("Peak month", peak["date"].strftime("%b %Y"))
    if (view["Dengue_Deaths"] > view["Dengue_Cases"]).any():
        st.warning("Data problem: some months record more deaths than cases, "
                   "so the death figures are not reliable.")
    st.subheader("Monthly cases")
    st.line_chart(view.set_index("date")["Dengue_Cases"])
    st.subheader("Cases per year")
    st.bar_chart(view.groupby("Year")["Dengue_Cases"].sum())
    st.subheader("Data")
    st.dataframe(view[columns], hide_index=True)
    st.download_button("Download selected years (CSV)", to_csv(view[columns]),
                       f"caraga_dengue_{first}_{last}.csv", "text/csv")

elif page == "Predict risk":
    month = st.selectbox("Current month", range(1, 13),
                         format_func=lambda m: pd.Timestamp(2020, m, 1).strftime("%B"))
    two_ago = st.number_input("Cases two months ago", 0, 10000, 400)
    before = st.number_input("Cases last month", 0, 10000, 400)
    now = st.number_input("Cases this month", 0, 10000, 400)
    if st.button("Predict next month"):
        x = pd.DataFrame([[month, now, before, (two_ago + before + now) / 3]], columns=FEATURES)
        high = model.predict(x)[0]
        show = st.error if high else st.success
        show(f"{'High' if high else 'Low'} risk next month "
             f"(High means more than {average:.0f} cases)")

else:
    report = pd.DataFrame({
        "Month predicted": test["next_date"].dt.strftime("%b %Y"),
        "Actual cases": test["next_cases"].astype(int),
        "Predicted risk": ["High" if p else "Low" for p in pred],
        "Actual risk": ["High" if y else "Low" for y in y_test],
    })
    a, b = st.columns(2)
    a.metric("Accuracy, 2019-2020", f"{accuracy_score(y_test, pred):.0%}")
    b.metric("High-risk months caught", f"{recall_score(y_test, pred, zero_division=0):.0%}")
    st.dataframe(report, hide_index=True)
    st.download_button("Download report (CSV)", to_csv(report),
                       "caraga_risk_report.csv", "text/csv")
