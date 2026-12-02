"""TourWise: Tourist Attraction Recommender, project dashboard + live tools.

Run:  python -m streamlit run app/streamlit_app.py

Pages: Overview, Data and cleaning, Exploratory analysis, Models and method, Results,
Fairness and segments, Discussion, Recommendation demo, Trip planner, Attraction explorer,
About and reproduce. Everything is read from data/processed and reports/ (produced by
scripts/01_build_dataset.py, 02_run_experiments.py and 03_extra_analysis.py).
"""
import json
import sys
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from touristrec import config  # noqa: E402
from touristrec.pipeline import fit_models, make_hybrid  # noqa: E402
from touristrec.prepare import load_processed  # noqa: E402
from touristrec.recommend import (ColdStartRecommender, explain, list_stats, plan_trip, rerank,  # noqa: E402
                                  score_breakdown, similar_items, top_n_table)
from touristrec.splits import temporal_leave_one_out, to_matrix  # noqa: E402

NAVY, TEAL, GREY, AMBER = "#0B2545", "#13A89E", "#8D99AE", "#E09F3E"
AUTHOR = "Halima Mahdi Mohammed · ID 670315"
REPO = "https://github.com/halima-04/TourWise-Tourist-Recommender"
REPORTS, PROC = Path(config.REPORTS_DIR), Path(config.PROCESSED_DIR)
DEFAULT_W = {"svd": 1.0, "knn": 0.5, "content": 0.25, "pop": 0.0}

st.set_page_config(page_title="TourWise: Tourist Attraction Recommender", page_icon="\U0001F9ED", layout="wide")
st.markdown(
    f"""<style>
    h1, h2, h3 {{ color: {NAVY}; }}
    h2 {{ border-bottom: 3px solid {TEAL}; padding-bottom: 4px; }}
    [data-testid="stMetricValue"] {{ color: {NAVY}; }}
    .step {{ background:{NAVY}; color:white; padding:6px 12px; border-radius:6px; margin:2px; display:inline-block; font-size:0.85rem; }}
    .step.alt {{ background:{TEAL}; }}
    </style>""", unsafe_allow_html=True)


# ----------------------------------------------------------------------------- loaders
@st.cache_data(show_spinner="Loading data...")
def get_data():
    return load_processed()


@st.cache_data
def get_splits():
    inter, _, _ = get_data()
    tr, va, te, info = temporal_leave_one_out(inter)
    return len(tr), len(va), len(te), info


@st.cache_data
def get_table(name):
    p = REPORTS / name
    return pd.read_csv(p, index_col=0) if p.exists() else None


@st.cache_data
def get_csv(name):
    p = REPORTS / name
    return pd.read_csv(p) if p.exists() else None


@st.cache_data
def get_json(path):
    p = Path(path)
    return json.loads(p.read_text()) if p.exists() else None


@st.cache_resource(show_spinner="Training models (first time only, about a minute)...")
def get_models():
    inter, items, users = get_data()
    R = to_matrix(inter, len(users), len(items))
    sf = get_json(REPORTS / "svd_factors.json")
    models = fit_models(R, items, sf["n_factors"] if sf else 32)
    models["hybrid"] = make_hybrid(models, R, get_json(REPORTS / "hybrid_weights.json") or DEFAULT_W)
    return models, ColdStartRecommender(items)


@st.cache_resource
def get_cold():
    return ColdStartRecommender(get_data()[1])


try:
    inter, items, users = get_data()
except FileNotFoundError as e:
    st.error(str(e))
    st.stop()

report = get_json(PROC / "cleaning_report.json") or {}
res = get_table("results_ranking.csv")
rate = get_table("results_rating.csv")


# ----------------------------------------------------------------------------- helpers
def hbar(series: pd.Series, title: str, top: int = 15, color: str = TEAL):
    df = series.head(top).rename_axis("name").reset_index(name="count")
    st.markdown(f"**{title}**")
    st.altair_chart(
        alt.Chart(df).mark_bar(color=color).encode(
            x=alt.X("count:Q", title=None), y=alt.Y("name:N", sort="-x", title=None),
            tooltip=["name", "count"]).properties(height=24 * len(df) + 20, width="container"))


def log_bars(labels, values, title):
    df = pd.DataFrame({"stage": labels, "count": values})
    base = alt.Chart(df).encode(y=alt.Y("stage:N", sort=None, title=None))
    bars = base.mark_bar(color=TEAL).encode(x=alt.X("count:Q", scale=alt.Scale(type="log"), title="count (log scale)"))
    txt = base.mark_text(align="left", dx=4, color=NAVY).encode(x="count:Q", text=alt.Text("count:Q", format=","))
    st.markdown(f"**{title}**")
    st.altair_chart((bars + txt).properties(height=40 * len(df) + 20, width="container"))


def steps(labels):
    html = " → ".join(f"<span class='step{' alt' if i % 2 else ''}'>{l}</span>" for i, l in enumerate(labels))
    st.markdown(html, unsafe_allow_html=True)


def val(model, metric):
    return float(res.loc[model, metric]) if res is not None and model in res.index and metric in res else None


def need(df, what, script="02_run_experiments.py"):
    if df is None:
        st.warning(f"{what} not found in `reports/`. Run `scripts/{script}` and copy `reports/` here.")
        return False
    return True


def download(df, label, fname, index=False):
    st.download_button(label, df.to_csv(index=index).encode("utf-8"), file_name=fname, mime="text/csv")


POP, CONTENT, KNN, SVD, SVDD, HYB = ("Popularity (baseline)", "Content-based", "Item-kNN CF", "SVD (MF)",
                                     "SVD pop-discounted", "Hybrid (SVD+kNN+content)")


# ----------------------------------------------------------------------------- pages
def page_overview():
    st.title("\U0001F9ED TourWise: Tourist Attraction Recommender")
    st.caption(f"DSA 4060XA Recommender Systems · Individual project · USIU-Africa · {AUTHOR}")
    st.markdown(
        "**Problem.** A traveller faces thousands of possible attractions worldwide. This project builds a "
        "recommender that uses evidence about *users*, *attractions* and their *interactions* to suggest "
        "the Top-10 attractions a specific traveller is most likely to visit next, taking location, budget, "
        "interests and ratings into account.")
    c = st.columns(3)
    c[0].markdown("**Users**  \nAnonymised Foursquare travellers")
    c[1].markdown("**Items**  \nTourist attractions: museums, landmarks, parks, beaches, temples, zoos")
    c[2].markdown("**Interaction**  \nA check-in at an attraction (implicit feedback)")

    st.subheader("Pipeline")
    steps(["Raw data", "Cleaning", "EDA", "Interaction matrix", "Baseline", "Personalised model",
           "Advanced model", "Evaluation", "Top-N recommendations", "Prototype"])

    st.subheader("Final dataset at a glance")
    n_u, n_i, n_x = len(users), len(items), len(inter)
    m = st.columns(6)
    m[0].metric("Users", f"{n_u:,}")
    m[1].metric("Attractions", f"{n_i:,}")
    m[2].metric("Interactions", f"{n_x:,}")
    m[3].metric("Countries", items["country"].nunique())
    m[4].metric("Cities", items["city"].nunique())
    m[5].metric("Sparsity", f"{1 - n_x / (n_u * n_i):.2%}")

    if res is not None and val(POP, "HR@10") and val(HYB, "HR@10"):
        st.subheader("Headline result")
        best_name = res["NDCG@10"].idxmax()
        c = st.columns(3)
        c[0].metric("Popularity baseline HR@10", f"{val(POP, 'HR@10'):.3f}")
        c[1].metric(f"Best model: {best_name}", f"{val(best_name, 'HR@10'):.3f}",
                    f"{val(best_name, 'HR@10') / val(POP, 'HR@10'):.1f}x the baseline")
        c[2].metric("Best NDCG@10", f"{val(best_name, 'NDCG@10'):.3f}",
                    f"{val(best_name, 'NDCG@10') / val(POP, 'NDCG@10'):.1f}x the baseline")
        st.caption("HR@10 = share of travellers whose actually-visited next attraction appears in their Top-10 list.")

    st.subheader("How to use this dashboard")
    st.markdown(
        "- **Data and cleaning:** where the data comes from, what is real and what is synthetic, and what was filtered.\n"
        "- **Exploratory analysis:** sparsity, popularity long tail, themes, countries and a world map.\n"
        "- **Models and method:** the split, the five recommenders and how they were tuned.\n"
        "- **Results:** accuracy with confidence intervals, beyond-accuracy comparison, rating prediction.\n"
        "- **Fairness and segments:** who the models work well for, and which countries and themes get recommended.\n"
        "- **Discussion:** cold start, popularity bias, privacy, fairness, explainability, limitations.\n"
        "- **Recommendation demo:** a personalised Top-10 with explanations, a variety / hidden-gems control and a score breakdown.\n"
        "- **Trip planner:** a day-by-day plan for a destination, interests and budget.\n"
        "- **Attraction explorer:** pick an attraction and see similar places.\n"
        "- **About and reproduce:** how to rerun everything, plus the dataset citation.")


def page_data():
    st.title("Data and cleaning")
    st.header("1. Source")
    st.markdown(
        "**Foursquare Global-scale Check-in Dataset** (Yang, Zhang, Chen and Qu, 2015). Real check-ins from April 2012 "
        "to September 2013: 33,278,683 check-ins by 266,909 users at 3,680,126 venues in 415 cities across 77 countries. "
        "Source: sites.google.com/site/yangdingqi/home/foursquare-dataset")
    st.header("2. Real vs synthetic")
    st.markdown("The real data has no price, budget or rating, which this topic needs, so those were **synthesised** "
                "with seeded, documented rules (`src/touristrec/synth.py`). Ranking evaluation uses only the real held-out check-ins.")
    st.table(pd.DataFrame([
        ["Users, venues, check-ins, timestamps", "Foursquare file", "Real"],
        ["GPS location, venue category, country", "Foursquare file", "Real"],
        ["Theme (7 tourism themes), nearest major city", "Derived from category / GPS", "Real-derived"],
        ["User home country, theme interest shares", "Derived from visits", "Real-derived"],
        ["Price level, entry fee (USD), visit hours", "Rules by theme and country cost level", "Synthetic"],
        ["User budget level, max entry fee", "From price of visited places + noise", "Synthetic"],
        ["Rating (1-5)", "Item quality + user bias + interest match + repeats − budget overshoot + noise", "Synthetic"],
    ], columns=["Field", "How obtained", "Type"]).set_index("Field"))

    st.header("3. Cleaning and filtering")
    st.markdown(
        "1. **Attraction filter:** keep venues whose Foursquare category maps to a tourism theme (museums, landmarks, parks, beaches, "
        "temples, zoos...). Food, shops, offices, transport and similar are excluded.\n"
        "2. **De-duplicate** identical check-ins and **aggregate** to one row per user–attraction pair (implicit feedback).\n"
        "3. **k-core filter:** keep users with at least 5 attractions and attractions with at least 5 visitors, repeated until stable.\n"
        "4. **User cap:** a seeded random sample of 15,000 users keeps the project fast, followed by the k-core filter again.\n"
        "5. **Attach geography:** nearest listed major city (within 100 km) and country to every attraction.")
    if report:
        c = st.columns(2)
        with c[0]:
            log_bars(["All venues", "Attraction-type venues", "Final attractions"],
                     [report.get("raw_venues", 0), report.get("attraction_venues", 0), report.get("n_items", len(items))],
                     "Venues")
        with c[1]:
            log_bars(["Attraction check-ins", "Unique user–venue pairs", "After k-core filter", "Final interactions"],
                     [report.get("attraction_checkins", 0), report.get("unique_pairs_before_core", 0),
                      report.get("pairs_after_core", 0), report.get("n_interactions", len(inter))], "Interactions")
        st.caption(f"Final dataset: {report.get('n_users', len(users)):,} users, {report.get('n_items', len(items)):,} attractions, "
                   f"{report.get('n_interactions', len(inter)):,} interactions. Minimum requirement: 500 users, 500 items, 10,000 interactions.")
    st.header("4. Sample of the final data")
    t1, t2, t3 = st.tabs(["Attractions", "Travellers", "Interactions"])
    t1.dataframe(items[["label", "theme", "city", "country", "price_level", "entry_fee_usd", "avg_rating", "n_users"]].head(200),
                 hide_index=True, width="stretch")
    t2.dataframe(users.drop(columns=["user_id"], errors="ignore").head(200), hide_index=True, width="stretch")
    t3.dataframe(inter[["user_idx", "item_idx", "n_checkins", "rating"]].head(200), hide_index=True, width="stretch")


def page_eda():
    st.title("Exploratory analysis")
    n_u, n_i, n_x = len(users), len(items), len(inter)
    c = st.columns(4)
    c[0].metric("Density", f"{n_x / (n_u * n_i):.3%}")
    c[1].metric("Visits per traveller (median)", f"{users['n_items'].median():.0f}")
    c[2].metric("Visitors per attraction (median)", f"{items['n_users'].median():.0f}")
    c[3].metric("Most visited attraction", f"{items['n_users'].max():,} visitors")
    st.caption("Very sparse data is typical for recommenders: most travellers have visited only a tiny fraction of all attractions.")

    st.header("Popularity long tail")
    rank = np.arange(1, n_i + 1)
    lt = pd.DataFrame({"rank": rank, "visitors": np.sort(items["n_users"].to_numpy())[::-1]})
    c = st.columns(2)
    with c[0]:
        st.altair_chart(alt.Chart(lt).mark_line(color=NAVY).encode(
            x=alt.X("rank:Q", scale=alt.Scale(type="log"), title="Attraction rank (log)"),
            y=alt.Y("visitors:Q", scale=alt.Scale(type="log"), title="Unique visitors (log)")
        ).properties(title="Long tail (log-log)", height=280, width="container"))
    with c[1]:
        cum = np.cumsum(lt["visitors"]) / lt["visitors"].sum()
        st.altair_chart(alt.Chart(pd.DataFrame({"share of attractions": rank / n_i, "share of interactions": cum}))
                        .mark_line(color=TEAL).encode(x=alt.X("share of attractions:Q", axis=alt.Axis(format="%")),
                                                      y=alt.Y("share of interactions:Q", axis=alt.Axis(format="%")))
                        .properties(title="Cumulative interaction share", height=280, width="container"))
    top20 = lt["visitors"].head(int(0.2 * n_i)).sum() / lt["visitors"].sum()
    st.caption(f"The most popular 20% of attractions account for {top20:.0%} of all interactions. A recommender that only "
               "suggests popular places looks accurate but ignores most of the catalogue (popularity bias).")

    st.header("Travellers")
    act = users["n_items"].clip(upper=40).value_counts().sort_index()
    st.markdown("**Attractions visited per traveller** (capped at 40)")
    st.bar_chart(act, color=NAVY, height=260)

    st.header("What the attractions are and where")
    c = st.columns(2)
    with c[0]:
        hbar(items["theme"].value_counts(), "Attractions per theme", color=TEAL)
    with c[1]:
        visits = inter.merge(items[["item_idx", "theme"]], on="item_idx")["theme"].value_counts()
        hbar(visits, "Interactions per theme", color=NAVY)
    c = st.columns(2)
    with c[0]:
        hbar(items["country"].value_counts(), "Top countries (attractions)")
    with c[1]:
        hbar(items.loc[items["city"] != "Other / unlisted area", "city"].value_counts(), "Top cities (attractions)", color=NAVY)
    st.markdown("**World map of attractions** (random sample of up to 3,000)")
    st.map(items.sample(min(3000, n_i), random_state=1).rename(columns={"lat": "latitude", "lon": "longitude"})[["latitude", "longitude"]],
           color=TEAL)

    st.header("Synthetic fields: budget, price and ratings")
    c = st.columns(3)
    with c[0]:
        st.markdown("**Rating distribution**")
        st.bar_chart(inter["rating"].value_counts().sort_index(), color=TEAL, height=240)
    with c[1]:
        st.markdown("**Traveller budget levels** (1 low, 3 high)")
        st.bar_chart(users["budget_level"].value_counts().sort_index(), color=NAVY, height=240)
    with c[2]:
        st.markdown("**Price level by theme** (share)")
        ct = pd.crosstab(items["theme"], items["price_level"], normalize="index")
        ct.columns = [f"level {c}" for c in ct.columns]
        st.bar_chart(ct, height=240)
    st.caption("Nature and religious sites are mostly free, culture and family attractions cost more. These are modelling assumptions, not official prices.")
    figs = sorted((REPORTS / "figures").glob("*.png")) if (REPORTS / "figures").exists() else []
    if figs:
        with st.expander("Static figures exported by the experiment script"):
            cols = st.columns(2)
            for i, f in enumerate(figs):
                cols[i % 2].image(str(f), caption=f.stem.replace("_", " "))


def page_method():
    st.title("Models and method")
    st.header("Evaluation protocol")
    ntr, nva, nte, info = get_splits()
    st.markdown(
        "**Temporal leave-one-out.** For every traveller, the most recent new attraction is the test item, the one before is the "
        "validation item and everything earlier is training. Attractions that never appear in training are dropped from "
        "evaluation (cold items). Models are tuned on validation, refitted on train + validation, then scored once on test.")
    c = st.columns(4)
    c[0].metric("Train interactions", f"{ntr:,}")
    c[1].metric("Validation", f"{nva:,}")
    c[2].metric("Test", f"{nte:,}")
    c[3].metric("Cold test items dropped", info["test_dropped_cold_items"])

    st.header("The recommenders")
    st.table(pd.DataFrame([
        ["Popularity", "Baseline", "Ranks attractions by number of unique visitors; identical for everyone."],
        ["Content-based", "Personalised", "Profile = average of the features (theme, category, city, country, price) of attractions the traveller visited; ranks by cosine similarity."],
        ["Item-kNN CF", "Personalised", "Neighbourhood collaborative filtering: recommends attractions visited by travellers who share visits (shrunk cosine, 100 neighbours)."],
        ["SVD (matrix factorisation)", "Advanced", "Latent-factor model (PureSVD) on the binary visit matrix; number of factors tuned on validation. A popularity-discounted variant reduces popularity bias."],
        ["Hybrid", "Advanced", "Weighted blend of z-scored SVD, kNN, content and popularity scores; weights tuned on validation NDCG@10."],
        ["Cold-start recommender", "New travellers", "No history: ranks by stated interests, budget and place, using quality and popularity."],
        ["Biased ALS", "Rating prediction", "Matrix factorisation with user and item biases for the (synthetic) 1-5 ratings; reports MAE and RMSE."],
    ], columns=["Model", "Role", "How it works"]).set_index("Model"))

    st.header("Metrics")
    st.markdown(
        "- **HR@K / Recall@K:** is the held-out attraction in the Top-K?  **NDCG@K, MRR@K:** same, but reward higher positions.\n"
        "- **Coverage:** share of the catalogue that is ever recommended.  **Novelty:** how unpopular the recommended items are.\n"
        "- **ILD (diversity):** how different the items inside one list are.  **Head share / Gini / AvgPop:** how concentrated recommendations are on popular items.\n"
        "- **Countries per list:** geographic spread of a Top-10 list.")

    st.header("Tuning")
    sf = get_table("svd_factor_tuning.csv")
    hw = get_json(REPORTS / "hybrid_weights.json")
    c = st.columns(2)
    with c[0]:
        if sf is not None:
            st.markdown("**SVD latent factors vs validation NDCG@10**")
            sf2 = pd.read_csv(REPORTS / "svd_factor_tuning.csv")
            st.altair_chart(alt.Chart(sf2).mark_line(point=True, color=NAVY).encode(
                x=alt.X("n_factors:O", title="Latent factors"), y=alt.Y("NDCG@10:Q", scale=alt.Scale(zero=False))
            ).properties(height=250, width="container"))
            st.caption(f"Chosen: {int(sf2.sort_values('NDCG@10').iloc[-1]['n_factors'])} factors. Too many factors overfit the training visits.")
    with c[1]:
        if hw:
            st.markdown("**Hybrid blend weights (tuned on validation)**")
            st.bar_chart(pd.Series(hw, name="weight"), color=TEAL, height=250)
            st.caption("A weight of 0 means that component did not improve the validation score in the blend.")
    ht = REPORTS / "hybrid_tuning.csv"
    if ht.exists():
        with st.expander("Top hybrid weight combinations on validation"):
            st.dataframe(pd.read_csv(ht).head(10), hide_index=True, width="stretch")


def page_results():
    st.title("Results")
    if not need(res, "results_ranking.csv"):
        return
    ks = sorted({int(c.split("@")[1]) for c in res.columns if c.startswith("HR@")})
    st.header("1. Ranking accuracy (test set)")
    st.dataframe(res[[f"{m}@{k}" for k in ks for m in ("HR", "NDCG", "MRR")]].style.format("{:.4f}").highlight_max(axis=0, color="#cdeee9"),
                 width="stretch")
    download(res, "Download ranking results (CSV)", "results_ranking.csv", index=True)
    k = st.radio("Show chart for K =", ks, index=ks.index(10) if 10 in ks else 0, horizontal=True)
    long = res[[f"HR@{k}", f"NDCG@{k}", f"MRR@{k}"]].rename_axis("model").reset_index().melt("model", var_name="metric", value_name="score")
    st.altair_chart(alt.Chart(long).mark_bar().encode(
        x=alt.X("model:N", sort=list(res.index), title=None, axis=alt.Axis(labelAngle=-25)), xOffset="metric:N",
        y=alt.Y("score:Q"), color=alt.Color("metric:N", scale=alt.Scale(range=[NAVY, TEAL, GREY])),
        tooltip=["model", "metric", alt.Tooltip("score:Q", format=".4f")]).properties(height=340, width="container"))

    if val(POP, "HR@10"):
        best = res["NDCG@10"].idxmax()
        g_hr = val(best, "HR@10") / val(POP, "HR@10")
        g_nd = val(best, "NDCG@10") / val(POP, "NDCG@10")
        st.success(f"**{best}** is the best model on NDCG@10 ({val(best, 'NDCG@10'):.3f}), about {g_nd:.1f}x the popularity baseline "
                   f"({val(POP, 'NDCG@10'):.3f}); HR@10 is {val(best, 'HR@10'):.3f} vs {val(POP, 'HR@10'):.3f} ({g_hr:.1f}x).")

    st.header("2. How certain are these numbers? (95% confidence intervals)")
    ci, pdiff = get_csv("bootstrap_ci.csv"), get_csv("paired_differences.csv")
    if ci is None or pdiff is None:
        need(None, "bootstrap_ci.csv", "03_extra_analysis.py")
    else:
        info = get_json(REPORTS / "eval_sample.json") or {}
        st.caption(f"Bootstrap with {info.get('n_bootstrap', 1000)} resamples of {info.get('n_eval_users', 'the')} evaluated test travellers. "
                   "If two intervals overlap, that alone does not mean no difference; the paired comparison below is the proper test.")
        metric = st.radio("Metric", ["HR@10", "NDCG@10", "MRR@10"], horizontal=True, key="cim")
        d = ci[ci["metric"] == metric]
        base = alt.Chart(d).encode(y=alt.Y("model:N", sort=list(res.index), title=None))
        rule = base.mark_rule(color=NAVY, strokeWidth=3).encode(x=alt.X("lo:Q", title=metric, scale=alt.Scale(zero=False)), x2="hi:Q")
        pts = base.mark_point(filled=True, color=TEAL, size=120).encode(
            x="mean:Q", tooltip=["model", alt.Tooltip("mean:Q", format=".4f"), alt.Tooltip("lo:Q", format=".4f"), alt.Tooltip("hi:Q", format=".4f")])
        st.altair_chart((rule + pts).properties(height=260, width="container"))
        st.markdown("**Paired differences** (same resamples for both models; significant when the interval excludes 0)")
        pd10 = pdiff[pdiff["metric"] == metric].copy()
        pd10["significant"] = np.where((pd10["lo"] > 0) | (pd10["hi"] < 0), "Yes", "No")
        pd10["comparison"] = pd10["model_a"] + " minus " + pd10["model_b"]
        st.dataframe(pd10[["comparison", "diff", "lo", "hi", "significant"]].style.format({"diff": "{:+.4f}", "lo": "{:+.4f}", "hi": "{:+.4f}"}),
                     hide_index=True, width="stretch")
        row = pd10[(pd10["model_a"] == HYB) & (pd10["model_b"] == KNN)]
        if len(row):
            r = row.iloc[0]
            msg = ("a statistically significant difference" if r["significant"] == "Yes"
                   else "no statistically significant difference")
            st.info(f"Hybrid vs Item-kNN on {metric}: {r['diff']:+.4f} (95% CI {r['lo']:+.4f} to {r['hi']:+.4f}), {msg}.")

    st.header("3. Hit rate as the list gets longer")
    hc = get_csv("hr_curve.csv")
    if hc is None:
        need(None, "hr_curve.csv", "03_extra_analysis.py")
    else:
        lng = hc.melt("K", var_name="model", value_name="HR")
        st.altair_chart(alt.Chart(lng).mark_line().encode(
            x=alt.X("K:Q", title="List length K"), y=alt.Y("HR:Q", title="Hit rate (HR@K)"),
            color=alt.Color("model:N", scale=alt.Scale(scheme="tableau10")), tooltip=["model", "K", alt.Tooltip("HR:Q", format=".3f")]
        ).properties(height=330, width="container"))

    st.header("4. Beyond accuracy")
    ba = [c for c in res.columns if c.endswith("@10") and not c.startswith(("HR", "NDCG", "MRR"))]
    st.dataframe(res[ba].style.format("{:.4f}"), width="stretch")
    mname = st.selectbox("Compare models on", ba, index=ba.index("Coverage@10") if "Coverage@10" in ba else 0)
    d = res[[mname]].rename_axis("model").reset_index()
    st.altair_chart(alt.Chart(d).mark_bar(color=TEAL).encode(
        y=alt.Y("model:N", sort=list(res.index), title=None), x=alt.X(f"{mname}:Q"),
        tooltip=["model", alt.Tooltip(f"{mname}:Q", format=".4f")]).properties(height=240, width="container"))
    st.markdown("**Accuracy vs beyond-accuracy trade-off**")
    yv = st.selectbox("Y axis", ba, index=ba.index("Novelty@10") if "Novelty@10" in ba else 0, key="yv")
    sc = res[["NDCG@10", yv]].rename_axis("model").reset_index()
    pts = alt.Chart(sc).mark_circle(size=140, color=NAVY).encode(x=alt.X("NDCG@10:Q", scale=alt.Scale(zero=False)),
                                                                 y=alt.Y(f"{yv}:Q", scale=alt.Scale(zero=False)), tooltip=list(sc.columns))
    lab = alt.Chart(sc).mark_text(align="left", dx=9, dy=-4, color=NAVY).encode(x="NDCG@10:Q", y=f"{yv}:Q", text="model:N")
    st.altair_chart((pts + lab).properties(height=360, width="container"))
    st.caption("Models toward the top right would be both accurate and different from the crowd. Popularity is accurate-ish but "
               "narrow; content-based is novel but less accurate; kNN and hybrid balance both.")

    st.header("5. Rating prediction (supplementary)")
    if rate is not None:
        c = st.columns(2)
        c[0].dataframe(rate.style.format("{:.4f}"), width="stretch")
        c[1].bar_chart(rate, height=220)
        st.warning("Ratings are **synthetic** (built mainly from item quality and user bias), so MAE/RMSE show that the method works, "
                   "not real-world rating accuracy.")
    figs = [REPORTS / "figures" / n for n in ("accuracy.png", "accuracy_vs_novelty.png") if (REPORTS / "figures" / n).exists()]
    if figs:
        with st.expander("Static figures exported by the experiment script"):
            cols = st.columns(len(figs))
            for c, f in zip(cols, figs):
                c.image(str(f), caption=f.stem.replace("_", " "))


def page_fairness():
    st.title("Fairness and segments")
    st.markdown("Do the recommenders work equally well for everyone, and do they spread recommendations fairly across countries and themes? "
                "All numbers come from the same test travellers as the Results page.")
    seg, exc, ext = get_csv("segment_results.csv"), get_csv("exposure_country.csv"), get_csv("exposure_theme.csv")
    if seg is None or exc is None or ext is None:
        need(None, "segment_results.csv and exposure tables", "03_extra_analysis.py")
        return

    st.header("1. Who do the models work well for?")
    c = st.columns([1, 2])
    stype = c[0].selectbox("Group travellers by", list(seg["segment_type"].unique()))
    models_all = list(seg["model"].unique())
    default = [m for m in (POP, KNN, HYB) if m in models_all] or models_all[:3]
    chosen = c[1].multiselect("Models", models_all, default=default)
    metric = st.radio("Metric", ["HR@10", "NDCG@10"], horizontal=True, key="segm")
    d = seg[(seg["segment_type"] == stype) & (seg["model"].isin(chosen))]
    if d.empty:
        st.info("Choose at least one model.")
    else:
        order = list(d.drop_duplicates("segment").sort_values("n_users", ascending=False)["segment"])
        st.altair_chart(alt.Chart(d).mark_bar().encode(
            x=alt.X("segment:N", sort=order, title=None, axis=alt.Axis(labelAngle=-20)), xOffset="model:N", y=alt.Y(f"{metric}:Q"),
            color=alt.Color("model:N", scale=alt.Scale(scheme="tableau10")),
            tooltip=["segment", "model", "n_users", alt.Tooltip(f"{metric}:Q", format=".3f")]).properties(height=340, width="container"))
        sizes = d.drop_duplicates("segment")[["segment", "n_users"]].set_index("segment")
        st.dataframe(sizes.T, width="stretch")
        h = d[d["model"] == (HYB if HYB in chosen else chosen[0])]
        if len(h) > 1:
            lo, hi = h.loc[h[metric].idxmin()], h.loc[h[metric].idxmax()]
            st.info(f"For **{h['model'].iloc[0]}**, {metric} ranges from {lo[metric]:.3f} ({lo['segment']}, {int(lo['n_users'])} travellers) "
                    f"to {hi[metric]:.3f} ({hi['segment']}, {int(hi['n_users'])} travellers). Small groups give noisier estimates.")
        download(seg, "Download all segment results (CSV)", "segment_results.csv")

    st.header("2. Which countries and themes get recommended?")
    st.markdown("Compare each country's share of the **catalogue**, its share of real **interactions**, and its share of the model's Top-10 "
                "**recommendations**. Recommendations far above the interaction share amplify popularity; far below means under-exposure.")
    model = st.selectbox("Model", [c for c in exc.columns if c not in ("country", "catalogue_share", "interaction_share")],
                         index=[c for c in exc.columns if c not in ("country", "catalogue_share", "interaction_share")].index(HYB)
                         if HYB in exc.columns else 0, key="expm")
    top = st.slider("Show top N countries by interaction share", 5, min(25, len(exc)), min(12, len(exc)))
    sub = exc.head(top)
    long = sub.melt("country", value_vars=["catalogue_share", "interaction_share", model], var_name="what", value_name="share")
    long["what"] = long["what"].replace({"catalogue_share": "Share of catalogue", "interaction_share": "Share of interactions", model: "Share of recommendations"})
    st.altair_chart(alt.Chart(long).mark_bar().encode(
        y=alt.Y("country:N", sort=list(sub["country"]), title=None), yOffset="what:N",
        x=alt.X("share:Q", axis=alt.Axis(format="%"), title=None),
        color=alt.Color("what:N", scale=alt.Scale(range=[GREY, NAVY, TEAL]), title=None),
        tooltip=["country", "what", alt.Tooltip("share:Q", format=".1%")]).properties(height=max(260, 34 * top), width="container"))
    top3 = exc[model].sort_values(ascending=False).head(3).sum()
    ratio = (exc[model] / exc["interaction_share"].replace(0, np.nan)).replace([np.inf], np.nan)
    under = exc.loc[(ratio < 0.5) & (exc["interaction_share"] >= 0.01), "country"].tolist()
    st.info(f"The 3 most-recommended countries receive {top3:.0%} of all Top-10 recommendations from {model}."
            + (f" Under-exposed relative to their real interactions (less than half): {', '.join(under[:8])}." if under else ""))

    st.markdown("**By theme**")
    tm = ext.melt("theme", value_vars=["catalogue_share", "interaction_share", model], var_name="what", value_name="share")
    tm["what"] = tm["what"].replace({"catalogue_share": "Share of catalogue", "interaction_share": "Share of interactions", model: "Share of recommendations"})
    st.altair_chart(alt.Chart(tm).mark_bar().encode(
        y=alt.Y("theme:N", sort=list(ext["theme"]), title=None), yOffset="what:N", x=alt.X("share:Q", axis=alt.Axis(format="%"), title=None),
        color=alt.Color("what:N", scale=alt.Scale(range=[GREY, NAVY, TEAL]), title=None),
        tooltip=["theme", "what", alt.Tooltip("share:Q", format=".1%")]).properties(height=300, width="container"))
    download(exc, "Download country exposure (CSV)", "exposure_country.csv")


def page_discussion():
    st.title("Discussion and limitations")
    n_u, n_i, n_x = len(users), len(items), len(inter)
    dens = n_x / (n_u * n_i)
    cov_pop, gini_pop = val(POP, "Coverage@10"), val(POP, "Gini@10")
    st.header("Sparsity and popularity bias")
    st.markdown(f"Only {dens:.2%} of the traveller–attraction matrix is filled. The popularity baseline "
                + (f"covers {cov_pop:.1%} of attractions (Gini {gini_pop:.3f}) and gives everyone nearly the same list. " if cov_pop else "")
                + "Personalised models spread recommendations across much more of the catalogue. The demo's *hidden gems* control shows how "
                  "re-ranking can push recommendations further down the long tail at some cost in relevance.")
    st.header("Accuracy vs diversity and novelty")
    st.markdown("Collaborative filtering (Item-kNN) and the hybrid were the most accurate. Content-based filtering gives the most novel and "
                "widely covering lists but repeats near-copies of past visits (low diversity inside a list). A popularity discount on SVD trades "
                "a little accuracy for more coverage and novelty. Confidence intervals on the Results page show which differences are real.")
    st.header("Cold start")
    st.markdown("New travellers have no history, so collaborative models cannot score them. The *new traveller* mode and the Trip planner use stated "
                "interests, budget and country, ranked by quality and popularity. New attractions with no visits are not handled by the "
                "collaborative models (they were excluded from evaluation); content features could place them in future work.")
    st.header("Privacy")
    st.markdown("Check-ins are location traces. Even with anonymised IDs, visit patterns and a home country can identify people. A real system "
                "would need consent, data minimisation and possibly aggregation or noise.")
    st.header("Fairness")
    st.markdown("Recommendations stay close to where a traveller already goes, and well-covered countries and cities attract more recommendations, "
                "so lesser-known destinations are under-exposed. The Fairness and segments page quantifies this by traveller group, country and theme, "
                "and popularity discounting or the hidden-gems control are possible mitigations.")
    st.header("Explainability")
    st.markdown("Each demo recommendation has a short reason and a breakdown showing how much each signal (similar travellers, interests, "
                "popularity) contributed to its score.")
    st.header("Limitations")
    st.markdown("- Foursquare data is from 2012-2013, and the public file has no venue names (attractions are labelled by category and city).\n"
                "- Price, budget and ratings are synthetic.\n- One held-out visit per traveller; users are not guaranteed to be tourists.\n"
                "- A random user cap of 15,000 limits country coverage.")
    st.header("Future work")
    st.markdown("Add venue names and text descriptions, real ratings, time and season, group travel and fairness constraints across countries.")


def page_demo():
    st.title("Recommendation demo")
    mode = st.radio("Traveller type", ["Existing traveller (has visit history)", "New traveller (cold start)"], horizontal=True)
    models, cold = get_models()
    c = st.columns(3)
    k = c[0].slider("Recommendations", 5, 10, 10)
    max_fee = c[1].slider("Max entry fee (USD, synthetic)", 0, 100, 100, step=5)
    countries = c[2].multiselect("Limit to countries", sorted(items["country"].dropna().unique()))

    if mode.startswith("Existing"):
        c = st.columns(2)
        model_key = c[0].selectbox("Model", ["hybrid", "svd", "knn", "content", "svd_debiased", "pop"], format_func=lambda x: {
            "hybrid": "Hybrid (best)", "svd": "SVD matrix factorisation", "knn": "Item-kNN collaborative",
            "content": "Content-based", "svd_debiased": "SVD popularity-discounted", "pop": "Popularity baseline"}[x])
        sample = users.sort_values("n_items", ascending=False).head(500)["user_idx"].tolist()
        uid = int(c[1].selectbox("Traveller", sample, format_func=lambda u: f"User #{u}"))
        urow = users[users["user_idx"] == uid].iloc[0]
        m = st.columns(4)
        m[0].metric("Attractions visited", int(urow["n_items"]))
        m[1].metric("Home country", urow["home_country"])
        m[2].metric("Main interest", urow["top_theme"])
        m[3].metric("Budget level (synthetic)", int(urow["budget_level"]))
        hist = inter[inter["user_idx"] == uid].merge(items[["item_idx", "label", "theme", "country"]], on="item_idx")
        with st.expander("Visit history"):
            st.dataframe(hist[["label", "theme", "country", "n_checkins", "rating"]], hide_index=True, width="stretch")

        st.markdown("**Tune the list** (re-ranks the model's top 200 candidates)")
        c = st.columns(2)
        variety = c[0].slider("Variety: avoid near-duplicates", 0.0, 1.0, 0.0, 0.1)
        gems = c[1].slider("Hidden gems: favour less popular places", 0.0, 1.0, 0.0, 0.1)
        filt = {"max_fee": max_fee, "countries": countries}
        base_rec = top_n_table(models[model_key], uid, items, k=k, filters=filt)
        tuned = variety > 0 or gems > 0
        F, pop = models["content"].F, models["pop"].pop
        rec = rerank(models[model_key], uid, items, F, pop, k=k, variety=variety, hidden_gems=gems, filters=filt) if tuned else base_rec

        st.subheader(f"Top {len(rec)} recommendations")
        if rec.empty:
            st.warning("No results with these filters. Relax the country or fee filter.")
        else:
            rec = rec.copy()
            rec["why"] = [explain(uid, int(i), models["knn"], models["content"], items, users) for i in rec["item_idx"]]
            st.dataframe(rec.drop(columns=["lat", "lon", "item_idx"]), hide_index=True, width="stretch")
            download(rec.drop(columns=["lat", "lon", "item_idx"]), "Download this list (CSV)", f"recommendations_user_{uid}.csv")
            st.map(rec.rename(columns={"lon": "longitude", "lat": "latitude"})[["latitude", "longitude"]], color=TEAL)

            if tuned and len(base_rec):
                a = list_stats(base_rec["item_idx"], items, F, pop, len(users))
                b = list_stats(rec["item_idx"], items, F, pop, len(users))
                st.markdown("**What the re-ranking changed**")
                st.dataframe(pd.DataFrame({"Original list": a, "Re-ranked list": b}).style.format("{:,.2f}"), width="stretch")
                st.caption(f"{len(set(rec['item_idx']) & set(base_rec['item_idx']))} of {len(rec)} places are unchanged. "
                           "More variety and hidden gems usually raise novelty, at some cost in how closely the list matches past behaviour.")

            with st.expander("What drove each recommendation? (score breakdown)"):
                bd = score_breakdown(models, uid, rec["item_idx"].to_numpy())
                if bd.empty:
                    st.info("No signals to show.")
                else:
                    bd.index = rec["rank"].astype(str).to_numpy()
                    lg = bd.rename_axis("rank").reset_index().melt("rank", var_name="signal", value_name="contribution")
                    st.altair_chart(alt.Chart(lg).mark_bar().encode(
                        y=alt.Y("rank:N", sort=list(bd.index), title="Recommendation rank"), x=alt.X("contribution:Q", title="Contribution to hybrid score"),
                        color=alt.Color("signal:N", scale=alt.Scale(range=[NAVY, TEAL, AMBER, GREY]), title=None),
                        tooltip=["rank", "signal", alt.Tooltip("contribution:Q", format=".2f")]).properties(height=300, width="container"))
                    st.caption("Each bar splits the hybrid model's score into the signals that contributed (weights tuned on validation). "
                               "Negative values mean the signal ranked that place below average for this traveller.")

        if st.checkbox("Compare with the popularity baseline"):
            base = top_n_table(models["pop"], uid, items, k=k, filters=filt)
            st.dataframe(base.drop(columns=["lat", "lon", "item_idx"]), hide_index=True, width="stretch")
            if len(rec) and len(base):
                overlap = len(set(rec["item_idx"]) & set(base["item_idx"]))
                st.caption(f"{overlap} of {len(rec)} recommendations also appear in the popularity list. "
                           "The popularity list is the same for every traveller.")
    else:
        st.subheader("Tell us what you like")
        cols = st.columns(3)
        interests = {t: cols[i % 3].slider(t, 0, 5, 3 if i < 2 else 0) for i, t in enumerate(sorted(items["theme"].unique()))}
        if sum(interests.values()) == 0:
            st.info("Pick at least one interest above.")
        else:
            rec = cold.recommend(interests, k=k, max_fee=max_fee, countries=countries)
            st.subheader(f"Top {len(rec)} recommendations")
            st.dataframe(rec.drop(columns=["lat", "lon", "item_idx"]), hide_index=True, width="stretch")
            if len(rec):
                download(rec.drop(columns=["lat", "lon", "item_idx"]), "Download this list (CSV)", "recommendations_new_traveller.csv")
                st.map(rec.rename(columns={"lon": "longitude", "lat": "latitude"})[["latitude", "longitude"]], color=TEAL)


def page_planner():
    st.title("Trip planner")
    st.markdown("Choose where you are going, what you like and how much you want to spend. The planner picks the best-matching attractions "
                "(interests, quality, popularity, budget) and packs them into days by visit time and distance.")
    cold = get_cold()
    c = st.columns(4)
    country = c[0].selectbox("Destination country", sorted(items["country"].dropna().unique()))
    cities = sorted(items.loc[items["country"] == country, "city"].unique())
    city = c[1].selectbox("City (optional)", ["Any city"] + cities)
    days = c[2].slider("Days", 1, 7, 3)
    fee = c[3].slider("Max entry fee per attraction (USD)", 0, 100, 40, step=5)
    c = st.columns(2)
    hours = c[0].slider("Sightseeing hours per day", 3, 10, 7)
    per_day = c[1].slider("Max stops per day", 2, 7, 5)
    st.markdown("**Interests**")
    cols = st.columns(4)
    interests = {t: cols[i % 4].slider(t, 0, 5, 3 if i < 2 else 1) for i, t in enumerate(sorted(items["theme"].unique()))}
    if sum(interests.values()) == 0:
        st.info("Pick at least one interest above.")
        return
    plan, summ = plan_trip(cold, interests, days=days, hours_per_day=float(hours), max_fee=float(fee), countries=[country],
                           cities=None if city == "Any city" else [city], per_day=per_day)
    if plan.empty:
        st.warning("No attractions match these filters. Try another city, a higher fee limit or more interests.")
        return
    m = st.columns(3)
    m[0].metric("Stops", summ["stops"])
    m[1].metric("Estimated entry cost (USD)", f"{summ['total_fee']:.0f}")
    m[2].metric("Sightseeing time (hours)", f"{summ['total_hours']:.1f}")
    for d, g in plan.groupby("day"):
        st.subheader(f"Day {d}")
        t = g[["stop", "label", "theme", "city", "entry_fee_usd", "visit_hours", "avg_rating"]]
        st.dataframe(t, hide_index=True, width="stretch")
        st.caption(f"Day {d}: about {g['visit_hours'].sum():.1f} hours, entry cost about {g['entry_fee_usd'].sum():.0f} USD.")
    st.markdown("**Map of all stops**")
    st.map(plan.rename(columns={"lon": "longitude", "lat": "latitude"})[["latitude", "longitude"]], color=TEAL)
    download(plan.drop(columns=["lat", "lon"]), "Download the plan (CSV)", "trip_plan.csv")
    st.caption("Entry fees and visit times are synthetic estimates, not real prices. Stops within a day are ordered by nearest neighbour.")


def page_explorer():
    st.title("Attraction explorer")
    st.markdown("Pick an attraction and see which places are visited by the same travellers (collaborative) and which are similar in "
                "theme, category and location (content).")
    models, _ = get_models()
    c = st.columns(3)
    country = c[0].selectbox("Country", sorted(items["country"].dropna().unique()))
    sub = items[items["country"] == country]
    themes = sorted(sub["theme"].unique())
    theme = c[1].selectbox("Theme", ["Any theme"] + themes)
    if theme != "Any theme":
        sub = sub[sub["theme"] == theme]
    sub = sub.sort_values("n_users", ascending=False).head(300)
    idx = int(c[2].selectbox("Attraction (most visited first)", sub["item_idx"].tolist(),
                             format_func=lambda i: f"{items.at[i, 'label']} ({int(items.at[i, 'n_users'])} visitors)"))
    r = items.loc[idx]
    m = st.columns(5)
    m[0].metric("Theme", r["theme"])
    m[1].metric("Visitors", int(r["n_users"]))
    m[2].metric("Entry fee (USD, synthetic)", f"{r['entry_fee_usd']:.0f}")
    m[3].metric("Avg rating (synthetic)", f"{r['avg_rating']:.2f}")
    m[4].metric("Visit time (hours, synthetic)", f"{r['visit_hours']:.1f}")
    collab, cont = similar_items(models, idx, items, n=10)
    t1, t2 = st.tabs(["Travellers also visit (collaborative)", "Similar attractions (content)"])
    t1.dataframe(collab, hide_index=True, width="stretch")
    t2.dataframe(cont, hide_index=True, width="stretch")
    pts = pd.concat([items.loc[[idx], ["lat", "lon"]], items.loc[collab.index, ["lat", "lon"]]])
    st.map(pts.rename(columns={"lon": "longitude", "lat": "latitude"}), color=TEAL)


def page_about():
    st.title("About and reproduce")
    st.markdown(f"**TourWise: Tourist Attraction Recommender.** {AUTHOR}, USIU-Africa. DSA 4060XA Recommender Systems, individual project.  \n"
                f"Code and instructions: {REPO}")
    st.header("Reproduce everything")
    st.code("""# 1. Put the three Foursquare files in data/raw/
python scripts/01_build_dataset.py      # cleaning + synthetic fields -> data/processed/
python scripts/02_run_experiments.py    # tuning, evaluation, figures -> reports/
python scripts/03_extra_analysis.py     # confidence intervals, segments, exposure -> reports/
python -m streamlit run app/streamlit_app.py""", language="bash")
    st.markdown("All randomness uses seed 42, so reruns give the same data and results. Tests: `python -m pytest -q tests` (run on a small fake dataset).")
    st.header("Data citation")
    st.markdown("Yang, D., Zhang, D., Chen, L., Qu, B. (2015). *NationTelescope: Monitoring and visualizing large-scale collective behavior in LBSNs.* "
                "Journal of Network and Computer Applications, 55, 170-180.  \n"
                "Yang, D., Zhang, D., Qu, B. (2016). *Participatory cultural mapping based on collective behavior data in location-based social networks.* "
                "ACM Transactions on Intelligent Systems and Technology.  \n"
                "Dataset: sites.google.com/site/yangdingqi/home/foursquare-dataset")
    st.header("What is real and what is synthetic")
    st.markdown("**Real:** users, venues, check-ins, timestamps, locations, categories, countries. **Synthetic:** price level, entry fee, visit hours, "
                "budget level and 1-5 ratings (seeded rules in `src/touristrec/synth.py`, documented in `docs/DATA_DICTIONARY.md`). "
                "Ranking evaluation uses only the real held-out check-ins.")
    st.header("Files this dashboard reads")
    st.markdown("`data/processed/` (interactions, items, users, cleaning_report.json) and `reports/` (results_ranking.csv, results_rating.csv, "
                "svd_factor_tuning.csv, hybrid_weights.json, svd_factors.json, bootstrap_ci.csv, paired_differences.csv, hr_curve.csv, "
                "segment_results.csv, exposure_country.csv, exposure_theme.csv, figures/).")


# ----------------------------------------------------------------------------- navigation
PAGES = {"Overview": page_overview, "Data and cleaning": page_data, "Exploratory analysis": page_eda,
         "Models and method": page_method, "Results": page_results, "Fairness and segments": page_fairness,
         "Discussion": page_discussion, "Recommendation demo": page_demo, "Trip planner": page_planner,
         "Attraction explorer": page_explorer, "About and reproduce": page_about}
with st.sidebar:
    st.markdown("### \U0001F9ED TourWise")
    st.caption(f"Tourist Attraction Recommender\n\nUSIU-Africa · DSA 4060XA\n\n{AUTHOR}")
    page = st.radio("Go to", list(PAGES), label_visibility="collapsed")
    st.divider()
    st.caption("Real data: Foursquare global check-ins. Synthetic: price, budget, ratings.")
PAGES[page]()
