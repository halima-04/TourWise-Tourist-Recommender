"""Tourist Attraction Recommender: project dashboard + live demo.

Run:  python -m streamlit run app/streamlit_app.py

Pages: Overview, Data and cleaning, Exploratory analysis, Models and method, Results,
Discussion, Recommendation demo. Everything is read from data/processed and reports/
(produced by scripts/01_build_dataset.py and scripts/02_run_experiments.py), so the
numbers on screen always match the latest run.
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
from touristrec.recommend import ColdStartRecommender, explain, top_n_table  # noqa: E402
from touristrec.splits import temporal_leave_one_out, to_matrix  # noqa: E402

NAVY, TEAL, GREY = "#0B2545", "#13A89E", "#8D99AE"
AUTHOR = "Halima Mahdi Mohammed · ID 670315"
REPORTS, PROC = Path(config.REPORTS_DIR), Path(config.PROCESSED_DIR)
DEFAULT_W = {"svd": 1.0, "knn": 0.5, "content": 0.25, "pop": 0.0}

st.set_page_config(page_title="Tourist Attraction Recommender", page_icon="\U0001F9ED", layout="wide")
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


def need(df, what):
    if df is None:
        st.warning(f"{what} not found in `reports/`. Run `scripts/02_run_experiments.py` and copy `reports/` here.")
        return False
    return True


POP, CONTENT, KNN, SVD, SVDD, HYB = ("Popularity (baseline)", "Content-based", "Item-kNN CF", "SVD (MF)",
                                     "SVD pop-discounted", "Hybrid (SVD+kNN+content)")


# ----------------------------------------------------------------------------- pages
def page_overview():
    st.title("\U0001F9ED Tourist Attraction Recommender")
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
        "- **Results:** accuracy and beyond-accuracy comparison, rating prediction.\n"
        "- **Discussion:** cold start, popularity bias, privacy, fairness, explainability, limitations.\n"
        "- **Recommendation demo:** pick a traveller (or describe a new one) and get a personalised Top-10.")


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
                   f"({val(POP, 'NDCG@10'):.3f}); HR@10 is {val(best, 'HR@10'):.3f} vs {val(POP, 'HR@10'):.3f} ({g_hr:.1f}x). "
                   f"Evaluation used a random sample of up to 5,000 test travellers, so gaps below about 0.01 are within sampling noise.")

    st.header("2. Beyond accuracy")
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

    st.header("3. Rating prediction (supplementary)")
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


def page_discussion():
    st.title("Discussion and limitations")
    n_u, n_i, n_x = len(users), len(items), len(inter)
    dens = n_x / (n_u * n_i)
    cov_pop, gini_pop = val(POP, "Coverage@10"), val(POP, "Gini@10")
    st.header("Sparsity and popularity bias")
    st.markdown(f"Only {dens:.2%} of the traveller–attraction matrix is filled. The popularity baseline "
                + (f"covers {cov_pop:.1%} of attractions (Gini {gini_pop:.3f}) and gives everyone nearly the same list. " if cov_pop else "")
                + "Personalised models spread recommendations across much more of the catalogue.")
    st.header("Accuracy vs diversity and novelty")
    st.markdown("Collaborative filtering (Item-kNN) and the hybrid were the most accurate. Content-based filtering gives the most novel and "
                "widely covering lists but repeats near-copies of past visits (low diversity inside a list). A popularity discount on SVD trades "
                "a little accuracy for more coverage and novelty. The hybrid is comparable to Item-kNN; differences are within sampling noise.")
    st.header("Cold start")
    st.markdown("New travellers have no history, so collaborative models cannot score them. The demo's *new traveller* mode uses stated "
                "interests, budget and country, ranked by quality and popularity. New attractions with no visits are not handled by the "
                "collaborative models (they were excluded from evaluation); content features could place them in future work.")
    st.header("Privacy")
    st.markdown("Check-ins are location traces. Even with anonymised IDs, visit patterns and a home country can identify people. A real system "
                "would need consent, data minimisation and possibly aggregation or noise.")
    st.header("Fairness")
    st.markdown("Recommendations stay close to where a traveller already goes (about 1-2 countries per Top-10 list), and well-covered cities "
                "attract more recommendations, so lesser-known destinations are under-exposed. Coverage and countries-per-list expose this, "
                "and popularity discounting is one mitigation.")
    st.header("Explainability")
    st.markdown("Each demo recommendation has a short reason: travellers who visited a similar place also visit it, a match with the "
                "traveller's main interests, or a place in their home country.")
    st.header("Limitations")
    st.markdown("- Foursquare data is from 2012-2013, and the public file has no venue names (attractions are labelled by category and city).\n"
                "- Price, budget and ratings are synthetic.\n- One held-out visit per traveller; users are not guaranteed to be tourists.\n"
                "- A random user cap of 15,000 limits country coverage.")
    st.header("Future work")
    st.markdown("Add venue names and text descriptions, real ratings, time and season, group travel and a diversity-aware re-ranking step.")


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
        filt = {"max_fee": max_fee, "countries": countries}
        rec = top_n_table(models[model_key], uid, items, k=k, filters=filt)
        st.subheader(f"Top {len(rec)} recommendations")
        if rec.empty:
            st.warning("No results with these filters. Relax the country or fee filter.")
        else:
            rec["why"] = [explain(uid, int(i), models["knn"], models["content"], items, users) for i in rec["item_idx"]]
            st.dataframe(rec.drop(columns=["lat", "lon", "item_idx"]), hide_index=True, width="stretch")
            st.map(rec.rename(columns={"lon": "longitude", "lat": "latitude"})[["latitude", "longitude"]], color=TEAL)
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
                st.map(rec.rename(columns={"lon": "longitude", "lat": "latitude"})[["latitude", "longitude"]], color=TEAL)


# ----------------------------------------------------------------------------- navigation
PAGES = {"Overview": page_overview, "Data and cleaning": page_data, "Exploratory analysis": page_eda,
         "Models and method": page_method, "Results": page_results, "Discussion": page_discussion,
         "Recommendation demo": page_demo}
with st.sidebar:
    st.markdown("### \U0001F9ED Tourist Attraction Recommender")
    st.caption(f"USIU-Africa · DSA 4060XA\n\n{AUTHOR}")
    page = st.radio("Go to", list(PAGES), label_visibility="collapsed")
    st.divider()
    st.caption("Real data: Foursquare global check-ins. Synthetic: price, budget, ratings.")
PAGES[page]()
