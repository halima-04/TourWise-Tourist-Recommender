# TourWise: Tourist Attraction Recommender

Personalised Top-N recommendations of tourist attractions worldwide, built on **real Foursquare check-in data** and evaluated from a popularity baseline up to a tuned hybrid recommender, with an interactive Streamlit dashboard.

**Course:** DSA 4060XA Recommender Systems, individual project (Topic 22: Tourist Attraction Recommender)
**Author:** Halima Mahdi Mohammed, USIU-Africa, Student ID 670315

---

## Contents
1. [Summary of results](#1-summary-of-results)
2. [Problem definition](#2-problem-definition)
3. [Data](#3-data)
4. [Pipeline](#4-pipeline)
5. [Exploratory analysis](#5-exploratory-analysis)
6. [Models](#6-models)
7. [Evaluation protocol](#7-evaluation-protocol)
8. [Results](#8-results)
9. [Discussion](#9-discussion)
10. [Dashboard](#10-dashboard)
11. [How to run](#11-how-to-run)
12. [Repository structure](#12-repository-structure)
13. [Reproducibility and testing](#13-reproducibility-and-testing)
14. [Troubleshooting](#14-troubleshooting)
15. [Limitations and future work](#15-limitations-and-future-work)
16. [References](#16-references)

---

## 1. Summary of results

| | |
|---|---|
| Dataset | Foursquare Global-scale Check-in Dataset (real), plus synthetic price, budget and ratings |
| Final size | **8,631 users, 3,955 attractions, 68,244 interactions**, 41 countries, 184 cities |
| Sparsity | 99.80% |
| Best model | **Hybrid** (Item-kNN + content + popularity term), comparable to Item-kNN |
| HR@10 | **0.297** (hybrid) vs 0.103 (popularity baseline), about 2.9x |
| NDCG@10 | **0.160** (hybrid) vs 0.050 (popularity baseline), about 3.2x |
| Catalogue coverage@10 | 64% (hybrid) vs 0.5% (popularity) |

All personalised models beat the popularity baseline on the real held-out check-ins. The hybrid and Item-kNN are statistically comparable (the gap is within sampling noise).

![Accuracy comparison](reports/figures/accuracy.png)

---

## 2. Problem definition

| Concept | Definition in this project |
|---|---|
| **Users** | Anonymised Foursquare travellers |
| **Items** | Tourist attractions (museums, landmarks, parks, beaches, temples, zoos and similar) |
| **Interaction** | A check-in at an attraction, aggregated to one implicit-feedback pair per user and attraction |
| **Objective** | For a given traveller, rank attractions they have not visited so that the next attraction they actually visit appears near the top of a Top-10 list |
| **Context used** | Location (country, city, GPS), interests (theme shares from past visits), budget (entry fee), ratings |

---

## 3. Data

### 3.1 Source
**Foursquare Global-scale Check-in Dataset** (Yang, Zhang, Chen and Qu, 2015): 33,278,683 check-ins by 266,909 users at 3,680,126 venues in 415 cities across 77 countries, collected from April 2012 to September 2013.
Download: https://sites.google.com/site/yangdingqi/home/foursquare-dataset

The three tab-separated files are expected in `data/raw/`:

| File | Columns |
|---|---|
| `dataset_TIST2015_Checkins.txt` | user id, venue id, UTC time, timezone offset (minutes) |
| `dataset_TIST2015_POIs.txt` | venue id, latitude, longitude, venue category, country code |
| `dataset_TIST2015_Cities.txt` | city, latitude, longitude, country code, country, city type |

The raw data (about 3 GB) is **not** stored in this repository.

### 3.2 Real vs synthetic fields
The real data has no price, budget or rating, which this topic needs. Those fields were **synthesised** with seeded, documented rules (`src/touristrec/synth.py`, seed 42). Ranking evaluation uses only the **real** held-out check-ins.

| Field | Origin |
|---|---|
| User, venue, check-ins, timestamps, GPS, category, country | **Real** |
| Theme (7 tourism themes), nearest major city, user home country, user theme shares | Real-derived |
| Price level (0-3), entry fee (USD), visit hours | **Synthetic** (rules by theme and country cost level) |
| User budget level (1-3), max entry fee | **Synthetic** (from price of visited places plus noise) |
| Rating (1-5) | **Synthetic** (item quality + user bias + interest match + repeat visits - budget overshoot + noise) |

Every column is documented in [`docs/DATA_DICTIONARY.md`](docs/DATA_DICTIONARY.md).

### 3.3 Cleaning and filtering
1. **Attraction filter:** keep venues whose category maps to one of 7 tourism themes (Nature & Outdoors, Religious & Spiritual, Landmarks & Views, Culture & History, Arts, Beaches & Water, Family & Fun). Food, shops, offices, transport and similar are excluded.
2. **De-duplicate** identical check-ins and aggregate to one row per user and attraction.
3. **k-core filter:** keep users with at least 5 attractions and attractions with at least 5 visitors, repeated until stable.
4. **User cap:** a seeded random sample of 15,000 users, followed by the k-core filter again, keeps the project fast.
5. **Geography:** attach the nearest listed major city (within 100 km) and country to each attraction.

| Stage | Count |
|---|---|
| All venues | 3,680,126 |
| Attraction-type venues | 196,762 |
| Attraction check-ins | 1,912,119 |
| Unique user-venue pairs | 1,091,326 |
| After k-core filter | 455,573 pairs |
| **Final dataset** | **8,631 users, 3,955 attractions, 68,244 interactions** |

The project minimum (500 users, 500 items, 10,000 interactions) is met.

---

## 4. Pipeline

```
Raw data -> Cleaning -> EDA -> Interaction matrix -> Baseline -> Personalised model
        -> Advanced model -> Evaluation -> Top-N recommendations -> Prototype
```

| Stage | Where |
|---|---|
| Cleaning and dataset build | `scripts/01_build_dataset.py`, `src/touristrec/prepare.py`, `synth.py` |
| EDA | notebook section 5, dashboard "Exploratory analysis" |
| Split and matrices | `src/touristrec/splits.py` |
| Models | `src/touristrec/models.py` |
| Evaluation | `scripts/02_run_experiments.py`, `src/touristrec/evaluation.py`, `pipeline.py` |
| Confidence intervals, segments, exposure | `scripts/03_extra_analysis.py` |
| Top-N and explanations | `src/touristrec/recommend.py` |
| Prototype | `app/streamlit_app.py` |

---

## 5. Exploratory analysis

The data is very sparse and strongly skewed towards a few popular attractions, so a naive "most popular" recommender looks reasonable but ignores most of the catalogue.

| Popularity long tail | World coverage |
|---|---|
| ![Long tail](reports/figures/long_tail.png) | ![World map](reports/figures/world_map.png) |

| Attractions per theme | Top countries |
|---|---|
| ![Themes](reports/figures/themes.png) | ![Countries](reports/figures/countries.png) |

| Traveller activity | Synthetic ratings |
|---|---|
| ![User activity](reports/figures/user_activity.png) | ![Ratings](reports/figures/rating_hist.png) |

---

## 6. Models

| Model | Role | How it works |
|---|---|---|
| **Popularity** | Baseline | Ranks attractions by number of unique visitors; identical for everyone |
| **Content-based** | Personalised | User profile is the average of the features (theme, category, city, country, price) of visited attractions; ranks by cosine similarity |
| **Item-kNN CF** | Personalised | Neighbourhood collaborative filtering with shrunk cosine similarity on binary visits (100 neighbours) |
| **SVD (PureSVD)** | Advanced | Latent-factor model on the binary visit matrix; number of factors tuned on validation (128 chosen); a popularity-discounted variant reduces popularity bias |
| **Hybrid** | Advanced | Weighted blend of z-scored SVD, kNN, content and popularity scores; weights tuned on validation NDCG@10 (chosen: SVD 0, kNN 1.0, content 0.5, popularity 0.15) |
| **Cold-start recommender** | New travellers | No history: ranks by stated interests, budget and place, using quality and popularity |
| **Biased ALS** | Rating prediction | Matrix factorisation with user and item biases for the (synthetic) 1-5 ratings |

Each recommendation in the demo comes with a short explanation (similar visited attractions, matched interests, home country).

---

## 7. Evaluation protocol

- **Split:** temporal leave-one-out per user. The most recent new attraction is the test item, the one before is validation, everything earlier is training (train 50,982, validation 8,608, test 8,598 interactions). Attractions that never appear in training are dropped from evaluation (23 validation, 33 test).
- **Tuning:** SVD factors and hybrid weights are chosen on validation only. Final models are refitted on train + validation and scored once on test.
- **Test sample:** up to 5,000 randomly chosen test travellers (seeded). Differences below about 0.01 are within sampling noise.
- **Ranking metrics** (K = 5, 10, 20): HR@K (equals Recall@K with one held-out item), NDCG@K, MRR@K.
- **Beyond-accuracy metrics** (K = 10): catalogue coverage, novelty (mean self-information), intra-list diversity (ILD), average popularity, head share (share of recommendations from the top 20% most popular items), Gini index, and countries per list.
- **Rating prediction:** RMSE and MAE on the synthetic ratings (supplementary).

---

## 8. Results

### 8.1 Ranking accuracy (test set)

| Model | HR@5 | NDCG@5 | MRR@5 | HR@10 | NDCG@10 | MRR@10 | HR@20 | NDCG@20 | MRR@20 |
|---|---|---|---|---|---|---|---|---|---|
| Popularity (baseline) | 0.0662 | 0.0386 | 0.0296 | 0.1026 | 0.0500 | 0.0342 | 0.1378 | 0.0589 | 0.0366 |
| Content-based | 0.0712 | 0.0436 | 0.0346 | 0.1294 | 0.0622 | 0.0421 | 0.2104 | 0.0826 | 0.0477 |
| Item-kNN CF | 0.1948 | 0.1260 | 0.1034 | 0.2900 | 0.1566 | 0.1160 | 0.4086 | 0.1868 | 0.1243 |
| SVD (MF) | 0.1016 | 0.0679 | 0.0568 | 0.1582 | 0.0861 | 0.0643 | 0.2338 | 0.1053 | 0.0696 |
| SVD popularity-discounted | 0.0970 | 0.0646 | 0.0539 | 0.1514 | 0.0821 | 0.0611 | 0.2230 | 0.1001 | 0.0660 |
| **Hybrid** | **0.1964** | **0.1274** | **0.1048** | **0.2966** | **0.1596** | **0.1180** | **0.4162** | **0.1899** | **0.1263** |

### 8.2 Beyond accuracy (K = 10)

| Model | Coverage | Novelty | ILD | Avg. popularity | Head share | Gini | Countries / list |
|---|---|---|---|---|---|---|---|
| Popularity (baseline) | 0.0051 | 4.30 | 0.634 | 524.9 | 1.000 | 0.997 | 1.96 |
| Content-based | 0.8432 | 9.63 | 0.139 | 23.5 | 0.288 | 0.635 | 1.06 |
| Item-kNN CF | 0.6579 | 7.18 | 0.584 | 166.7 | 0.789 | 0.834 | 1.31 |
| SVD (MF) | 0.2733 | 7.70 | 0.636 | 49.3 | 0.923 | 0.891 | 1.55 |
| SVD popularity-discounted | 0.3997 | 8.18 | 0.611 | 38.1 | 0.794 | 0.838 | 1.37 |
| **Hybrid** | 0.6448 | 7.15 | 0.553 | 175.5 | 0.788 | 0.837 | 1.26 |

![Accuracy vs novelty](reports/figures/accuracy_vs_novelty.png)

### 8.3 Rating prediction (synthetic ratings, supplementary)

| Model | RMSE | MAE |
|---|---|---|
| Global mean | 0.8785 | 0.7508 |
| User + item bias baseline | 0.7210 | 0.5819 |
| Biased MF (ALS) | 0.7213 | 0.5822 |

Because the ratings are synthetic and built mainly from item quality and user bias, matrix factorisation adds nothing beyond the bias baseline. These numbers show that the method works, not real-world rating accuracy.

### 8.4 Confidence intervals and fairness
`scripts/03_extra_analysis.py` adds 95% bootstrap confidence intervals and paired significance tests for every model comparison (for example, whether the Hybrid really beats Item-kNN), HR@K curves for K = 1 to 50, accuracy by traveller segment (activity level, budget level, home country, main interest) and the share of Top-10 recommendations going to each country and theme. These are shown on the dashboard's **Results** and **Fairness and segments** pages and saved in `reports/` (`bootstrap_ci.csv`, `paired_differences.csv`, `hr_curve.csv`, `segment_results.csv`, `exposure_country.csv`, `exposure_theme.csv`).

### 8.5 Key findings
- Every personalised model beats the popularity baseline; Item-kNN and the hybrid are about 3x better on HR@10 and NDCG@10.
- The tuned hybrid gave SVD a weight of 0, so it is effectively kNN + content + a small popularity term; it is comparable to Item-kNN.
- Popularity recommends the same few places to everyone (0.5% coverage, Gini 0.997).
- Content-based filtering has the highest coverage and novelty but low accuracy and low diversity within each list.
- A popularity discount on SVD trades a little accuracy for more coverage and novelty (coverage 0.27 to 0.40).

---

## 9. Discussion

- **Sparsity and popularity bias:** only 0.2% of the traveller-attraction matrix is filled, and visits are concentrated on a small share of popular attractions (see the long-tail plot). The popularity baseline exposes only a handful of places.
- **Accuracy vs diversity and novelty:** the most accurate models are not the most novel. Content-based lists are novel but repetitive; popularity discounting shows the trade-off clearly.
- **Cold start:** new travellers are handled by the interests-and-budget recommender. New attractions with no visits are excluded from evaluation; content features could place them in future work.
- **Privacy:** check-ins are location traces; even anonymised, visit patterns and home country can identify people. A real system needs consent, minimisation and possibly aggregation or noise.
- **Fairness:** lists average only about 1.3 countries and favour well-covered cities, so lesser-known destinations are under-exposed. Coverage and countries-per-list reveal this.
- **Explainability:** every demo recommendation includes a reason (similar visited place, matched interest, home country).

---

## 10. Dashboard

An interactive Streamlit dashboard explains the whole project and runs the recommender live:

| Page | Content |
|---|---|
| Overview | Problem, pipeline, dataset metrics, headline result |
| Data and cleaning | Source, real vs synthetic fields, cleaning funnel charts, data samples |
| Exploratory analysis | Long tail, traveller activity, themes, countries, cities, world map, synthetic fields |
| Models and method | Split, model descriptions, metrics, SVD and hybrid tuning |
| Results | Accuracy table and charts, **95% bootstrap confidence intervals and paired significance tests**, HR@K curves, beyond-accuracy comparison, trade-off plot, rating prediction |
| Fairness and segments | Accuracy by traveller group (activity, budget, home country, main interest) and **exposure of countries and themes** in the recommendations |
| Discussion | Sparsity, cold start, privacy, fairness, explainability, limitations |
| Recommendation demo | Top-10 for an existing traveller (any model, filters, map, explanations), **variety and hidden-gems re-ranking**, **score breakdown per recommendation**, comparison with popularity, CSV download; or a new traveller from interests |
| Trip planner | Choose a country or city, days, interests and budget; get a day-by-day plan with estimated cost and a map |
| Attraction explorer | Pick an attraction and see which places the same travellers visit and which are similar in content |
| About and reproduce | Run steps, data citation, real vs synthetic summary |

```bash
python -m streamlit run app/streamlit_app.py
```

<!-- After adding screenshots to docs/screenshots/, uncomment:
![Overview](docs/screenshots/overview.png)
![Results](docs/screenshots/results.png)
![Demo](docs/screenshots/demo.png)
-->

---

## 11. How to run

### 11.1 Requirements
Python 3.10 or newer. Dependencies are listed in `requirements.txt` (numpy, pandas, scipy, scikit-learn, matplotlib, pyarrow, streamlit, pytest, jupyter).

### 11.2 Quick start: dashboard only
Needs `data/processed/` and `reports/` (included or generated, see 11.3).
```bash
git clone https://github.com/halima-04/TourWise-Tourist-Recommender.git
cd TourWise-Tourist-Recommender
python -m pip install -r requirements.txt
python -m streamlit run app/streamlit_app.py
```

### 11.3 Full reproduction from the raw data
1. Download the Foursquare dataset (section 3.1) and place the three `.txt` files in `data/raw/`.
2. Build the dataset (cleaning plus synthetic fields; takes several minutes):
   ```bash
   python scripts/01_build_dataset.py
   ```
3. Train, tune and evaluate every model (writes tables and figures to `reports/`):
   ```bash
   python scripts/02_run_experiments.py
   ```
4. Confidence intervals, segment results and exposure tables (fast; reuses the tuned settings from step 3):
   ```bash
   python scripts/03_extra_analysis.py
   ```
5. Launch the dashboard:
   ```bash
   python -m streamlit run app/streamlit_app.py
   ```

Useful options: `--max-users 0` (no user cap, more countries, slower), `--min-user` and `--min-item` (k-core thresholds).

### 11.4 Google Colab
1. Put the project folder in Google Drive at `MyDrive/tourist-recsys` and the three raw files in `data/raw/`.
2. Open `notebooks/tourist_recommender.ipynb` in Colab and choose **Runtime > Run all**. The first cell mounts Drive and sets the paths. The notebook covers every pipeline step with plots, results, example Top-10 lists, a budget-filtered list and a cold-start demo.

### 11.5 VS Code
Open the project folder, select a Python interpreter that has the requirements, and run the commands above in the integrated terminal. The notebook also runs in VS Code with the Jupyter extension.

---

## 12. Repository structure

```
app/                 streamlit_app.py            dashboard and live demo
src/touristrec/      config, data_loading, prepare, synth, splits, models,
                     evaluation, recommend, pipeline, viz
scripts/             01_build_dataset.py, 02_run_experiments.py, 03_extra_analysis.py
notebooks/           tourist_recommender.ipynb   end-to-end notebook (Colab and VS Code)
tests/               test_pipeline.py, make_sample_raw.py
docs/                DATA_DICTIONARY.md, REPORT_OUTLINE.md
reports/             results tables (CSV/JSON) and figures/
data/raw/            raw Foursquare files (not committed)
data/processed/      cleaned, enriched dataset (parquet and csv.gz)
```

---

## 13. Reproducibility and testing

- All randomness (user cap, synthetic fields, evaluation sample, SVD) uses seed 42 (`src/touristrec/config.py`), so reruns give the same data and results.
- Tuning uses the validation split only; the test split is scored once.
- Tests (`python -m pytest -q tests`) check dataset size requirements, synthetic field ranges, absence of leakage between train and test, that recommendations exclude seen items, the metric formulas, and the re-ranking and trip-planner logic. They run on a small **fake** dataset in the raw Foursquare format (`tests/make_sample_raw.py`); it is for smoke testing only and never used for reported results.

---

## 14. Troubleshooting

| Problem | Fix |
|---|---|
| `pip` or `streamlit` executables blocked on a managed laptop | Use `python -m pip ...` and `python -m streamlit ...` |
| Packages in a new virtual environment blocked by an Application Control policy | Use the system Python that already has the packages |
| Parquet cannot be read (pyarrow blocked) | The loader falls back to `data/processed/*.csv.gz`. Create them with: `import pandas as pd; [pd.read_parquet(f"data/processed/{n}.parquet").to_csv(f"data/processed/{n}.csv.gz", index=False) for n in ("interactions","items","users")]` |
| Build runs out of memory (Colab) | Lower `MAX_USERS` in `src/touristrec/config.py`, or use a High-RAM runtime |
| Dashboard says "No processed data" | Run `scripts/01_build_dataset.py`, or copy `data/processed/` |
| Dashboard pages show missing results | Run `scripts/02_run_experiments.py`, or copy `reports/` |

---

## 15. Limitations and future work

**Limitations**
- Foursquare data is from 2012 to 2013, and the public file has no venue names, so attractions are labelled by category, city and country (an optional `data/processed/item_names.csv` with `venue_id,name` adds names).
- Price, budget and ratings are synthetic, so rating-prediction results are illustrative only.
- Evaluation uses one held-out visit per user; users are not guaranteed to be tourists.
- The 15,000-user cap limits country coverage (41 of 77 countries remain after filtering).

**Future work**
- Venue names and text descriptions for richer content-based features.
- Real ratings or reviews instead of synthetic ones.
- Time, season and trip context; group travel.
- Diversity-aware re-ranking and fairness constraints across countries.
- Online evaluation with real users.

---

## 16. References

- Yang, D., Zhang, D., Chen, L., Qu, B. (2015). *NationTelescope: Monitoring and visualizing large-scale collective behavior in LBSNs.* Journal of Network and Computer Applications, 55, 170-180.
- Yang, D., Zhang, D., Qu, B. (2016). *Participatory cultural mapping based on collective behavior data in location-based social networks.* ACM Transactions on Intelligent Systems and Technology.
- Dataset page: https://sites.google.com/site/yangdingqi/home/foursquare-dataset
