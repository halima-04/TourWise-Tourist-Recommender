# Tourist Attraction Recommender (DSA 4060XA)

Personalised Top-N recommendations of tourist attractions worldwide, from a popularity baseline to
content-based, item-kNN, SVD and a tuned hybrid, with a Streamlit demo.

**Author:** Halima Mahdi Mohammed · USIU-Africa · ID 670315

## Problem definition
- **Users:** travellers (anonymised Foursquare users).
- **Items:** tourist attractions (museums, landmarks, parks, beaches, temples, zoos, ...) in 77 countries.
- **Interaction:** a check-in at the attraction (implicit feedback, aggregated per user-attraction pair).
- **Objective:** rank attractions a user has not visited so the next one they visit is near the top.

## Data
| Part | Source | Real / synthetic |
|---|---|---|
| Users, venues, check-ins, timestamps, GPS, venue category, country | Foursquare *Global-scale Check-in Dataset*, Yang et al. (2015), https://sites.google.com/site/yangdingqi/home/foursquare-dataset | **Real** |
| Theme (7 tourism themes), nearest major city, user home country, user theme shares | Derived from the real data | Real-derived |
| Price level, entry fee (USD), visit hours, budget level, 1-5 rating | `src/touristrec/synth.py` (seeded rules) | **Synthetic** |

Ranking evaluation uses only real held-out check-ins. Synthetic fields drive budget filters, the cold-start
recommender and the MAE/RMSE experiment. See `docs/DATA_DICTIONARY.md` for every column and rule.

Cleaning: keep attraction-category venues only, drop duplicate check-ins, aggregate to unique user-venue pairs,
iterative k-core (users >= 5 attractions, attractions >= 5 visitors), seeded cap of 15,000 users.

## Setup
```bash
git clone <your-repo-url> && cd tourist-recsys
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```
1. Download and unzip the Foursquare global check-in dataset into `data/raw/`
   (`dataset_TIST2015_Checkins.txt`, `dataset_TIST2015_POIs.txt`, `dataset_TIST2015_Cities.txt`).
2. Build the dataset: `python scripts/01_build_dataset.py`
3. Train and evaluate: `python scripts/02_run_experiments.py` (tables and figures go to `reports/`)
4. Demo: `streamlit run app/streamlit_app.py`
5. Or run everything step by step in `notebooks/tourist_recommender.ipynb`.

**Google Colab:** unzip the project into `MyDrive/tourist-recsys`, put the raw files in `data/raw/`,
open the notebook from Drive and run all cells (the first cell mounts Drive).

**Offline smoke test (fake data, never report these numbers):**
```bash
python tests/make_sample_raw.py data/sample_raw
python scripts/01_build_dataset.py --raw data/sample_raw --out data/sample_processed
python -m pytest -q tests
```

## Models
| Model | Role |
|---|---|
| Popularity | Baseline |
| Content-based | Personalised: user profile = mean of visited attractions' theme/category/city/country/price features |
| Item-kNN CF | Personalised: shrunk cosine neighbourhood on binary visits |
| SVD (PureSVD) | Advanced: latent factors, rank tuned on validation; plus a popularity-discounted variant |
| Hybrid | Advanced: z-scored blend of SVD, kNN, content, popularity; weights tuned on validation NDCG@10 |
| Biased ALS | Rating prediction (MAE/RMSE) on synthetic ratings |
| Cold-start | New traveller: interests + budget + place, ranked by quality and popularity |

## Evaluation
Temporal leave-one-out per user (last new attraction = test, previous = validation).
Ranking: HR@K (= Recall@K), NDCG@K, MRR@K for K = 5, 10, 20.
Beyond accuracy: coverage, novelty, intra-list diversity, average popularity, head share, Gini, countries per list.
Rating: RMSE, MAE.

## Layout
```
src/touristrec/   config, data_loading, prepare, synth, splits, models, evaluation, recommend, pipeline, viz
scripts/          01_build_dataset.py, 02_run_experiments.py
notebooks/        tourist_recommender.ipynb
app/              streamlit_app.py
tests/            pytest suite + fake-data generator
docs/             DATA_DICTIONARY.md, REPORT_OUTLINE.md
reports/          results tables and figures (generated)
```

## Limitations
Foursquare data is from 2012-2014; venue names are not in the public global file, so attractions are labelled
by category, city and country (add `data/processed/item_names.csv` with `venue_id,name` to show names);
price and ratings are synthetic; one held-out item per user; users are not guaranteed to be tourists.
