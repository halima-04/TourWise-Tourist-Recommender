# TourWise: Tourist Attraction Recommender

**Personalised Top-N recommendations of tourist attractions worldwide**,
built using real Foursquare check-in data, multiple recommendation
algorithms, and an interactive Streamlit dashboard.

[![Live
Demo](https://img.shields.io/badge/Live%20Demo-Open%20TourWise-0E8A78?style=for-the-badge)](https://tourwise-tourist-recommender-8t5esh8xdmjc8sx4rnw3f9.streamlit.app/)

**Live application:**
https://tourwise-tourist-recommender-8t5esh8xdmjc8sx4rnw3f9.streamlit.app/\
**GitHub repository:**
https://github.com/halima-04/TourWise-Tourist-Recommender\
**Course:** DSA 4060XA -- Recommender Systems, Individual Project (Topic
22: Tourist Attraction Recommender)\
**Author:** Halima Mahdi Mohammed\
**Institution:** USIU-Africa

------------------------------------------------------------------------

## Contents

1.  [Project Overview](#1-project-overview)
2.  [Problem Definition and
    Objectives](#2-problem-definition-and-objectives)
3.  [Dataset and Data Preparation](#3-dataset-and-data-preparation)
4.  [Why Synthetic Data Was Used](#4-why-synthetic-data-was-used)
5.  [System Pipeline](#5-system-pipeline)
6.  [Exploratory Data Analysis](#6-exploratory-data-analysis)
7.  [Recommendation Models](#7-recommendation-models)
8.  [Evaluation Methodology](#8-evaluation-methodology)
9.  [Experimental Results](#9-experimental-results)
10. [Interpretation and Discussion](#10-interpretation-and-discussion)
11. [Streamlit Dashboard](#11-streamlit-dashboard)
12. [Technologies Used](#12-technologies-used)
13. [Installation and Running
    Locally](#13-installation-and-running-locally)
14. [Reproducing the Experiments](#14-reproducing-the-experiments)
15. [Repository Structure](#15-repository-structure)
16. [Reproducibility and Testing](#16-reproducibility-and-testing)
17. [Limitations and Future Work](#17-limitations-and-future-work)
18. [References](#18-references)

------------------------------------------------------------------------

## 1. Project Overview

TourWise is a personalised tourist attraction recommendation system
designed to help travellers discover places that better match their
interests and travel preferences.

Instead of presenting the same popular attractions to every traveller,
TourWise analyses historical attraction visits and attraction
characteristics to generate personalised Top-N recommendations. The
system also supports discovery based on location, tourism interests and
budget-related preferences.

The project compares a popularity baseline, content-based filtering,
item-based collaborative filtering, matrix factorisation and a tuned
hybrid recommender. An interactive Streamlit dashboard brings together
the data analysis, model explanations, evaluation results,
recommendation demo, attraction explorer and trip planner.

### Live application

The deployed dashboard is publicly available:

**[Launch the TourWise
Dashboard](https://tourwise-tourist-recommender-8t5esh8xdmjc8sx4rnw3f9.streamlit.app/)**

The application is hosted on Streamlit Community Cloud.

### Project at a glance

  -----------------------------------------------------------------------
  Component                           Description
  ----------------------------------- -----------------------------------
  Domain                              Tourist attraction recommendation

  Main data source                    Foursquare Global-scale Check-in
                                      Dataset

  Final dataset                       8,631 users, 3,955 attractions,
                                      68,244 interactions

  Geographical coverage               41 countries and 184 cities

  Recommendation approaches           Popularity, content-based,
                                      Item-kNN, SVD and hybrid

  Main evaluation                     Temporal held-out ranking
                                      evaluation

  Application                         Streamlit interactive dashboard

  Reproducibility seed                42
  -----------------------------------------------------------------------

------------------------------------------------------------------------

## 2. Problem Definition and Objectives

### 2.1 Problem statement

Travellers have different interests, budgets and geographical
preferences, making it difficult to identify attractions that are
personally relevant. Many discovery platforms rely heavily on popularity
or generic search results. Such approaches can repeatedly promote a
small group of well-known attractions while overlooking places that may
be more suitable for an individual traveller.

TourWise addresses this problem by applying recommender-system
techniques to historical user--attraction interactions and attraction
characteristics. Its goal is to rank attractions that a traveller is
more likely to find relevant while also examining discovery, novelty,
diversity and geographical exposure.

### 2.2 Objectives

The project aims to:

1.  Prepare a tourism-focused dataset from real-world traveller check-in
    records.
2.  Explore traveller behaviour and attraction popularity patterns.
3.  Implement a popularity-based baseline and personalised
    recommendation models.
4.  Develop an advanced matrix-factorisation and hybrid recommendation
    approach.
5.  incorporate contextual information such as location, interests and
    budget into the application experience.
6.  Evaluate recommendation quality using ranking and beyond-accuracy
    metrics.
7.  Build and deploy an interactive dashboard demonstrating the
    recommendation system.

### 2.3 Problem formulation

-   **Users:** anonymised Foursquare users.
-   **Items:** venues classified as tourist attractions.
-   **Interactions:** observed check-ins, aggregated to user--attraction
    pairs.
-   **Task:** rank attractions a user has not previously visited.
-   **Evaluation target:** whether the next held-out attraction visited
    by a user appears near the top of the recommended list.

------------------------------------------------------------------------

## 3. Dataset and Data Preparation

### 3.1 Data source

The project uses the **Foursquare Global-scale Check-in Dataset**
described by Yang, Zhang, Chen and Qu (2015).

The original dataset contains approximately:

-   33,278,683 check-ins.
-   266,909 users.
-   3,680,126 venues.
-   415 cities.
-   77 countries.

The records include anonymised user identifiers, venue identifiers,
timestamps, geographical coordinates and venue categories.

**Dataset source:**\
https://sites.google.com/site/yangdingqi/home/foursquare-dataset

The raw dataset files expected by the project are:

  -----------------------------------------------------------------------
  File                                Information
  ----------------------------------- -----------------------------------
  `dataset_TIST2015_Checkins.txt`     User ID, venue ID, UTC timestamp
                                      and timezone offset

  `dataset_TIST2015_POIs.txt`         Venue ID, latitude, longitude,
                                      venue category and country code

  `dataset_TIST2015_Cities.txt`       City, coordinates, country and city
                                      type
  -----------------------------------------------------------------------

The original raw data is not included in this GitHub repository because
of its size.

### 3.2 Tourism-focused filtering

The original Foursquare data includes many venue types that are not
relevant to tourist attraction recommendations, such as offices, shops,
restaurants and transport locations.

The project filters venues to retain tourism-related categories and
groups them into seven themes:

1.  Nature and Outdoors
2.  Religious and Spiritual
3.  Landmarks and Views
4.  Culture and History
5.  Arts
6.  Beaches and Water
7.  Family and Fun

### 3.3 Cleaning and preparation

The data preparation process includes:

1.  Loading and inspecting the raw Foursquare files.
2.  Filtering venues using the tourism category mapping.
3.  Removing duplicate check-ins.
4.  Aggregating visits into user--venue interactions.
5.  Applying iterative k-core filtering to retain users and attractions
    with sufficient activity.
6.  Sampling up to 15,000 users using a fixed random seed to keep the
    experiments computationally manageable.
7.  Associating attractions with geographical information and nearby
    major cities.
8.  Generating additional contextual fields where the original dataset
    does not provide them.
9.  Saving the processed data for model training and dashboard use.

### 3.4 Dataset filtering summary

  Processing stage                             Count
  ------------------------------------- ------------
  Original venues                          3,680,126
  Tourism-related venues                     196,762
  Check-ins at tourism-related venues      1,912,119
  Unique user--venue pairs                 1,091,326
  Pairs after k-core filtering               455,573
  **Final users**                          **8,631**
  **Final attractions**                    **3,955**
  **Final interactions**                  **68,244**

The final dataset contains 41 countries and 184 cities. It meets the
project requirement of at least 500 users, 500 items and 10,000
interactions.

The resulting user--attraction interaction matrix has approximately
**99.80% sparsity**, meaning that most users have interacted with only a
small fraction of the available attractions.

------------------------------------------------------------------------

## 4. Why Synthetic Data Was Used

### 4.1 Reason for using synthetic data

The original Foursquare dataset provides real check-ins, venue
categories, timestamps and geographical information. However, it does
not contain several contextual fields that are useful for demonstrating
a tourist attraction recommender, particularly:

-   Attraction entry fees or price levels.
-   Traveller budget preferences.
-   Explicit attraction ratings.
-   Estimated visit duration.

The project therefore generates selected supplementary fields using
documented, seeded rules. This makes it possible to demonstrate
budget-aware filtering, rating-related functionality and trip-planning
features without incorrectly claiming that these fields were collected
from Foursquare.

**Synthetic data supplements the real dataset; it does not replace the
real user--attraction interactions.**

### 4.2 Real, derived and synthetic fields

  Field                         Source / treatment
  ----------------------------- ---------------------------------------
  User identifiers              Real Foursquare data
  Venue identifiers             Real Foursquare data
  Check-in interactions         Real Foursquare data
  Timestamps                    Real Foursquare data
  Latitude and longitude        Real Foursquare data
  Venue categories              Real Foursquare data
  Country information           Real Foursquare data
  Seven tourism themes          Derived from venue categories
  Nearest major city            Derived from geographical information
  User home country             Derived from visit history
  User theme-interest shares    Derived from visit history
  Attraction price level        Synthetic
  Estimated entry fee in USD    Synthetic
  Estimated visit hours         Synthetic
  User budget level             Synthetic
  User maximum entry fee        Synthetic
  Attraction rating from 1--5   Synthetic

The generation logic is documented in `src/touristrec/synth.py`, and the
fields are described in `docs/DATA_DICTIONARY.md`.

### 4.3 How the synthetic fields are generated

The synthetic values are generated using reproducible rules and a fixed
random seed of 42.

-   Attraction price levels and estimated entry fees are generated using
    tourism theme and country cost-level rules.
-   User budget levels and maximum entry fees are estimated from the
    prices of attractions in a user's visit history, with controlled
    variation.
-   Synthetic ratings are generated using factors such as attraction
    quality, user bias, interest match, repeat visits, budget overshoot
    and random noise.
-   Estimated visit hours are generated as supplementary attraction
    information.

These values are **illustrative estimates**, not verified prices, actual
traveller budgets or genuine visitor reviews.

### 4.4 Protection of the main evaluation

The distinction between real and synthetic data is important when
interpreting the experimental results.

**The main recommendation ranking evaluation uses real held-out
Foursquare check-in interactions.** Synthetic ratings are used only in
the supplementary rating-prediction experiment. Synthetic prices and
budgets support contextual features in the application; they are not
treated as verified real-world financial information.

This separation allows the project to demonstrate additional features
while keeping the main ranking evaluation grounded in observed user
behaviour.

------------------------------------------------------------------------

## 5. System Pipeline

The overall workflow is:

``` text
Foursquare raw data
        |
        v
Data inspection and cleaning
        |
        v
Tourism category filtering
        |
        v
User–attraction interaction preparation
        |
        v
Contextual feature generation
        |
        v
Exploratory data analysis
        |
        v
Train / validation / test split
        |
        v
Recommendation model development
        |
        v
Model tuning and evaluation
        |
        v
Top-N recommendation generation
        |
        v
Streamlit dashboard and deployment
```

  Stage                        Main implementation
  ---------------------------- ---------------------------------
  Dataset construction         `scripts/01_build_dataset.py`
  Data preparation             `src/touristrec/prepare.py`
  Synthetic field generation   `src/touristrec/synth.py`
  Data splitting               `src/touristrec/splits.py`
  Recommendation models        `src/touristrec/models.py`
  Evaluation                   `src/touristrec/evaluation.py`
  Model experiments            `scripts/02_run_experiments.py`
  Additional analysis          `scripts/03_extra_analysis.py`
  Recommendation generation    `src/touristrec/recommend.py`
  Dashboard                    `app/streamlit_app.py`

------------------------------------------------------------------------

## 6. Exploratory Data Analysis

Exploratory data analysis was performed to understand traveller
activity, attraction popularity, geographical coverage and tourism-theme
distribution.

### 6.1 Attraction popularity and long-tail distribution

The long-tail distribution illustrates how a relatively small number of
attractions receive a large share of visits, while many attractions
receive fewer visits. This is an important reason to evaluate catalogue
coverage and popularity bias.

![Long-tail distribution of attractions](reports/figures/long_tail.png)

### 6.2 Geographical coverage

The following map shows the geographical distribution of attractions
represented in the final dataset.

![World map of attractions](reports/figures/world_map.png)

The country distribution provides another view of the geographical
representation in the dataset.

![Attraction distribution by country](reports/figures/countries.png)

### 6.3 Tourism theme distribution

Attractions are grouped into seven tourism themes to support
content-based recommendation and interest matching.

![Distribution of tourism themes](reports/figures/themes.png)

### 6.4 Traveller activity

The user activity distribution shows how frequently travellers
interacted with attractions in the prepared dataset.

![Traveller activity distribution](reports/figures/user_activity.png)

### 6.5 Supplementary rating distribution

The following chart shows the generated 1--5 rating values used in the
supplementary rating-prediction experiment. These are synthetic ratings,
not actual Foursquare reviews.

![Synthetic rating distribution](reports/figures/rating_hist.png)

------------------------------------------------------------------------

## 7. Recommendation Models

TourWise compares baseline, personalised and advanced recommendation
approaches.

### 7.1 Popularity-based baseline

The popularity model ranks attractions according to the number of unique
users who visited them.

It provides a simple benchmark and does not require an individual user
profile.

**Limitation:** it tends to recommend the same highly visited
attractions to everyone and can have very low catalogue coverage.

### 7.2 Content-based filtering

Content-based filtering recommends attractions based on similarity
between attraction features and a traveller's inferred interests.

The system builds user profiles from previously visited attractions and
uses features such as tourism theme, category, location and
price-related attributes. Cosine similarity is used to compare user
profiles with candidate attractions.

**Strength:** it can recommend attractions based on their
characteristics, including attractions with fewer historical
interactions.

### 7.3 Item-based collaborative filtering (Item-kNN)

Item-kNN collaborative filtering identifies attractions that tend to be
visited by similar groups of users.

The model uses binary user--attraction interactions and shrunk cosine
similarity to identify neighbouring attractions. Recommendations are
generated using patterns in the traveller's previous visits.

**Strength:** it learns from collective traveller behaviour rather than
relying only on attraction metadata.

### 7.4 Matrix factorisation (SVD / PureSVD)

The SVD model represents users and attractions in a lower-dimensional
latent-factor space. It learns hidden relationships from the
user--attraction interaction matrix.

The number of latent factors is tuned using validation data. The
selected configuration uses 128 factors.

A popularity-discounted SVD variant is also evaluated to investigate
whether reducing the influence of highly popular attractions improves
discovery.

### 7.5 Hybrid recommendation

The hybrid model combines recommendation scores from:

-   SVD.
-   Item-kNN collaborative filtering.
-   Content-based similarity.
-   Popularity.

The component scores are standardised and combined using weights
selected through validation.

The selected weights were:

  Component         Tuned weight
  --------------- --------------
  SVD                       0.00
  Item-kNN                  1.00
  Content-based             0.50
  Popularity                0.15

The zero SVD weight means that SVD did not improve the selected
validation objective as part of this blend. Therefore, the tuned hybrid
is driven primarily by Item-kNN, with content-based and popularity
signals contributing additional information.

### 7.6 Cold-start recommendation

New travellers may not have historical check-in records. TourWise
therefore includes a cold-start recommendation approach that can use
stated interests, destination and budget-related preferences rather than
relying on a historical user profile.

### 7.7 Supplementary rating prediction

A separate rating-prediction experiment compares a global-mean baseline,
a user-and-item-bias baseline and biased matrix factorisation (ALS).
This experiment uses synthetic ratings and is interpreted separately
from the real-check-in ranking evaluation.

------------------------------------------------------------------------

## 8. Evaluation Methodology

### 8.1 Evaluation protocol

The main ranking experiment uses a temporal leave-one-out strategy.

For each eligible user:

-   Earlier interactions are used for training.
-   The interaction immediately before the most recent eligible
    interaction is used for validation.
-   The most recent eligible interaction is held out for testing.

The split contains:

  Dataset partition     Interactions
  ------------------- --------------
  Training                    50,982
  Validation                   8,608
  Test                         8,598

Up to 5,000 test travellers were sampled for the final evaluation using
a fixed random seed.

SVD factor selection and hybrid weight tuning use validation data. Final
model performance is measured on the held-out test set.

### 8.2 Ranking metrics

The ranking models are evaluated at K = 5, 10 and 20.

-   **Hit Rate (HR@K):** proportion of evaluated users for whom the
    held-out attraction appears in the Top-K list.
-   **Recall@K:** proportion of relevant held-out items retrieved. With
    one held-out item per user, it is equivalent to Hit Rate in this
    experiment.
-   **NDCG@K:** rewards relevant recommendations appearing higher in the
    ranked list.
-   **MRR@K:** measures the reciprocal rank of the first relevant
    recommendation.

### 8.3 Beyond-accuracy metrics

The project also evaluates:

-   **Catalogue coverage:** proportion of the attraction catalogue
    recommended across users.
-   **Novelty:** how uncommon the recommended attractions are based on
    their popularity.
-   **Intra-list diversity (ILD):** how different the attractions within
    a recommendation list are.
-   **Average popularity:** average historical popularity of recommended
    attractions.
-   **Head share:** share of recommendations belonging to the most
    popular 20% of attractions.
-   **Gini index:** concentration of recommendations across the
    catalogue.
-   **Countries per list:** geographical spread of the Top-10
    recommendations.

### 8.4 Rating prediction metrics

The supplementary rating-prediction experiment uses:

-   **RMSE:** Root Mean Squared Error.
-   **MAE:** Mean Absolute Error.

These results are based on synthetic ratings and must not be interpreted
as real-world rating accuracy.

------------------------------------------------------------------------

## 9. Experimental Results

### 9.1 Ranking accuracy on the held-out test set

The table below reports the actual results saved in
`reports/results_ranking.csv`.

  --------------------------------------------------------------------------------------------------------------------------------------------
  Model                           HR@5       NDCG@5        MRR@5        HR@10      NDCG@10       MRR@10        HR@20      NDCG@20       MRR@20
  ----------------------- ------------ ------------ ------------ ------------ ------------ ------------ ------------ ------------ ------------
  Popularity baseline           0.0662       0.0386       0.0296       0.1026       0.0500       0.0342       0.1378       0.0589       0.0366

  Content-based                 0.0712       0.0436       0.0346       0.1294       0.0622       0.0421       0.2104       0.0826       0.0477

  Item-kNN CF                   0.1948       0.1260       0.1034       0.2900       0.1566       0.1160       0.4086       0.1868       0.1243

  SVD (MF)                      0.1016       0.0679       0.0568       0.1582       0.0861       0.0643       0.2338       0.1053       0.0696

  SVD                           0.0970       0.0646       0.0539       0.1514       0.0821       0.0611       0.2230       0.1001       0.0660
  popularity-discounted                                                                                                           

  **Hybrid**                **0.1964**   **0.1274**   **0.1048**   **0.2966**   **0.1596**   **0.1180**   **0.4162**   **0.1899**   **0.1263**
  --------------------------------------------------------------------------------------------------------------------------------------------

The hybrid model achieved the highest ranking scores in this experiment.
At K = 10, its HR@10 was 0.2966 and its NDCG@10 was 0.1596, compared
with 0.1026 and 0.0500 respectively for the popularity baseline.

![Ranking accuracy comparison](reports/figures/accuracy.png)

### 9.2 Beyond-accuracy results at K = 10

  ----------------------------------------------------------------------------------------------------------------
  Model                     Coverage@10   Novelty@10      ILD@10         Avg.      Head      Gini   Countries/list
                                                                   popularity     share           
  ----------------------- ------------- ------------ ----------- ------------ --------- --------- ----------------
  Popularity baseline            0.0051         4.30       0.634        524.9     1.000     0.997             1.96

  Content-based              **0.8432**     **9.63**       0.139         23.5     0.288     0.635             1.06

  Item-kNN CF                    0.6579         7.18       0.584        166.7     0.789     0.834             1.31

  SVD (MF)                       0.2733         7.70   **0.636**         49.3     0.923     0.891             1.55

  SVD                            0.3997         8.18       0.611         38.1     0.794     0.838             1.37
  popularity-discounted                                                                           

  Hybrid                         0.6448         7.15       0.553        175.5     0.788     0.837             1.26
  ----------------------------------------------------------------------------------------------------------------

![Accuracy versus novelty](reports/figures/accuracy_vs_novelty.png)

### 9.3 Supplementary rating prediction results

The following experiment uses synthetic 1--5 ratings.

  Model                               RMSE          MAE
  --------------------------- ------------ ------------
  Global mean                       0.8785       0.7508
  User + item bias baseline     **0.7210**   **0.5819**
  Biased MF (ALS)                   0.7213       0.5822

The user-and-item-bias baseline performs marginally better than biased
matrix factorisation on these generated ratings. Since the ratings are
synthetic and generated using structured item and user effects, this
experiment is supplementary and does not establish real-world rating
prediction performance.

### 9.4 Additional statistical and segment analysis

The project also generates additional evaluation outputs:

  -----------------------------------------------------------------------
  File                                Purpose
  ----------------------------------- -----------------------------------
  `bootstrap_ci.csv`                  95% bootstrap confidence intervals

  `paired_differences.csv`            Paired comparisons between
                                      recommendation models

  `hr_curve.csv`                      Hit Rate across different
                                      recommendation list sizes

  `segment_results.csv`               Performance across traveller
                                      segments

  `exposure_country.csv`              Recommendation exposure by country

  `exposure_theme.csv`                Recommendation exposure by tourism
                                      theme

  `hybrid_tuning.csv`                 Validation results for hybrid
                                      weight combinations

  `svd_factor_tuning.csv`             SVD latent-factor tuning results
  -----------------------------------------------------------------------

These analyses help assess the stability of the results, differences
between traveller groups and the distribution of recommendations across
countries and tourism themes.

------------------------------------------------------------------------

## 10. Interpretation and Discussion

The experimental results reveal several important findings.

### 10.1 Personalisation improves ranking performance

All personalised approaches outperform the popularity baseline on the
held-out check-in ranking task. The hybrid model achieves the strongest
overall ranking performance, followed closely by Item-kNN collaborative
filtering.

### 10.2 Popularity bias limits discovery

The popularity baseline has a catalogue coverage of approximately
0.0051, or 0.51%. This means it repeatedly recommends a very small
portion of the available attraction catalogue.

Its head share is 1.0, showing that all its Top-10 recommendations fall
within the most popular 20% of attractions.

### 10.3 Content-based filtering supports discovery

Content-based filtering achieves the highest catalogue coverage (0.8432)
and novelty (9.63). However, it has lower ranking accuracy and lower
intra-list diversity than some alternatives. This demonstrates that
discovering less popular attractions does not automatically guarantee
the most relevant or varied individual lists.

### 10.4 Accuracy and diversity involve trade-offs

SVD achieves the highest intra-list diversity in this experiment, while
the hybrid achieves the strongest ranking accuracy. The results show why
recommendation quality should be evaluated using several complementary
metrics rather than accuracy alone.

### 10.5 Hybrid tuning selected a kNN-led combination

The tuned hybrid assigned SVD a weight of zero, while Item-kNN received
the largest weight. This indicates that SVD did not add useful
validation ranking performance to the selected blend. The final hybrid
is therefore best understood as a kNN-led combination supported by
content and popularity signals.

### 10.6 Statistical caution

The hybrid's advantage over Item-kNN is small. The bootstrap confidence
intervals and paired comparisons should be consulted before claiming
that the hybrid is statistically superior. The observed results
establish the best point estimates in this experiment, not necessarily a
conclusive difference between those two models.

------------------------------------------------------------------------

## 11. Streamlit Dashboard

TourWise includes an interactive Streamlit application that demonstrates
the project and allows users to explore its results.

**[Open the live TourWise
application](https://tourwise-tourist-recommender-8t5esh8xdmjc8sx4rnw3f9.streamlit.app/)**

The dashboard includes the following sections:

  -----------------------------------------------------------------------
  Dashboard section                   Functionality
  ----------------------------------- -----------------------------------
  Overview                            Introduces the project, problem,
                                      dataset and headline results

  Data and cleaning                   Explains the source data, cleaning
                                      process and real-versus-synthetic
                                      fields

  Exploratory analysis                Displays user activity, popularity,
                                      tourism themes, country
                                      distribution and geographical maps

  Models and method                   Explains the recommendation models,
                                      evaluation split and tuning

  Results                             Displays ranking metrics, charts,
                                      confidence intervals,
                                      beyond-accuracy comparisons and
                                      rating-prediction results

  Fairness and segments               Examines model performance across
                                      traveller segments and
                                      recommendation exposure across
                                      countries and themes

  Discussion                          Explores sparsity, cold start,
                                      popularity bias, privacy, fairness
                                      and limitations

  Recommendation demo                 Generates personalised Top-10
                                      recommendations, with filters,
                                      explanations, maps, score
                                      breakdowns and CSV export

  Trip planner                        Creates a suggested day-by-day plan
                                      using destination, duration,
                                      interests and budget preferences

  Attraction explorer                 Shows attractions visited by
                                      similar travellers and attractions
                                      with similar content

  About and reproduce                 Provides reproduction instructions,
                                      project information and dataset
                                      citations
  -----------------------------------------------------------------------

------------------------------------------------------------------------

## 12. Technologies Used

  -----------------------------------------------------------------------
  Technology                          Purpose
  ----------------------------------- -----------------------------------
  Python                              Main programming language

  Pandas                              Data manipulation and preprocessing

  NumPy                               Numerical computation

  SciPy                               Sparse matrices and scientific
                                      computing

  Scikit-learn                        Similarity calculations and
                                      machine-learning utilities

  Matplotlib                          Data visualisation

  PyArrow                             Parquet data storage

  Streamlit                           Interactive web application

  Altair                              Interactive charts in the dashboard

  Git and GitHub                      Version control and source-code
                                      hosting

  Google Colab                        Data processing and experimentation

  VS Code                             Development environment

  Streamlit Community Cloud           Public application deployment
  -----------------------------------------------------------------------

------------------------------------------------------------------------

## 13. Installation and Running Locally

### 13.1 Requirements

-   Python 3.10 or newer.
-   Git.
-   Python dependencies listed in `requirements.txt`.

### 13.2 Clone the repository

``` bash
git clone https://github.com/halima-04/TourWise-Tourist-Recommender.git
cd TourWise-Tourist-Recommender
```

### 13.3 Create and activate a virtual environment

On Windows:

``` bash
python -m venv .venv
.venv\Scripts\activate
```

### 13.4 Install dependencies

``` bash
python -m pip install -r requirements.txt
```

### 13.5 Run the dashboard

``` bash
python -m streamlit run app/streamlit_app.py
```

The dashboard will open in the browser.

------------------------------------------------------------------------

## 14. Reproducing the Experiments

To reproduce the full data preparation and experimental workflow:

1.  Download the original Foursquare dataset from the source linked in
    Section 3.
2.  Place the three required raw text files in `data/raw/`.
3.  Build the cleaned dataset and generate the supplementary synthetic
    fields:

``` bash
python scripts/01_build_dataset.py
```

4.  Train, tune and evaluate the recommendation models:

``` bash
python scripts/02_run_experiments.py
```

5.  Generate confidence intervals, segment analysis and recommendation
    exposure outputs:

``` bash
python scripts/03_extra_analysis.py
```

6.  Launch the application:

``` bash
python -m streamlit run app/streamlit_app.py
```

The scripts save processed datasets under `data/processed/` and
experiment results and figures under `reports/`.

### Google Colab

The project notebook is available at
`notebooks/tourist_recommender.ipynb`. It can be opened in Google Colab
after placing the project and raw dataset files in the expected Google
Drive locations.

### VS Code

Open the repository folder in VS Code, select the Python interpreter
containing the project dependencies, and run the commands above in the
integrated terminal.

------------------------------------------------------------------------

## 15. Repository Structure

``` text
TourWise-Tourist-Recommender/
│
├── app/
│   └── streamlit_app.py
│
├── data/
│   ├── raw/                    # Original raw data (not committed)
│   └── processed/              # Processed data used by the dashboard
│       ├── cleaning_report.json
│       ├── interactions.parquet
│       ├── items.parquet
│       └── users.parquet
│
├── docs/
│   ├── DATA_DICTIONARY.md
│   └── REPORT_OUTLINE.md
│
├── notebooks/
│   └── tourist_recommender.ipynb
│
├── reports/
│   ├── figures/
│   │   ├── accuracy.png
│   │   ├── accuracy_vs_novelty.png
│   │   ├── countries.png
│   │   ├── long_tail.png
│   │   ├── rating_hist.png
│   │   ├── themes.png
│   │   ├── user_activity.png
│   │   └── world_map.png
│   ├── results_ranking.csv
│   ├── results_rating.csv
│   ├── bootstrap_ci.csv
│   ├── paired_differences.csv
│   ├── hr_curve.csv
│   ├── segment_results.csv
│   ├── exposure_country.csv
│   ├── exposure_theme.csv
│   ├── hybrid_tuning.csv
│   └── svd_factor_tuning.csv
│
├── scripts/
│   ├── 01_build_dataset.py
│   ├── 02_run_experiments.py
│   └── 03_extra_analysis.py
│
├── src/
│   └── touristrec/
│       ├── config.py
│       ├── data_loading.py
│       ├── prepare.py
│       ├── synth.py
│       ├── splits.py
│       ├── models.py
│       ├── evaluation.py
│       ├── recommend.py
│       ├── pipeline.py
│       └── viz.py
│
├── tests/
│   ├── test_pipeline.py
│   └── make_sample_raw.py
│
├── .gitignore
├── requirements.txt
└── README.md
```

The original raw Foursquare data is excluded from GitHub because of its
size. The processed data and report assets needed by the deployed
dashboard are included.

------------------------------------------------------------------------

## 16. Reproducibility and Testing

Reproducibility is supported through the following practices:

-   A fixed random seed of 42 is used for the relevant sampling,
    synthetic data generation and experimental procedures.
-   Model tuning uses validation data rather than the final test set.
-   Final ranking results are calculated on held-out interactions.
-   The experiment scripts save result tables and figures so that the
    dashboard can display the outputs without rerunning model training.

The project includes automated tests. Run them using:

``` bash
python -m pytest -q tests
```

The tests use a small generated sample dataset for pipeline checks. This
sample data is used for software testing only and is not used to produce
the reported experimental results.

------------------------------------------------------------------------

## 17. Limitations and Future Work

### 17.1 Limitations

1.  **Historical data:** The Foursquare check-ins were collected between
    April 2012 and September 2013. They may not fully represent current
    travel behaviour.
2.  **Venue names:** The public dataset does not provide complete venue
    names, so some attractions are identified using category and
    geographical information.
3.  **Synthetic contextual fields:** Entry fees, budget preferences,
    visit hours and ratings are illustrative generated values, not
    verified real-world information.
4.  **User behaviour:** Not every Foursquare user is necessarily a
    tourist; some check-ins may represent ordinary local activity.
5.  **Geographical coverage:** The final filtered dataset represents 41
    countries from the original dataset's 77 countries.
6.  **Data sparsity:** The interaction matrix is approximately 99.80%
    sparse, which limits the amount of observed behaviour available for
    each user and attraction.
7.  **Offline evaluation:** The project evaluates historical held-out
    interactions and does not measure live user satisfaction or
    long-term engagement.

### 17.2 Future improvements

Potential improvements include:

-   Integrating verified attraction names and descriptions.
-   Replacing synthetic entry fees with reliable, current
    attraction-price sources.
-   Using real traveller ratings and reviews.
-   Incorporating more recent tourism datasets.
-   Adding seasonality and trip-context information.
-   Improving diversity-aware re-ranking and geographical fairness.
-   Supporting group travel recommendations.
-   Conducting user studies and online evaluation.

------------------------------------------------------------------------

## 18. References

Yang, D., Zhang, D., Chen, L., & Qu, B. (2015). *NationTelescope:
Monitoring and visualizing large-scale collective behavior in LBSNs.*
Journal of Network and Computer Applications, 55, 170--180.

Yang, D., Zhang, D., & Qu, B. (2016). *Participatory cultural mapping
based on collective behavior data in location-based social networks.*
ACM Transactions on Intelligent Systems and Technology.

**Dataset:** Foursquare Global-scale Check-in Dataset.\
https://sites.google.com/site/yangdingqi/home/foursquare-dataset

**Live application:**\
https://tourwise-tourist-recommender-8t5esh8xdmjc8sx4rnw3f9.streamlit.app/

**Source code:**\
https://github.com/halima-04/TourWise-Tourist-Recommender
