# StreetSense

StreetSense reads a citizen's free-text complaint about a local problem ("garbage has not been
collected for days", "the street light near my house has been off for two weeks") and suggests the
category it belongs to, with a confidence score, the two other categories the model considered, and
the closest complaints already in the training data. It is meant to help a person at a complaint desk
sort reports faster and spot duplicates. It does not make the final decision.

Live app: **https://27xspzlggxqsdkvrnisuwd.streamlit.app**

Machine Learning course project, Mansoura University, team of three.

## What it does

- Takes one complaint typed in English.
- Predicts its category with a TF-IDF + Logistic Regression model trained on 15,026 real civic complaints.
- Shows the confidence, a top-3 chart, and five similar past complaints.
- Warns when the model is not sure, so the complaint can be checked by hand.

The model covers 19 categories, for example `Roads and Footpaths`, `Garbage and Unsanitary
Practices`, `Streetlights`, `Water Supply`, `Traffic and Road Safety`, `Animal Husbandry`.

## Demo

Empty state, before anything is typed:

![StreetSense empty state](screen-1-input.png)

After pressing the "Garbage" example button and then "Suggest category":

![StreetSense result](screen-2-result.png)

Both screenshots were captured from a local run of this repository's `app.py` on `clean_split.csv`.

The complaint in the second screenshot is classified as `Garbage and Unsanitary Practices` with 85%
confidence. The top-3 chart shows the runner-up categories (`Roads and Footpaths`, `Yellow Spot`),
and the table below lists the five training complaints with the most words in common with the input.

The app is a single centred column, so the two screenshots are cropped to that column. The category
name is shortened by the app itself in the big metric and on the chart axis, which is why it reads
"Garbage and Unsani...".

## Repository contents

| File | What it is |
|:--|:--|
| `app.py` | The whole Streamlit app: model loading, input checks, prediction, similar-complaint search, and the page layout. About 190 lines. |
| `requirements.txt` | The four packages the app needs: `streamlit`, `scikit-learn`, `pandas`, `joblib`. |
| `clean_split.csv` | The cleaned dataset: 15,026 complaints, columns `text`, `category`, `split`. 4.4 MB. The app needs this file. |
| `screen-1-input.png`, `screen-2-result.png` | The two screenshots used above. |

## Install and run

### What you need

- Python 3.10 or newer. Check with `python --version` (on some machines the command is `python3`).
- Git, or the green "Code" button on GitHub to download the repository as a ZIP.
- About 300 MB of free disk space for the Python packages.

### Steps

The commands are the same on Windows and macOS.

```bash
git clone https://github.com/REHAM-maker/StreetSense2.git
cd StreetSense2
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Streamlit prints a local address, usually `http://localhost:8501`, and opens it in your browser.
If it does not open, paste that address into the browser yourself. Stop the app with `Ctrl+C` in the
terminal.

A virtual environment is optional but keeps these packages away from the rest of your Python:

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS or Linux:
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

### What the app expects in the folder

- `clean_split.csv` is required. It is in the repository, so a fresh clone already has it. Without it
  the app stops and shows an error asking for the file.
- `model.pkl` is optional. If it is there, the app loads it and starts in a second. If it is not
  there, the app trains the same model from `clean_split.csv` on the first page load, which takes up
  to a minute, and then saves `model.pkl` next to `app.py` so later starts are fast. The folder must
  be writable for that save. Delete `model.pkl` at any time to force a retrain.

## Architecture

```
 I Change My City complaints log, 2019-2022 (Bengaluru)
 16,071 rows, 18 columns
        |
        |  notebook: keep title, description, category
        |            lower-case and join title + description into one "text" column
        |            drop rows with no category, drop 616 duplicate texts
        |            drop complaints under 4 words and test entries starting with "checking"
        |            category field has 44 distinct values (43 named categories plus a blank),
        |            merged down to 19
        v
 clean_split.csv  15,026 rows   columns: text, category, split
                  12,020 train / 3,006 test, stratified 80/20
        |
        |  app.py: load_train_data() keeps only split == "train"
        v
 TF-IDF vectoriser                 word 1-2 grams, min_df=2, 50,000 features
        |
        v
 Logistic Regression               C=5, class_weight="balanced"
        |
        +--> predict_proba  ->  top3()      three most likely categories and their probabilities
        |
        +--> the same TF-IDF vectors  ->  NearestNeighbors(cosine)  ->  similar()
        |
        v
 Streamlit page  (app.py)
 text box -> check_input() -> top3() -> metrics, warning, bar chart -> similar() -> table
```

Where each piece lives:

- `app.py` is the only code file. The model settings are in `build_pipeline()`, the data and model
  loading in `load_train_data()`, `load_model()` and `load_neighbors()`, the prediction in `top3()`,
  the duplicate search in `similar()`, and the page itself in the last section of the file, under the
  `# UI` comment.
- `clean_split.csv` holds the data the app reads at start-up. The raw log and the cleaning code are
  not in this repository; they live in the notebook (see "How it was built").
- `requirements.txt` pins nothing, so `pip install` takes the current versions of the four packages.

## User guide

The page has six parts, top to bottom.

| # | Element | What it does |
|:--|:--|:--|
| 1 | Complaint box | Where the complaint is typed or pasted, in English. The box is cleared only when you reload the page. |
| 2 | Three example buttons: `Streetlight`, `Garbage`, `Pothole` | Fill the complaint box with a ready-made example. Useful for a quick demo. |
| 3 | `Suggest category` button | Runs the model on whatever is in the box. This is the only button that produces a prediction. |
| 4 | Result panel | The suggested category and the confidence, side by side. Below them, a coloured message: green when the model is fairly confident, blue when it is not (see below). |
| 5 | Top 3 options chart | A horizontal bar chart with the three most likely categories and their probabilities. The three bars are probabilities over all 19 categories, so they do not add up to 1. |
| 6 | Similar past complaints table | The five training complaints closest to the input, with their true category and a similarity score from 0 to 1. Useful to spot the same problem reported before. |

There is also an "About & limitations" expander at the bottom of the page, which repeats the main
caveats in the app itself.

**Input rules.** The app checks the text before predicting. It asks for English (it rejects text with
no Latin letters, such as Arabic), it asks for at least 4 words, and it asks for something in the box
first. Each of those three cases shows a short message instead of a prediction.

**What the confidence warning means.** The app compares the top probability with a fixed threshold of
0.40.

- Below 0.40, it shows a blue message saying the model is not very sure and asks the user to check the
  other options or add detail. Treat these as "a person should choose".
- At or above 0.40, it shows a green message saying the model is fairly confident, and still asks a
  person to confirm the final decision.

The threshold is a product choice, not a measured guarantee: the probabilities have not been
calibrated, so "85% confident" does not mean the model is right 85% of the time. The threshold is set
in one line at the top of `app.py` (`LOW_CONFIDENCE = 0.40`).

## API documentation

**There is no public API.** StreetSense is a Streamlit app: it has no HTTP endpoints, no JSON API, no
client library and no authentication. The only interface is the web page. Nothing here should be
called from another program over the network.

What the app does expose is a small set of internal Python functions in `app.py`. They are documented
below because they are the parts worth reading or reusing if the model is ever wrapped in a service.

| Function | Input | Output | Notes |
|:--|:--|:--|:--|
| `load_train_data()` | none | `pandas.DataFrame` with columns `text`, `category`, or `None` | Reads `clean_split.csv`, keeps `split == "train"` rows, drops empty rows. Cached, so the file is read once per server process. |
| `load_model()` | none | a fitted `sklearn.pipeline.Pipeline`, or `None` | Loads `model.pkl` if present, otherwise trains `build_pipeline()` on the training rows and saves `model.pkl`. Cached, so it loads or trains once per server process. |
| `load_neighbors(model)` | `model`: the fitted pipeline | `(NearestNeighbors, DataFrame)` or `(None, None)` | Builds a cosine nearest-neighbour index over the TF-IDF vectors of the training complaints. Cached, so it is built once per server process. |
| `check_input(text)` | `text`: `str`, the raw complaint | `(ok: bool, message: str)` | Validation. Fails on empty text, on text with no Latin letters, and on fewer than 4 words. `message` is the user-facing explanation and is empty when `ok` is `True`. |
| `top3(model, text)` | `model`: fitted pipeline; `text`: `str` | `list` of three `(category: str, probability: float)` tuples, highest first | Lower-cases and strips the text, calls `predict_proba`, returns the three best categories. |
| `similar(model, text, n=5)` | `model`: fitted pipeline; `text`: `str`; `n`: number of neighbours | `DataFrame` with columns `Similar complaint`, `Category`, `Similarity`, or `None` | Cosine similarity over TF-IDF vectors. Returns `None` when `clean_split.csv` is missing. |

Two helpers sit under them: `build_pipeline()` returns the unfitted TF-IDF + Logistic Regression
pipeline with the settings used in the notebook, and `clean(text)` lower-cases and strips a string.
`set_example(text)` is a Streamlit callback that writes an example into the complaint box.

To use the model without the page:

```python
# run from the repository folder
from app import load_model, top3, similar

model = load_model()
text = "There is a big pothole in the middle of the main road"
print(top3(model, text))
print(similar(model, text))
```

Importing `app.py` also runs the page code at the bottom of the file. Outside a running Streamlit
server those calls do nothing except print a few warnings, so the import works, but the tidy way to
reuse the model is to copy the six functions into a small script of your own.

## Results

All numbers are on the same held-out test set: 3,006 complaints, never seen during training, from a
single stratified 80/20 split.

| Model | Macro F1 | Accuracy |
|:--|--:|--:|
| Majority-class baseline (always predicts the most common category) | 0.026 | 0.34 |
| Decision Tree | 0.49 | 0.69 |
| Random Forest, 100 trees, balanced | 0.61 | 0.79 |
| K-Nearest Neighbours, k=9, cosine | 0.62 | 0.81 |
| Multinomial Naive Bayes, alpha=0.005 | 0.62 | 0.81 |
| **Logistic Regression, C=5, balanced (the model in the app)** | **0.68** | **0.82** |

Top-3 accuracy for the Logistic Regression model: **0.95**. The correct category is among the model's
three suggestions 95% of the time, which is the number that matters for the interface, because the app
always shows three options.

Two things worth reading in that table. The baseline shows why macro F1 and not accuracy is the
headline: always guessing the most common category already gets 34% accuracy, but scores 0.026 macro
F1 because it never finds the other 18 categories. And the gap between the app's model (0.68) and
K-Nearest Neighbours (0.62) is small in absolute terms, so most of the work is being done by the text
representation rather than by the classifier.

## Limitations

- **English only.** The app rejects text without Latin letters, and the model has never seen an Arabic
  complaint. The training text is English.
- **Bengaluru data.** The complaints come from one Indian city's log. They do not represent Egyptian
  wording, departments or category names.
- **Bag of words.** TF-IDF matches words and word pairs, not meaning. "The street is dark" and "the
  lamp is out" look unrelated to the model.
- **19 grouped categories.** The source log has 44 distinct values in its category field (43 named
  categories plus a blank); merging them into 19 was the team's own judgement, and a real department's
  list would not match it.
- **Macro F1 0.68 hides weak categories.** For the app's model, `Storm Water Drains` scores 0.26 F1,
  `Mobility - Roads, Public transport` 0.34 and `Crime and Safety` 0.36, against 0.86 for `Roads and
  Footpaths` and 0.89 for `Garbage and Unsanitary Practices`. Read the per-category numbers in the
  notebook, not only the average.
- **The confidence is not calibrated.** No reliability check was done, so a probability of 0.85 is not
  a claim about the error rate. The 0.40 warning threshold was chosen by hand.
- **Similar complaints share words, not meaning.** The search is cosine similarity over TF-IDF
  vectors, and it only searches the training rows in `clean_split.csv`.
- **One split.** All the numbers above come from one 80/20 split with a fixed random seed. A different
  split would move them.
- **Not production software.** No accounts, no database, no logging, no audit trail, no rate limits,
  no tests, no service level. It is a course demo.
- **Privacy.** Real complaints carry names and phone numbers. The training file in this repository is
  text and category only, but nothing here has had a data-protection review.

## How it was built

The data cleaning, the category merging, the train/test split, every model in the table and every
score above come from one Google Colab notebook, `StreetSense_full.ipynb`. The notebook is the
working file for the project and is not part of this repository. Its steps, in order:

1. Load the raw log and look at the columns.
2. Build one `text` column from title and description, drop rows without a category, drop duplicate
   texts.
3. Merge the 44 distinct values in the category field (43 named categories plus a blank) into 19,
   dropping `Others` and labels with fewer than 40 complaints.
4. Drop complaints under 4 words and test entries.
5. Stratified 80/20 split, saved to `clean_split.csv` with a `split` column.
6. TF-IDF, then Logistic Regression, tuned with 5-fold cross-validated macro F1 (C from 0.5 to 20).
7. The other models for comparison: Naive Bayes, Decision Tree, Random Forest, KNN with an elbow
   loop over k, and the majority baseline.
8. Top-3 accuracy, confusion matrix and per-category classification report.

The app in `app.py` repeats the notebook's final model settings, so the model it trains on first run
is the same one the notebook scored.

**Data source.** I Change My City complaints log, 2019-2022, Janaagraha (Bengaluru), published by
OpenCity at https://data.opencity.in/dataset/i-change-my-city-data. The cleaned file in this
repository contains complaint text and category labels only.

## Team

Machine Learning course, Mansoura University, 2026-2027. Three students.

- Reham Elwakil ([@REHAM-maker](https://github.com/REHAM-maker)), repository maintainer
