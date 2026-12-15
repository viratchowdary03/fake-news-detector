# Fake News Detector — Web Interface

A web app that classifies a pasted news article as **REAL** or **FAKE** using
a TF-IDF + Logistic Regression model. Paste an article, watch it get scanned,
and get a verdict plus a short analysis report — no confidence percentage
shown, just the call and the reasoning behind it.

## Screenshots

### Home
![Home page](docs/screenshots/home.png)

### Verdict and analysis report
| REAL article | FAKE article |
|---|---|
| ![Real verdict](docs/screenshots/verdict-real.png) | ![Fake verdict](docs/screenshots/verdict-fake.png) |

### Model insights
![Model insights](docs/screenshots/model-insights.png)

### Themes
![case log](docs/screenshots/case log.png)

## Setup

This repository does **not** include the dataset or (by default) the trained
model, so you create them once on your machine. You need Python 3.9+.

### 1. Clone and install

```bash
git clone https://github.com/<virat chowdary>/fake-news-detector.git
cd fake-news-detector
python -m venv .venv
# Windows:      .venv\Scripts\activate
# macOS/Linux:  source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Download the dataset

Download the **Fake and Real News Dataset** from Kaggle (search for that
name) and place the two files in the `data/` folder:

```
data/Fake.csv
data/True.csv
```

The `data/` folder is git-ignored, so the CSVs are never uploaded to GitHub.

### 3. Train the model

From the project root:

```bash
python train_compare_models.py
```

This trains Logistic Regression (the model the app uses) plus Decision Tree,
Random Forest and Gradient Boosting for comparison, and writes
`vectorizer.jb`, `lr_model.jb` and `model_metrics.json` into `model/`. The
comparison models can take several minutes; the app itself only needs the
Logistic Regression files.

Prefer the notebook? Run `notebook/fake-news-detector-training.ipynb` from
inside the `notebook/` folder (`pip install notebook` first). Its last cell
saves `vectorizer.jb` and `lr_model.jb` to `model/`. Without
`model_metrics.json` the app still runs; the Model Insights panel just shows a
note instead of the confusion matrix.

### 4. Run

```bash
python app.py
```

Open **http://127.0.0.1:5000** in your browser.

If you start the app before training, it still opens but every scan returns a
"model is not available" message until the model files exist.

Optional settings (environment variables): `PORT` (default 5000), `HOST`
(default `127.0.0.1`, i.e. this computer only), and `FLASK_DEBUG=1` for Flask's
debug mode during development. Debug mode is **off** by default because it
must never be exposed to the internet.

## What the interface does

- **Exhibit A panel** — paste the article, or load one of the two sample
  texts (a wire-style report / a forwarded-chain-message style text) to
  try it instantly. Live word count as you type.
- **Scanner panel** — pressing *Scan Article* sends the text to
  `/api/predict`; a scanning sweep animates over a document mock-up while
  the request is in flight, and stops the instant a verdict comes back,
  followed by a stamped **REAL** or **FAKE** — no percentage shown.
- **Analysis report** — appears after the verdict: word/sentence counts,
  estimated read time, exclamation-mark and ALL-CAPS counts, an **article
  length** badge (Short / Medium / Long), the words that pushed the model
  toward *fabricated* vs. *factual* (computed from each word's TF-IDF
  weight × its logistic-regression coefficient), and the submitted text
  with those words highlighted inline. You can copy the report, print it,
  or download it as a `.txt` file.
- **Model insights** — a confusion matrix for the deployed model and an
  accuracy/precision/recall/F1 comparison against a few other candidate
  models (Decision Tree, Random Forest, Gradient Boosting). This is
  whole-model test-set performance, computed once — not a per-article
  confidence score, so it's shown as plain percentages without
  contradicting the "just REAL or FAKE, no percentage" rule for individual
  verdicts. Populated by running `train_compare_models.py` (see Setup); if
  you skip that step, this panel just says so instead of breaking.
- **Case log** — a history of your most recent scans (stored only in your
  own browser via `localStorage`), with a one-click clear.
- **Theme switcher** — four palettes (Night Desk, Newsroom, Wire Room,
  Redacted) toggled from the dots in the header; your choice is
  remembered on reload.
- **Print** — the *Print report* button opens the browser's print dialog
  with a stripped-down, print-only stylesheet so only the report itself
  (not the input box, scanner, or case log) ends up on the page/PDF.

## Project structure

```
fake-news-detector/
├── app.py                  # Flask backend: loads the model, /api/predict
├── train_compare_models.py # trains the model + confusion matrix + comparison
├── requirements.txt
├── LICENSE
├── data/                   # put Fake.csv and True.csv here (git-ignored)
├── notebook/
│   └── fake-news-detector-training.ipynb   # exploratory training notebook
├── model/                  # vectorizer.jb, lr_model.jb, model_metrics.json
├── docs/screenshots/       # interface screenshots used in this README
├── templates/
│   └── index.html
└── static/
    ├── css/style.css
    └── js/script.js
```

## API

```bash
curl -X POST http://127.0.0.1:5000/api/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "Paste at least 40 characters of article text here ..."}'
```

Returns `verdict`, `signalWords`, `stats` and `scannedAt`. Text must be
between 40 and 50,000 characters. Also available: `GET /api/health` and
`GET /api/model-info`.

## Limitations

- This is a student/portfolio project, **not** a fact-checking authority. It
  does not check whether claims are true; it recognises writing patterns from
  its training data.
- The dataset has a known quirk: most real articles start with a publisher tag
  such as "(Reuters) -", which the model can pick up as a shortcut. The very
  high test accuracy (about 98-99%) therefore overstates how well it works on
  other news sources, and it is unreliable outside US political news from
  2016-2017.
- `clean_text()` appears in `app.py`, `train_compare_models.py` and the
  notebook, and all three must stay identical, or predictions will be
  inconsistent with what the model was trained on.
- The built-in Flask server is meant for local use. To host it publicly you
  would need a production server (for example gunicorn), the trained model
  files in the repo, and debug mode left off.

## License

MIT — see [LICENSE](LICENSE).
