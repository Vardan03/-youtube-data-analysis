# YouTube Data Analysis: Midterm Project

Analysis of a YouTube channel or playlist in Python.
**Submission: 20 December 2026. Presentation: 21 December 2026 (5 minutes).**
Full task: `Midterm_Project_Minimum_Requirements_Updated.docx`.

## Setup (Windows, Python 3.11)

```powershell
py -3.11 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
copy .env.example .env
```

On macOS/Linux use `python3.11` and `.venv/bin/python`, and `cp` instead of `copy`.

Put a YouTube Data API v3 key in `.env`. Never commit that file.
The key is only needed to download data.

## Run

```powershell
.venv\Scripts\python -m src.fetch_data @channelhandle   # or a playlist URL
.venv\Scripts\python -m src.features
.venv\Scripts\python -m jupyterlab
```

Commit the CSV files in `data/` once, so that everyone works with the same data.

## Structure

| File | Task steps |
|---|---|
| `src/fetch_data.py` | 1-2: download through the API |
| `src/features.py` | 3-6: cleaning, sentiment, TF-IDF, merged dataset |
| `notebooks/00_data_and_text_analysis.ipynb` | Part 1: introduction, data collection, preprocessing, sentiment, TF-IDF (with interpretation) |
| `notebooks/01_exploration.ipynb` | 7: visualization |
| `notebooks/02_linear_regression.ipynb` | 8: linear regression |
| `notebooks/03_classification.ipynb` | 9-12: logistic regression, decision tree, confusion matrices, ROC-AUC |

## To do

- [x] Question: What makes a business pitch popular on YouTube? Evidence from Shark Tank
- [x] Playlist: https://www.youtube.com/playlist?list=PLd5Z1CCkFEeZfaEQvng1CyxxHoafMmaMC
- [x] Download and commit the data
- [ ] 01: charts and findings
- [ ] 02: linear regression and interpretation
- [ ] 03: classification and interpretation
- [ ] 03: random forest interpretation
- [ ] 5-minute presentation
- [ ] Email the project by 20 December

## Working together

Each person takes one notebook, works in their own branch, and opens a pull request.
Avoid editing the same notebook at once: notebook merge conflicts are hard to resolve.
