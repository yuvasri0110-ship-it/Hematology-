# AI-Based Hematology CBC Analyzer

Educational PG MLS mini-project prototype. It accepts selected CBC values, displays illustrative reference-range flags, and predicts an anemia-pattern class using a Random Forest model trained on a **synthetic educational dataset**.

## Files
- `app.py` — Streamlit user interface
- `train_model.py` — trains and saves the model
- `cbc_educational_synthetic_dataset.csv` — synthetic teaching dataset
- `requirements.txt` — Python dependencies

## Run locally
1. Install Python 3.10 or later.
2. Open a terminal in this folder.
3. Install dependencies: `pip install -r requirements.txt`
4. Train model: `python train_model.py`
5. Start app: `streamlit run app.py`

The app can also train the model automatically on first launch if the CSV is present.

## Deploy
Push all files to a GitHub repository. In Streamlit Community Cloud, create a new app, select this repository, branch `main`, and main file `app.py`.

## Important limitations
The supplied dataset is artificial and created for software demonstration. It is not real patient data, not representative of a clinical population, and not suitable for clinical validation or patient care. Model scores are not diagnostic probabilities. Reference intervals in the app are illustrative only; use validated local laboratory ranges in any real educational comparison. Do not upload identifiable patient information.
