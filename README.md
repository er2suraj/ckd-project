
# AI-Based Early Detection of Chronic Kidney Disease (CKD)

**Project:** AI-Based Early Detection of Chronic Kidney Disease using Machine Learning  
**Stack:** Python, scikit-learn, pandas, Streamlit, joblib

## What is included
- `data/sample_ckd.csv` : small sample of the dataset for quick testing.
- `download_data.py` : helper script to download UCI CKD dataset (if available) or use your own CSV.
- `train_model.py` : script to preprocess, train a RandomForest model, and save `model.joblib`.
- `app.py` : Streamlit GUI for model inference (upload CSV or enter individual inputs).
- `requirements.txt` : Python packages to install.
- `notebooks/EDA_and_Training.ipynb` : (placeholder) notebook for exploratory analysis & training.
- `README.md` : this file.

## Quick setup (recommended)
1. Create and activate a virtual environment:
   ```bash
   python3 -m venv venv
   source venv/bin/activate    # on Windows: venv\Scripts\activate
   ```
2. Install requirements:
   ```bash
   pip install -r requirements.txt
   ```
3. If you have the UCI CKD dataset CSV, place it in `data/ckd.csv`.
   Or try the downloader (may fail if the upstream URL changed):
   ```bash
   python download_data.py
   ```
4. Train model (this will create `model.joblib` inside the project folder):
   ```bash
   python train_model.py --data data/ckd.csv
   ```
5. Run Streamlit GUI:
   ```bash
   streamlit run app.py
   ```

## Notes
- The provided `sample_ckd.csv` is a tiny synthetic example for UI testing. For reliable performance, download a full CKD dataset from UCI or Kaggle and use that.
- The training script includes basic preprocessing (missing value handling & label encoding). You can expand it in the notebook `notebooks/EDA_and_Training.ipynb`.
