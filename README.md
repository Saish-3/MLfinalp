# Skin-Clinic Front-Desk Triage Screener

A machine-learning front-desk **triage screener** that flags the likely dermatology lesion group from **5 clinical intake features** (`erythema`, `scaling`, `itching`, `family_history`, `age`) so the patient is routed to the right specialist queue first.

> **Important Notice:** This application is a **triage aid only, not a diagnosis**. Five surface intake features cannot replace a full dermatological examination or skin biopsy. A qualified dermatologist must confirm every patient's condition.

---

## Project Deliverables

| File | Description |
| :--- | :--- |
| `skin_triage.ipynb` | End-to-end reproducible notebook (`SEED = 42`): data cleaning, synthetic cohort generation, ordinal encoding, EDA, `StratifiedGroupKFold` model comparison, error analysis, model export, and test-profile evaluation |
| `skin_triage_synthetic_600_seed42.csv` | 600-row stratified bootstrap synthetic dataset with jitter, text labels, `source_row`, and ~5% light intake messiness |
| `skin_triage_model.joblib` | Serialized `DecisionTreeClassifier(class_weight='balanced', max_depth=10, min_samples_leaf=5, random_state=42)` bundled with `class_names`, `feature_order`, and label mappings |
| `app.py` | Streamlit front-desk triage web application |
| `test_profiles.csv` | 8 verification profiles (6 real per-class medians + 2 deliberately ambiguous profiles) evaluated through `app.py`'s prediction function |
| `requirements.txt` | Pinned Python package versions |
| `README.md` | Setup, execution instructions, and data citation |

---

## How to Run

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Re-run the Notebook (Optional — Artifacts Already Built)
To regenerate `skin_triage_synthetic_600_seed42.csv`, `skin_triage_model.joblib`, and `test_profiles.csv` from `dermatology_database_1.csv`:
```bash
jupyter nbconvert --to notebook --execute --inplace skin_triage.ipynb
```
Or open `skin_triage.ipynb` in Jupyter / VS Code and run all cells sequentially.

### 3. Launch the Streamlit Triage App
```bash
streamlit run app.py
```
Then enter the 5 intake features in the browser UI and click **Screen patient** to view:
- Likely lesion group (first-route suggestion) and probability
- Second-most-likely lesion group
- Low-confidence routing warning (`< 0.50` top probability → route to a general dermatologist)
- Probability bar chart across all six lesion groups
- Persistent triage disclaimer (sidebar and every screening result)

---

## Data Source & Citation

- **UCI Machine Learning Repository — Dermatology Dataset**  
  Ilter, N., & Güvenir, H. A. (1998). *Dermatology* [Dataset]. UCI Machine Learning Repository. Licensed under **CC BY 4.0**.
- **Kaggle Distribution:** *"Dermatology Dataset (Multi-class classification)"* by `olcaybolat1` (`dermatology_database_1.csv`).
