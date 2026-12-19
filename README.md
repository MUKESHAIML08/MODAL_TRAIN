# MODAL_TRAIN

## Student Placement Prediction Dashboard

A Streamlit dashboard for exploring student placement outcomes and estimating an
individual student's placement likelihood with a scikit-learn classification
pipeline.

## Dataset and existing project files

The app uses `student_placement_prediction_dataset_2026.csv`. It looks for the
file beside `app.py` first, then in the current user's `Downloads` folder. If
neither location contains it, place the CSV beside `app.py` and restart the app.

The local dataset may be kept in the user's Downloads folder; it is excluded
from this repository until its publication rights are confirmed.
`all_job_post.csv` describes job listings rather than individual student
outcomes, so it is not used as a model input. The project folder's saved
`random_forest.pkl`, `decision_tree.pkl`, and `linear_regression.pkl` files, as
well as their comparison and prediction CSVs, are used-car price regression
artifacts and cannot predict placement status. They are left unchanged.

The placement dataset has no matching fitted placement model or preprocessing
artifact in the project folder. On first run, the app therefore trains a
Random Forest pipeline from the student dataset and saves it separately as
`student_placement_model.joblib`. It evaluates the model on a stratified
80/20 holdout split. Numeric inputs are median-imputed, categorical inputs are
one-hot encoded, and the fitted pipeline is reused for every prediction. The
identifier (`student_id`) and salary outcome (`salary_package_lpa`) are excluded
from prediction inputs to avoid leakage. The performance page compares holdout
accuracy with a majority-class baseline and flags exploratory results.

## Setup

From the project directory, create/activate a virtual environment if desired,
then install dependencies:

```powershell
python -m pip install -r requirements.txt
```

## Run

```powershell
streamlit run app.py
```

The sidebar provides Overview, Student Placement Prediction, Student Analytics,
Model Performance, and Insights pages. The prediction form is generated from
the dataset's eligible columns and keeps the original feature order.
