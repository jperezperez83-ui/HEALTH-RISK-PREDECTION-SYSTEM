# Dengue Risk Prediction System (Caraga)

IS 108 final project. A Streamlit dashboard that shows 2016-2020 dengue cases in Caraga (Region XIII) and predicts whether next month is High or Low risk using a random forest.

## Run

    pip install -r requirements.txt
    streamlit run app.py

Demo login: `healthworker` / `demo123` (for demonstration only, not real security).

## Data

[Dengue Cases in the Philippines](https://www.kaggle.com/datasets/vincentgupo/dengue-cases-in-the-philippines) from Kaggle, credited to the Department of Health.

## Limitations

Results are regional and do not represent Bunawan or its barangays. There are no weather variables, and some death counts in the data are questionable.
