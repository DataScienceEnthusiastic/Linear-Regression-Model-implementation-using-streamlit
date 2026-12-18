# Car Price Predictor — Linear Regression with Streamlit

[![Python](https://img.shields.io/badge/Python-3.x-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

An early machine-learning learning project (January 2025): an end-to-end regression workflow that predicts a used car's selling price from its attributes, served through a small Streamlit app. It is kept public as a record of where my ML work started — data cleaning, categorical encoding, train/test evaluation, model persistence, and deployment in one small, complete loop.

![Car Price Predictor app screenshot](https://github.com/user-attachments/assets/e7aa5929-fb4f-48b5-b681-a4e8203bf2fe)

## What it does

- **Dataset:** `Cardetails.csv` — 8,128 used-car listings with brand/model name, year, kilometres driven, fuel, seller type, transmission, owner type, mileage, engine size, max power, torque, and seats; the target is `selling_price`.
- **Notebook:** [`Linear Regression.ipynb`](Linear%20Regression.ipynb) walks through the full pipeline — dropping incomplete rows (6,718 listings remain), parsing numeric values out of text fields such as `23.4 kmpl`, `1248 CC`, and `74 bhp`, label-encoding the categorical fields, an 80/20 train/test split, and fitting a scikit-learn `LinearRegression` model.
- **App:** `app.py` loads the trained model from `model.pkl` and lets you pick the brand, year, kilometres driven, fuel, seller type, transmission, owner type, mileage, engine size, max power, and seats, then predicts a price.

## Notebook-reported results

These are the metrics recorded in the notebook's evaluation cell for its single 80/20 split — reported as-is, not re-measured:

| Metric | Notebook-reported value |
|---|---:|
| R-squared (R²) | 0.604 |
| Mean Absolute Error (MAE) | ₹173,734 |
| Root Mean Squared Error (RMSE) | ₹276,344 |

An R² of about 0.60 is a reasonable baseline for a plain linear model on this data, and also a clear illustration of its limits: price depends non-linearly on age, brand, and condition, none of which a single linear model captures well.

## Run it locally

```bash
git clone https://github.com/DataScienceEnthusiastic/Linear-Regression-Model-implementation-using-streamlit.git
cd Linear-Regression-Model-implementation-using-streamlit
pip install -r requirements.txt
streamlit run app.py
```

Then open the local URL Streamlit prints (by default http://localhost:8501).

## Project structure

```text
.
├── app.py                  # Streamlit prediction app
├── Linear Regression.ipynb # EDA, preprocessing, training, evaluation
├── Cardetails.csv          # Used-car listings dataset
├── model.pkl               # Trained LinearRegression model (pickle)
└── requirements.txt
```

## Limitations & what I would do differently now

- **Encoding:** categorical fields are label-encoded with arbitrary integer codes, which imposes a false ordering; one-hot encoding or target encoding would be more sound.
- **Evaluation:** a single train/test split with no cross-validation and no baseline comparison (e.g. median-price predictor) — the metrics above should be read as indicative.
- **Model choice:** no regularisation, feature engineering (such as car age instead of raw year), or non-linear model (random forest / gradient boosting) was tried.
- **Serving:** the model is a raw pickle tied to the scikit-learn version that created it, and inputs are not validated against the training distribution.

For my later, evaluation-first work, see [Knowledge Radar](https://github.com/DataScienceEnthusiastic/Knowledge_radar) and [Vireo Support](https://github.com/DataScienceEnthusiastic/vireo_support_public).

## License

This project is licensed under the [MIT License](LICENSE).

## Author

**Uday Vijay Diware** — [GitHub](https://github.com/DataScienceEnthusiastic) · [LinkedIn](https://www.linkedin.com/in/uday-diware) · udaydiware@gmail.com
