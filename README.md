# Barangay Flood Risk Classifier

[Live App: https://.streamlit.app](https://barangay-flood-risk-classifier.streamlit.app/)

A Streamlit app that estimates the flood risk level of a barangay, Low, Moderate, High or Severe, from 11 inputs such as rainfall, elevation and drainage. Built for the CS 105 Practical Machine Learning final project, BSCS 4A, ISAT U.

**For educational use only.** The model was trained on a synthetic dataset provided by the instructor. Its predictions must not be used for real disaster, evacuation or planning decisions.

## What the app does
- **Three pages** linked from a navy header bar: Predict, Batch prediction and About the model. The form and results are grouped into numbered cards.
- **Predict page:** the form is on the left and the result on the right. Every field has help text and the typical value of a training barangay, and there are example buttons. It shows the predicted risk level in plain language, the chance of each level, and the inputs that pushed the prediction the most. Predictions made in the session are listed and can be downloaded. The list lives only in the browser tab and nothing is stored on a server.
- **Batch prediction page:** upload a CSV of many barangays, see which rows have problems and why, view a summary chart and download the results. A template CSV is provided.
- **About the Model page:** test performance, charts of recall by level, the confusion matrix and feature importance, plus the algorithm, dataset and limitations.
- **Accessibility:** colour-blind safe colours based on the Okabe-Ito palette, and every risk level is also shown as text, never by colour alone.
- **Light and dark mode:** the app follows the device setting. Viewers can switch from the menu at the top right, under Settings.

## Files
| File | Purpose |
|---|---|
| `app/app.py` | The Streamlit app |
| `app/flood_model.joblib` | The saved scikit-learn pipeline: preprocessing, feature selection step and Random Forest |
| `app/model_info.json` | Test metrics, confusion matrix, feature importance, the 0.40 decision threshold, typical values for explanations and training ranges |
| `requirements.txt` | Package versions. They match the versions used to save the model |
| `.streamlit/config.toml` | Light and dark theme colours, hiding of error details and of developer buttons |
| `data/S3_barangay_flood_risk.csv` | Synthetic dataset provided by the instructor |
| `notebook/flood_risk_model.ipynb` | Training, evaluation, and model export notebook (Step 5.7) |

The header and card styling is plain CSS at the top of `app/app.py`. It targets containers by their key, so if a future Streamlit version changes, the app keeps working and only loses those looks.

The model is produced by the notebook `notebook/flood_risk_model.ipynb`, Step 5.7.

## Run it on your computer
1. Install Python 3.14 or 3.12.
2. From the project folder, install the packages:
   ```
   pip install -r requirements.txt
   ```
3. Start the app:
   ```
   streamlit run app/app.py
   ```
4. Your browser opens at http://localhost:8501.

## Deploy on Streamlit Community Cloud
1. Push the project to a public GitHub repository.
2. At share.streamlit.io, choose **Create app** and select the repository.
3. Set the main file path to `app/app.py`.
4. Open **Advanced settings** and choose Python **3.14**, the version the model was saved with. If the build fails on 3.14, choose 3.12 instead.
5. Click **Deploy**. The first build takes a few minutes.

`scikit-learn` must stay at version 1.9.0. A model saved with one version of scikit-learn may fail to load under another.
