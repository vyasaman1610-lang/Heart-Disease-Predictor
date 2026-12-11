# CardioSense — Heart Disease Prediction App

CardioSense is a Streamlit dashboard that estimates the probability of the positive heart-disease class from common clinical indicators. The included model is a scikit-learn Logistic Regression classifier with StandardScaler preprocessing.

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

Keep `app.py`, `model.pkl`, `scaler.pkl`, and `columns.pkl` in the same directory.

## Deploy on Streamlit Community Cloud

1. Create a GitHub repository and upload all files in this folder.
2. Open [share.streamlit.io](https://share.streamlit.io/).
3. Select the repository, branch, and `app.py` as the main file.
4. Click **Deploy**.

The `requirements.txt` file tells Streamlit Cloud which packages to install.

## Retrain the model

Place a compatible CSV beside the script and run:

```bash
python train_model.py --data heart.csv
```

The training CSV should contain the standard Heart Failure Prediction dataset fields:
`Age, Sex, ChestPainType, RestingBP, Cholesterol, FastingBS, RestingECG, MaxHR, ExerciseAngina, Oldpeak, ST_Slope, HeartDisease`.

## Important note

This project is for education and preliminary screening only. It is not a medical diagnosis or a replacement for a qualified clinician. If someone has severe or sudden symptoms, seek emergency medical care immediately.
