import streamlit as st
import pandas as pd
import joblib
import numpy as np
import os

st.set_page_config(page_title='CKD Early Detection', layout='centered')

st.title('AI-Based Early Detection of Chronic Kidney Disease')
st.markdown('Enter patient data or upload a CSV (must include columns used during training).')

model_path = 'model.joblib'

# Load model if exists
model_bundle = None
if os.path.exists(model_path):
    model_bundle = joblib.load(model_path)

# -----------------------------------------------------------------
# CSV Upload Section
# -----------------------------------------------------------------
uploaded_file = st.file_uploader('Upload CSV for batch prediction', type=['csv'])
if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    st.write('Preview of uploaded data:')
    st.dataframe(df.head())
    if st.button('Run batch prediction'):
        if model_bundle is None:
            st.error('No trained model found. Please train the model by running train_model.py first.')
        else:
            model = model_bundle['model']
            encoders = model_bundle.get('encoders', {})
            features = model_bundle.get('feature_columns', list(df.columns))

            # Apply label encoders if available
            for c, le in encoders.items():
                if c in df.columns:
                    try:
                        df[c] = le.transform(df[c].astype(str))
                    except Exception:
                        df[c] = df[c].apply(lambda x: le.classes_[0])

            # Convert yes/no manually to numeric
            yes_no_map = {'yes': 1, 'no': 0}
            for col in ['hypertension', 'diabetes mellitus', 'coronary_artery_disease']:
                if col in df.columns:
                    df[col] = df[col].map(yes_no_map).fillna(df[col])

            # Ensure numeric columns
            for col in ['age', 'blood_urea', 'serum_creatinine', 'hemoglobin']:
                if col in df.columns:
                    df[col] = pd.to_numeric(df[col], errors='coerce').fillna(df[col].median())

            X = df.reindex(columns=features, fill_value=0)
            preds = model.predict(X)

            # ✅ Safe probability handling
            probs = None
            if hasattr(model, 'predict_proba'):
                try:
                    probs_array = model.predict_proba(X)
                    if probs_array.shape[1] > 1:
                        probs = probs_array[:, 1]
                    else:
                        probs = probs_array[:, 0]
                except Exception:
                    probs = None

            df['ckd_pred'] = preds
            if probs is not None:
                df['ckd_prob'] = probs
            st.write('Prediction Results:')
            st.dataframe(df.head())

# -----------------------------------------------------------------
# SINGLE PATIENT PREDICTION FORM
# -----------------------------------------------------------------
st.header('Single-patient prediction (manual input)')
with st.form('single_input'):
    age = st.number_input('Age', min_value=1, max_value=120, value=45)
    blood_urea = st.number_input('Blood urea', value=30.0)
    serum_creatinine = st.number_input('Serum creatinine', value=1.0)
    hemoglobin = st.number_input('Hemoglobin', value=13.5)
    specific_gravity = st.selectbox('Specific gravity', options=['1.010', '1.015', '1.020', '1.025', '1.030'])
    albumin = st.selectbox('Albumin (0-5)', options=['0', '1', '2', '3', '4', '5'])
    pus_cell = st.selectbox('Pus cell', options=['normal', 'abnormal'])
    red_blood_cells = st.selectbox('Red blood cells', options=['normal', 'abnormal'])
    hypertension = st.selectbox('Hypertension', options=['no', 'yes'])
    diabetes_mellitus = st.selectbox('Diabetes Mellitus', options=['no', 'yes'])
    coronary_artery_disease = st.selectbox('Coronary artery disease', options=['no', 'yes'])
    appetite = st.selectbox('Appetite', options=['good', 'poor'])
    submitted = st.form_submit_button('Predict')

if submitted:
    if model_bundle is None:
        st.error('Model not found. Train model using train_model.py and ensure model.joblib is in the same folder.')
    else:
        model = model_bundle['model']
        encoders = model_bundle.get('encoders', {})
        feature_columns = model_bundle.get('feature_columns', [])

        # Build dataframe consistent with training features
        row = {
            'age': age,
            'blood_urea': blood_urea,
            'serum_creatinine': serum_creatinine,
            'hemoglobin': hemoglobin,
            'specific_gravity': specific_gravity,
            'albumin': albumin,
            'pus_cell': pus_cell,
            'red_blood_cells': red_blood_cells,
            'hypertension': hypertension,
            'diabetes mellitus': diabetes_mellitus,
            'coronary_artery_disease': coronary_artery_disease,
            'appetite': appetite
        }

        df_row = pd.DataFrame([row])

        # 1️⃣ Apply encoders if present
        for c, le in encoders.items():
            if c in df_row.columns:
                try:
                    df_row[c] = le.transform(df_row[c].astype(str))
                except Exception:
                    df_row[c] = df_row[c].apply(lambda x: le.classes_[0])

        # 2️⃣ Convert categorical yes/no to numeric
        yes_no_map = {'yes': 1, 'no': 0}
        for col in ['hypertension', 'diabetes mellitus', 'coronary_artery_disease']:
            if col in df_row.columns:
                df_row[col] = df_row[col].map(yes_no_map).fillna(df_row[col])

        # 3️⃣ Convert remaining string columns to numeric codes
        for col in df_row.columns:
            if df_row[col].dtype == object:
                df_row[col] = pd.factorize(df_row[col])[0]

        # 4️⃣ Ensure numeric columns
        for col in ['age', 'blood_urea', 'serum_creatinine', 'hemoglobin']:
            if col in df_row.columns:
                df_row[col] = pd.to_numeric(df_row[col], errors='coerce').fillna(df_row[col].median())

        # 5️⃣ Match model's expected columns
        X = df_row.reindex(columns=feature_columns, fill_value=0)

        # 6️⃣ Predict
        pred = model.predict(X)[0]

        # ✅ Safe probability handling
        prob = None
        if hasattr(model, 'predict_proba'):
            try:
                probs = model.predict_proba(X)
                if probs.shape[1] > 1:
                    prob = probs[0][1]
                else:
                    prob = probs[0][0]
            except Exception:
                prob = None

        st.subheader('Result')
        st.write('Prediction:', '✅ CKD Detected' if pred == 1 else '🟢 No CKD Detected')
        if prob is not None:
            st.write(f'**Probability of CKD:** {prob:.2f}')
        else:
            st.write("⚠️ Probability could not be computed (model trained on one class).")

        # 7️⃣ Feature Importance (optional)
        if hasattr(model, 'feature_importances_'):
            importances = model.feature_importances_
            imp_df = pd.DataFrame({
                'Feature': feature_columns,
                'Importance': importances
            }).sort_values('Importance', ascending=False)
            st.write('Top feature importances:')
            st.table(imp_df.head(8))
