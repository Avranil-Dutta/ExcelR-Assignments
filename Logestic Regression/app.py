import streamlit as st
import pandas as pd
import joblib
from pathlib import Path
import numpy as np

st.set_page_config(page_title='Diabetes Logistic Regression', layout='centered')
st.title('🩺 Diabetes Logistic Regression Model')

p = Path('diabetes.csv')
if p.exists():
    df = pd.read_csv(p)
    X_cols = df.columns[:-1].tolist()
else:
    st.error('❌ diabetes.csv not found in the current directory.')
    st.stop()


try:
    model = joblib.load('model.joblib')
except FileNotFoundError:
    st.error('❌ model.joblib not found in the current directory.')
    st.stop()

st.sidebar.header('Input Features')
inputs = {}
for c in X_cols:
    val = st.sidebar.number_input(c, value=float(df[c].median()))
    inputs[c] = val


input_df = pd.DataFrame([inputs])

st.write('### Input Data')
st.dataframe(input_df)

# ------------------------
# Make Prediction
# ------------------------
try:
    proba = model.predict_proba(input_df)[:, 1][0]
    pred = model.predict(input_df)[0]

# Convert probability to percentage
    proba_percent = proba * 100

# Display metrics
    st.metric('Predicted Probability of Diabetes', f"{proba_percent:.2f}%")
    st.write('Predicted Class:', 'Positive (1)' if pred == 1 else 'Negative (0)')

except Exception as e:
    st.error(f"⚠️ Prediction failed: {e}")


if st.button('Show Feature Coefficients'):
    try:
        pre = model.named_steps['pre']
        clf = model.named_steps['clf']

        # ✅ Get all transformed feature names safely
        try:
            feat_names = pre.get_feature_names_out()
        except AttributeError:
            feat_names = pre.get_feature_names()

        coefs = clf.coef_[0]
        odds = np.exp(coefs)

        if len(feat_names) != len(coefs):
            st.warning(f"⚠️ Feature name count ({len(feat_names)}) "
                       f"≠ coefficient count ({len(coefs)}).")
        else:
            coef_df = pd.DataFrame({
                'Feature': feat_names,
                'Coefficient': coefs,
                'Odds Ratio': odds
            }).sort_values('Odds Ratio', ascending=False)

            st.write('### Feature Coefficients & Odds Ratios')
            st.dataframe(coef_df)

    except Exception as e:
        st.error(f"⚠️ Unable to show coefficients: {e}")
