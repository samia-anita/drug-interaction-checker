import streamlit as st
import joblib
import pandas as pd

# Load model and encoders
model = joblib.load('drug_model.pkl')
le1 = joblib.load('le1.pkl')
le2 = joblib.load('le2.pkl')

# Load original data for description lookup
@st.cache_data
def load_data():
    return pd.read_csv('data/db_drug_interactions.csv')

df = load_data()

# Get sorted list of all unique drug names
# Normalize all drug names to title case
all_drugs = sorted(set(
    df['Drug 1'].str.title().unique()) | set(df['Drug 2'].str.title().unique()
))

# Page config
st.set_page_config(page_title="Drug Interaction Checker", page_icon="💊")

# Custom styling
st.markdown("""
    <style>
    .main {
        max-width: 800px;
    }
    .stTextInput input {
        font-size: 16px;
        padding: 10px;
    }
    .stButton button {
        width: 100%;
        background-color: #FF4B4B;
        color: white;
        font-size: 18px;
        padding: 10px;
        border-radius: 8px;
        border: none;
    }
    .stButton button:hover {
        background-color: #ff1f1f;
    }
    </style>
""", unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.header("ℹ️ About")
    st.write("This tool uses a Random Forest machine learning model trained on 191,541 real drug interaction records.")
    st.write("**Accuracy:** 81.69%")
    st.markdown("---")
    st.write("**How to use:**")
    st.write("1. Enter two drug names exactly as they appear in medical records")
    st.write("2. Click Check Interaction")
    st.write("3. Review the result and description")
    st.markdown("---")
    st.caption("Built with Scikit-learn + Streamlit")

# Title
st.title("💊 Drug Interaction Checker")
st.write("Enter two drug names to check if their combination is potentially dangerous.")

# Input fields
drug1 = st.selectbox("Select first drug:", [""] + all_drugs)
drug2 = st.selectbox("Select second drug:", [""] + all_drugs)

# Check button
if st.button("Check Interaction"):
    if not drug1 or not drug2:
        st.warning("Please enter both drug names.")
    else:
        try:
            # Encode the drug names
            drug1_encoded = le1.transform([drug1])[0]
            drug2_encoded = le2.transform([drug2])[0]

            # Make prediction
            prediction = model.predict([[drug1_encoded, drug2_encoded]])[0]
            confidence = model.predict_proba([[drug1_encoded, drug2_encoded]])[0][prediction] * 100

            # Look up description from dataframe
            match = df[
                (df['Drug 1'].str.title() == drug1.title()) &
                (df['Drug 2'].str.title() == drug2.title())
            ]

            # Display result
            if prediction == 1:
                st.error(f"⚠️ WARNING: This combination may cause dangerous interactions. Consult a doctor or pharmacist immediately.")
                st.metric("Model Confidence", f"{confidence:.1f}%")
            else:
                st.success(f"✅ No severe interactions found for this combination.")
                st.metric("Model Confidence", f"{confidence:.1f}%")

            # Show description if found
            if not match.empty:
                st.info(f"📋 **Interaction detail:** {match.iloc[0]['Interaction Description']}")
            else:
                st.caption("No detailed description available for this combination.")

        except ValueError:
            st.error("❌ One or both drug names not recognised. Please check the spelling and try again.")

# Disclaimer
st.markdown("---")
st.caption("⚠️ This tool is for educational purposes only and does not constitute medical advice.")