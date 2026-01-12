
# import streamlit as st
# import pandas as pd
# import pickle
# import os

# # --- 1. Load trained model ---
# BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# model_path = os.path.join(BASE_DIR, 'rf_pipeline.pkl')

# @st.cache_resource
# def load_model():
#     try:
#         with open(model_path, 'rb') as f:
#             return pickle.load(f)
#     except Exception:
#         return None

# model = load_model()

# st.set_page_config(page_title="Customer Churn Predictor", layout="wide")
# st.title("📊 Customer Churn Prediction Dashboard")

# if model is None:
#     st.error("❌ Model file 'rf_pipeline.pkl' not found. Ensure it is in the same folder as this script.")
#     st.stop()

# # --- 2. Sidebar Inputs ---
# st.sidebar.header("Customer Details")

# def user_input_features():
#     # Capture all inputs exactly as they exist in the Telco dataset
#     data = {
#         'SeniorCitizen': st.sidebar.selectbox("Senior Citizen", [0, 1]),
#         'Partner': st.sidebar.selectbox("Partner", ["Yes", "No"]),
#         'Dependents': st.sidebar.selectbox("Dependents", ["Yes", "No"]),
#         'tenure': st.sidebar.slider("Tenure (months)", 0, 72, 12),
#         'PhoneService': st.sidebar.selectbox("Phone Service", ["Yes", "No"]),
#         'PaperlessBilling': st.sidebar.selectbox("Paperless Billing", ["Yes", "No"]),
#         'MonthlyCharges': st.sidebar.number_input("Monthly Charges", 0.0, 200.0, 70.0),
#         'TotalCharges': st.sidebar.number_input("Total Charges", 0.0, 10000.0, 1000.0),
#         'gender': st.sidebar.selectbox("Gender", ["Male", "Female"]),
#         'MultipleLines': st.sidebar.selectbox("Multiple Lines", ["No", "Yes", "No phone service"]),
#         'TechSupport': st.sidebar.selectbox("Tech Support", ["No", "Yes", "No internet service"]),
#         'InternetService': st.sidebar.selectbox("Internet Service", ["DSL", "Fiber optic", "No"]),
#         'StreamingTV': st.sidebar.selectbox("Streaming TV", ["No", "Yes", "No internet service"]),
#         'StreamingMovies': st.sidebar.selectbox("Streaming Movies", ["No", "Yes", "No internet service"]),
#         'Contract': st.sidebar.selectbox("Contract", ["Month-to-month", "One year", "Two year"]),
#         'PaymentMethod': st.sidebar.selectbox("Payment Method", ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"]),
#         # 'OnlineSecurity': st.sidebar.selectbox("Online Security", ["No", "Yes", "No internet service"]),
#         # 'OnlineBackup': st.sidebar.selectbox("Online Backup", ["No", "Yes", "No internet service"]),
#         # 'DeviceProtection': st.sidebar.selectbox("Device Protection", ["No", "Yes", "No internet service"]),
#     }
#     return pd.DataFrame([data])

# input_df = user_input_features()

# # --- 3. DATA ALIGNMENT (FORCE EXACT ORDER & NAMES FROM COLAB) ---
# def align_data(df):
#     # This list is the EXACT sequence and naming required by your model.
#     # It resolves 'Dependents_Yes' vs 'Dependents' and ordering issues.
#     feature_order = [
#         'SeniorCitizen',
# 'Partner',
# 'Dependents',
# 'tenure',
# 'PhoneService',
# 'PaperlessBilling',
# 'MonthlyCharges',
# 'TotalCharges',
# 'gender_Male',
# 'MultipleLines_No phone service',
# 'MultipleLines_Yes',
# 'TechSupport_No internet service',
# 'TechSupport_Yes',
# 'InternetService_Fiber optic',
# 'InternetService_No',
# 'StreamingTV_No internet service',
# 'StreamingTV_Yes',
# 'StreamingMovies_No internet service',
# 'StreamingMovies_Yes',
# 'Contract_One year',
# 'Contract_Two year',
# 'PaymentMethod',


#     ]
    
#     encoded = pd.DataFrame()
    
#     # 1. Direct Numerical and binary features encoded as 0/1 (Label Encoding style)
#     encoded['tenure'] = df['tenure']
#     encoded['MonthlyCharges'] = df['MonthlyCharges']
#     encoded['TotalCharges'] = df['TotalCharges']
#     encoded['SeniorCitizen'] = df['SeniorCitizen']
#     encoded['gender_Male'] = (df['gender'] == 'Male').astype(int)
#     encoded['Partner'] = (df['Partner'] == 'Yes').astype(int)
#     encoded['Dependents'] = (df['Dependents'] == 'Yes').astype(int)
#     encoded['PhoneService'] = (df['PhoneService'] == 'Yes').astype(int)
#     encoded['PaperlessBilling'] = (df['PaperlessBilling'] == 'Yes').astype(int)
    
#     # 2. Categorical features that were One-Hot Encoded (Dummy Variables)
#     # We manually create only the specific columns the model was trained on.
#     encoded['MultipleLines_No phone service'] = (df['MultipleLines'] == 'No phone service').astype(int)
#     encoded['MultipleLines_Yes'] = (df['MultipleLines'] == 'Yes').astype(int)
    
#     encoded['InternetService_Fiber optic'] = (df['InternetService'] == 'Fiber optic').astype(int)
#     encoded['InternetService_No'] = (df['InternetService'] == 'No').astype(int)
    
#     for feat in ['OnlineSecurity', 'OnlineBackup', 'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies']:
#         encoded[f'{feat}_No internet service'] = (df[feat] == 'No internet service').astype(int)
#         encoded[f'{feat}_Yes'] = (df[feat] == 'Yes').astype(int)
    
#     encoded['Contract_One year'] = (df['Contract'] == 'One year').astype(int)
#     encoded['Contract_Two year'] = (df['Contract'] == 'Two year').astype(int)
    
#     encoded['PaymentMethod_Credit card (automatic)'] = (df['PaymentMethod'] == 'Credit card (automatic)').astype(int)
#     encoded['PaymentMethod_Electronic check'] = (df['PaymentMethod'] == 'Electronic check').astype(int)
#     encoded['PaymentMethod_Mailed check'] = (df['PaymentMethod'] == 'Mailed check').astype(int)
    
#     # 3. Final Step: FORCE the order to match Colab exactly
#     return encoded[feature_order]

# final_input = align_data(input_df)

# # --- 4. Prediction ---
# if st.button("Predict Churn Risk"):
#     try:
#         # Prediction using the verified input structure
#         prediction = model.predict(final_input)[0]
#         probability = model.predict_proba(final_input)[0][1]
        
#         st.divider()
#         if prediction == 1:
#             st.error(f"⚠️ **High Risk of Churn** (Probability: {probability:.2%})")
#         else:
#             st.success(f"✅ **Low Risk: Customer Likely to Stay** (Probability: {1-probability:.2%})")
            
#         st.subheader("Data Sent to Model (Verified Ordering)")
#         st.dataframe(final_input)
        
#     except ValueError as e:
#         st.error("🚨 Column ordering mismatch detected.")
#         st.text(str(e))
#         # 1--------
import streamlit as st
import pandas as pd
import pickle
import os

# --- Page Config ---
st.set_page_config(page_title="Customer Churn Predictor", layout="wide")
st.title("📊 Customer Churn Prediction Dashboard")

# --- Load Model ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(BASE_DIR, 'rf_pipeline.pkl')

@st.cache_resource
def load_model():
    with open(model_path, 'rb') as f:
        return pickle.load(f)

try:
    model = load_model()
except Exception:
    st.error("❌ Model file 'rf_pipeline.pkl' not found.")
    st.stop()

# --- Sidebar Inputs ---
st.sidebar.header("Customer Details")

def user_input_features():
    data = {
        'SeniorCitizen': st.sidebar.selectbox("Senior Citizen", [0, 1]),
        'Partner': st.sidebar.selectbox("Partner", ["Yes", "No"]),
        'Dependents': st.sidebar.selectbox("Dependents", ["Yes", "No"]),
        'tenure': st.sidebar.slider("Tenure (months)", 0, 72, 12),
        'PhoneService': st.sidebar.selectbox("Phone Service", ["Yes", "No"]),
        'PaperlessBilling': st.sidebar.selectbox("Paperless Billing", ["Yes", "No"]),
        'MonthlyCharges': st.sidebar.number_input("Monthly Charges", 0.0, 200.0, 70.0),
        'TotalCharges': st.sidebar.number_input("Total Charges", 0.0, 10000.0, 1000.0),
        'gender': st.sidebar.selectbox("Gender", ["Male", "Female"]),
        'MultipleLines': st.sidebar.selectbox("Multiple Lines", ["No", "Yes", "No phone service"]),
        'TechSupport': st.sidebar.selectbox("Tech Support", ["No", "Yes", "No internet service"]),
        'InternetService': st.sidebar.selectbox("Internet Service", ["DSL", "Fiber optic", "No"]),
        'StreamingTV': st.sidebar.selectbox("Streaming TV", ["No", "Yes", "No internet service"]),
        'StreamingMovies': st.sidebar.selectbox("Streaming Movies", ["No", "Yes", "No internet service"]),
        'Contract': st.sidebar.selectbox("Contract", ["Month-to-month", "One year", "Two year"]),
        'PaymentMethod': st.sidebar.selectbox(
            "Payment Method",
            ["Electronic check", "Mailed check", "Credit card (automatic)"]
        )
    }
    return pd.DataFrame([data])

input_df = user_input_features()

# --- Feature Alignment (MODEL MATCHING) ---
def align_data(df):

    feature_order = [
        'SeniorCitizen',
        'Partner',
        'Dependents',
        'tenure',
        'PhoneService',
        'PaperlessBilling',
        'MonthlyCharges',
        'TotalCharges',
        'gender_Male',
        'MultipleLines_No phone service',
        'MultipleLines_Yes',
        'InternetService_Fiber optic',
        'InternetService_No',
        'OnlineSecurity_No internet service',
        'OnlineSecurity_Yes',
        'OnlineBackup_No internet service',
        'OnlineBackup_Yes',
        'DeviceProtection_No internet service',
        'DeviceProtection_Yes',
        'TechSupport_No internet service',
        'TechSupport_Yes',
        'StreamingTV_No internet service',
        'StreamingTV_Yes',
        'StreamingMovies_No internet service',
        'StreamingMovies_Yes',
        'Contract_One year',
        'Contract_Two year',
        'PaymentMethod_Credit card (automatic)',
        'PaymentMethod_Electronic check',
        'PaymentMethod_Mailed check'
    ]

    encoded = pd.DataFrame()

    # ----- Numeric / Binary -----
    encoded['SeniorCitizen'] = df['SeniorCitizen']
    encoded['Partner'] = (df['Partner'] == 'Yes').astype(int)
    encoded['Dependents'] = (df['Dependents'] == 'Yes').astype(int)
    encoded['tenure'] = df['tenure']
    encoded['PhoneService'] = (df['PhoneService'] == 'Yes').astype(int)
    encoded['PaperlessBilling'] = (df['PaperlessBilling'] == 'Yes').astype(int)
    encoded['MonthlyCharges'] = df['MonthlyCharges']
    encoded['TotalCharges'] = df['TotalCharges']
    encoded['gender_Male'] = (df['gender'] == 'Male').astype(int)

    # ----- MultipleLines -----
    encoded['MultipleLines_No phone service'] = (df['MultipleLines'] == 'No phone service').astype(int)
    encoded['MultipleLines_Yes'] = (df['MultipleLines'] == 'Yes').astype(int)

    # ----- InternetService -----
    encoded['InternetService_Fiber optic'] = (df['InternetService'] == 'Fiber optic').astype(int)
    encoded['InternetService_No'] = (df['InternetService'] == 'No').astype(int)

    # ----- NOT IN UI (DEFAULT 0 BUT REQUIRED BY MODEL) -----
    encoded['OnlineSecurity_No internet service'] = 0
    encoded['OnlineSecurity_Yes'] = 0
    encoded['OnlineBackup_No internet service'] = 0
    encoded['OnlineBackup_Yes'] = 0
    encoded['DeviceProtection_No internet service'] = 0
    encoded['DeviceProtection_Yes'] = 0

    # ----- TechSupport -----
    encoded['TechSupport_No internet service'] = (df['TechSupport'] == 'No internet service').astype(int)
    encoded['TechSupport_Yes'] = (df['TechSupport'] == 'Yes').astype(int)

    # ----- Streaming -----
    encoded['StreamingTV_No internet service'] = (df['StreamingTV'] == 'No internet service').astype(int)
    encoded['StreamingTV_Yes'] = (df['StreamingTV'] == 'Yes').astype(int)

    encoded['StreamingMovies_No internet service'] = (df['StreamingMovies'] == 'No internet service').astype(int)
    encoded['StreamingMovies_Yes'] = (df['StreamingMovies'] == 'Yes').astype(int)

    # ----- Contract -----
    encoded['Contract_One year'] = (df['Contract'] == 'One year').astype(int)
    encoded['Contract_Two year'] = (df['Contract'] == 'Two year').astype(int)

    # ----- PaymentMethod -----
    encoded['PaymentMethod_Credit card (automatic)'] = (df['PaymentMethod'] == 'Credit card (automatic)').astype(int)
    encoded['PaymentMethod_Electronic check'] = (df['PaymentMethod'] == 'Electronic check').astype(int)
    encoded['PaymentMethod_Mailed check'] = (df['PaymentMethod'] == 'Mailed check').astype(int)

    # ----- FORCE EXACT ORDER -----
    return encoded[feature_order]

final_input = align_data(input_df)

# --- Prediction ---
if st.button("Predict Churn Risk"):
    prediction = model.predict(final_input)[0]
    probability = model.predict_proba(final_input)[0][1]

    st.divider()
    if prediction == 1:
        st.error(f"⚠️ High Risk of Churn (Probability: {probability:.2%})")
    else:
        st.success(f"✅ Low Risk – Customer Likely to Stay (Probability: {(1 - probability):.2%})")

    st.subheader("✅ Data Sent to Model (Final & Verified)")
    st.dataframe(final_input)
