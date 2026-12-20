import streamlit as st
import joblib
import os
import re

# PAGE CONFIGURATION
st.set_page_config(
    page_title="OpportunityShield",
    page_icon="🛡️",
    layout="wide"
)

# CUSTOM DESIGN
st.markdown("""
<style>

.stApp {
    background-color: #f4f7fb;
}

.main-title {
    font-size: 42px;
    font-weight: 800;
    color: #173b65;
}

.subtitle {
    font-size: 18px;
    color: #526579;
}

.info-card {
    background-color: white;
    padding: 22px;
    border-radius: 12px;
    border: 1px solid #e0e7ef;
    margin-bottom: 15px;
}

.section-title {
    color: #173b65;
    font-size: 24px;
    font-weight: 700;
}

.footer {
    text-align: center;
    color: #64748b;
    padding: 20px;
}

</style>
""", unsafe_allow_html=True)


# LOAD MODEL
MODEL_PATH = "models/opportunityshield_model.joblib"

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

if not os.path.exists(MODEL_PATH):
    st.error("Model not found. Please train the model first.")
    st.stop()

model = load_model()


# SIDEBAR
st.sidebar.title("🛡️ OpportunityShield")

st.sidebar.write("AI-Powered Opportunity Protection")

st.sidebar.divider()

page = st.sidebar.radio(
    "Navigation",
    ["Home", "About the Project", "How It Works"]
)

st.sidebar.divider()

st.sidebar.info(
    "Stay alert. Verify every opportunity before sharing "
    "personal information or making payments."
)


# WARNING SIGN DETECTION
def detect_warning_signs(text):

    patterns = {
        "Upfront payment requests":
            r"registration fee|application fee|training fee|pay.*fee|deposit|upfront payment",

        "Sensitive information requests":
            r"password|one.time.password|\botp\b|bank account details|banking credentials",

        "Unrealistic promises":
            r"guaranteed job|guaranteed selection|earn money instantly|no experience.*high salary",

        "Pressure tactics":
            r"act now|limited time|immediate payment|urgent application|apply immediately",

        "Suspicious payment methods":
            r"gift card|cryptocurrency payment|crypto transfer"
    }

    detected = []

    for category, pattern in patterns.items():

        if re.search(pattern, text, re.IGNORECASE):
            detected.append(category)

    return detected


# HOME PAGE
if page == "Home":

    st.markdown(
        '<div class="main-title">🛡️ OpportunityShield</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">AI-Powered Fraudulent Opportunity Detection</div>',
        unsafe_allow_html=True
    )

    st.write("")

    st.markdown("""
    <div class="info-card">
    Protect yourself from suspicious job and internship opportunities.
    Our machine-learning system analyses opportunity descriptions
    and identifies potential warning signs.
    </div>
    """, unsafe_allow_html=True)

    st.markdown(
        '<div class="section-title">🔍 Analyze an Opportunity</div>',
        unsafe_allow_html=True
    )

    opportunity_text = st.text_area(
        "Paste the job or internship advertisement below:",
        height=220,
        placeholder="Enter the opportunity description here..."
    )

    analyze = st.button(
        "🔎 Analyze Opportunity",
        type="primary",
        use_container_width=True
    )

    if analyze:

        if len(opportunity_text.strip()) < 30:

            st.warning("Please enter a more detailed opportunity description.")

        else:

            prediction = model.predict([opportunity_text])[0]

            probabilities = model.predict_proba([opportunity_text])[0]

            fraud_index = list(model.classes_).index(1)

            fraud_score = probabilities[fraud_index] * 100

            warning_signs = detect_warning_signs(opportunity_text)

            st.divider()

            st.markdown(
                '<div class="section-title">📊 Analysis Results</div>',
                unsafe_allow_html=True
            )

            col1, col2 = st.columns(2)

            with col1:

                if prediction == 1:
                    st.error("⚠️ Potentially Suspicious Opportunity")

                else:
                    st.success("✅ No Strong Fraud Indicators Detected")

            with col2:

                st.metric("Model Fraud Score", f"{fraud_score:.2f}%")

            st.progress(float(fraud_score / 100))

            st.caption(
                "This score is the classifier's output, not a verified "
                "real-world probability of fraud."
            )

            st.subheader("🚩 Warning Signs")

            if warning_signs:

                for sign in warning_signs:
                    st.warning(sign)

            else:

                st.info("No warning signs from our keyword checks were detected.")

            st.subheader("💡 Recommendation")

            if prediction == 1 or warning_signs:

                st.write("""
                Exercise caution before proceeding.

                - Verify the organisation through its official website.
                - Check the recruiter's contact information.
                - Never pay money to secure a job or internship.
                - Never share passwords or OTPs.
                - Research the opportunity independently.
                """)

            else:

                st.write("""
                No strong fraud indicators were identified.

                However, this does not guarantee that the opportunity
                is genuine. Verify the organisation and recruiter
                before proceeding.
                """)


# ABOUT PAGE
elif page == "About the Project":

    st.title("About OpportunityShield")

    st.write("""
    OpportunityShield is an AI-powered fraudulent opportunity
    detection system developed to help individuals identify
    potentially misleading job and internship advertisements.

    The project uses Natural Language Processing and Machine
    Learning to analyse employment advertisements.
    """)

    st.subheader("Project Objectives")

    st.write("""
    1. Identify potentially fraudulent employment advertisements.
    2. Apply Natural Language Processing to textual data.
    3. Provide a fraud-risk assessment.
    4. Highlight possible warning signs.
    5. Promote safer online job and internship applications.
    """)

    st.subheader("Technologies Used")

    st.write("""
    - Python
    - Pandas
    - Scikit-learn
    - TF-IDF Vectorization
    - Logistic Regression
    - Streamlit
    """)


# HOW IT WORKS PAGE
elif page == "How It Works":

    st.title("How OpportunityShield Works")

    st.write("The system follows these main stages:")

    st.markdown("""
    **1. Data Collection**

    Employment advertisements are obtained from the Employment Scam Aegean Dataset.

    **2. Data Preprocessing**

    Missing values are handled and relevant text fields are combined.

    **3. Feature Extraction**

    TF-IDF converts textual information into numerical features.

    **4. Model Training**

    Logistic Regression learns patterns associated with legitimate and fraudulent advertisements.

    **5. Prediction**

    The trained model analyses a new opportunity and produces a classification and model score.

    **6. Warning Sign Detection**

    Additional keyword-based checks identify possible warning signs.
    """)

    st.info(
        "OpportunityShield is a screening aid, not a replacement "
        "for independent verification."
    )


# FOOTER
st.divider()

st.markdown("""
<div class="footer">
🛡️ OpportunityShield | B.Tech CSE (AI & Data Science)<br>
Machine Learning-Based Opportunity Screening
</div>
""", unsafe_allow_html=True)