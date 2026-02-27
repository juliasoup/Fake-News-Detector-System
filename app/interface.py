import streamlit as st
import requests

st.set_page_config(
    page_title="Fake News Detector",
    layout="centered"
)

st.title("Fake News detector system")
st.write("Enter a news article below to analyze it appears Fake or Real.")

text = st.text_area("Paste the news article here:", height=250)

if st.button("Analyze"):
    if text.strip() == "":
        st.warning("Please enter some text before analyzing.")
    else:
        response = requests.post(
            "http://127.0.0.1:8000/predict",
            json={"text": text}
        )

        if response.status_code == 200:
            result = response.json()

            st.subheader("Prediction Result")

            if result["prediction"] == "Fake":
                st.error("🚨 This article is likely FAKE")
            else:
                st.success("✅ This article is likely REAL")

            st.markdown("---")
            st.write(f"**Fake Probability:** {result['prob_fake']*100:.2f}%")
            st.write(f"**Real Probability:** {result['prob_real']*100:.2f}%")

        else:
            st.error("Error communicating with the API.")