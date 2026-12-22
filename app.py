import matplotlib.pyplot as plt
import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score

# FRONTEND: Website design
st.set_page_config(page_title="AI Spam Detector", page_icon="📧")
st.title("📧 AI-Based Email Spam Detection")
st.write("Detect unwanted emails using Machine Learning")

# BACKEND: Connect CSV dataset
data = pd.read_csv("dataset/emails.csv")
data = data[["text", "label"]].dropna()
data["label"] = data["label"].str.lower().str.strip()

# Split data for training and testing
X_train, X_test, y_train, y_test = train_test_split(
    data["text"], data["label"],
    test_size=0.2, random_state=42, stratify=data["label"]
)

# Train Machine Learning model
model = make_pipeline(
    TfidfVectorizer(), MultinomialNB()
)
model.fit(X_train, y_train)

# Check model performance
accuracy = accuracy_score(y_test, model.predict(X_test))
st.metric("Model Test Accuracy", f"{accuracy * 100:.2f}%")

# FRONTEND: Email input
message = st.text_area("Enter your email message:")


if st.button("Detect Email"):
    if message.strip():
        result = model.predict([message])[0]
        probability = model.predict_proba([message])[0]
        classes = model.classes_

        st.subheader("Detection Result")

        if result == "spam":
            st.error("⚠️ SPAM EMAIL DETECTED")
        elif result == "ham":
            st.success("✅ GENUINE EMAIL")

        # Display probabilities
        scores = dict(zip(classes, probability))
        st.write("HAM Probability:", round(scores.get("ham", 0)*100, 2), "%")
        st.write("SPAM Probability:", round(scores.get("spam", 0)*100, 2), "%")

        # Create Pie Chart
        fig, ax = plt.subplots()
        ax.pie(
            [scores.get("ham", 0)*100, scores.get("spam", 0)*100],
            labels=["Genuine (HAM)", "Spam"],
            autopct="%1.2f%%",
            startangle=90
        )
        ax.set_title("Email Spam Detection Probability")
        st.pyplot(fig)
        plt.close(fig)

    else:
        st.warning("Please enter an email message.")
