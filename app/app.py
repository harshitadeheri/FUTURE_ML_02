import streamlit as st
import pickle
import re
from nltk.corpus import stopwords

# Load saved models
type_model = pickle.load(open("model.pkl", "rb"))
priority_model = pickle.load(open("priority_model.pkl", "rb"))
tfidf = pickle.load(open("tfidf.pkl", "rb"))

stop_words = set(stopwords.words('english'))

# Text cleaning function
def clean_text(text):

    text = str(text)

    text = text.lower()

    text = re.sub(r'[^a-zA-Z]', ' ', text)

    words = text.split()

    words = [word for word in words if word not in stop_words]

    return " ".join(words)

# Streamlit UI
st.title("Support Ticket Classification & Prioritization System")

st.write(
    "This application uses NLP and Machine Learning "
    "to classify support tickets and predict priority levels."
)

ticket = st.text_area("Enter Support Ticket")

st.markdown("""
### Example Inputs
- Payment failed during checkout
- Unable to login to account
- Refund not received
- App crashes after update
""")

if st.button("Predict"):

    cleaned = clean_text(ticket)

    vector = tfidf.transform([cleaned])

    type_prediction = type_model.predict(vector)

    priority_prediction = priority_model.predict(vector)

    st.success(f"Predicted Ticket Type: {type_prediction[0]}")

    st.info(f"Predicted Priority: {priority_prediction[0]}")