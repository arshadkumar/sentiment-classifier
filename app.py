
import streamlit as st
import joblib, re
# load model
tfidf = joblib.load("tfidf_vectorizer.joblib")
clf   = joblib.load("sentiment_clf.joblib")

dangerous_words = {"kill","murder","suicide","die","harm","bomb"}

def reply_for_input(text):
    words = set(re.findall(r"\w+", text.lower()))
    if words & dangerous_words:
        return "Alert", "⚠️ That sounds dangerous. Contact help."
    vec = tfidf.transform([text])
    probs = clf.predict_proba(vec)[0]
    idx = probs.argmax()
    label = clf.classes_[idx]
    conf = probs[idx]
    if conf < 0.55:
        reply = "Got it — can you say more?"
    else:
        if label=="Positive": reply = "😊 Nice! Glad to hear."
        elif label=="Negative": reply = "😟 Sorry to hear that."
        else: reply= "Thanks for sharing."
    return label, f"{reply} (conf={conf:.2f})"

st.title("Twitter-sentiment Chatbot Demo")
txt = st.text_input("User message")
if st.button("Send") and txt:
    label, bot_reply = reply_for_input(txt)
    st.write("**Sentiment:**", label)
    st.write("**Bot:**", bot_reply)
