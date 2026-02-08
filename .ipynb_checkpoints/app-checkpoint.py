import streamlit as st
from ai_logic import chat_with_ai

st.set_page_config(page_title="Emotional AI", page_icon="💬")
st.title("💬 My Sentimental AI")

# Sidebar for emotion customization
emotion = st.sidebar.selectbox("Choose AI Emotion", ["Friendly", "Loving", "Sad", "Excited", "Serious", "angry"])

# Chat interface
if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    st.chat_message(msg["role"]).markdown(msg["content"])

user_input = st.chat_input("Type your message...")

if user_input:
    st.session_state.messages.append({"role": "user", "content": user_input})
    ai_response = chat_with_ai(user_input, emotion)
    st.session_state.messages.append({"role": "assistant", "content": ai_response})
