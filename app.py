# app.py
# Streamlit interface for Scout. All agent logic lives in Scout_step2.py.
#
# pip install streamlit openai python-dotenv
# Run with: streamlit run app.py

import streamlit as st
from Scout_step5 import create_chat_history, get_response

company_logo = "images/the_keepsake.svg"
scout_icon = "images/scout_icon.svg"

AVATARS = {
    "user": "🧑‍💼",
    "assistant": scout_icon,
}
st.set_page_config(page_title="Scout - Keepsake BA", page_icon=scout_icon)
#st.title("🎁 Scout")
st.image(company_logo)
st.caption("Business Analyst at The Keepsake")

# Streamlit reruns the whole script on every interaction,
# so the conversation is kept in session_state.
if "chat_history" not in st.session_state:
    st.session_state.chat_history = create_chat_history()

# Sidebar: reset the conversation
with st.sidebar:
    if st.button("New conversation"):
        st.session_state.chat_history = create_chat_history()
        st.rerun()

# Show previous messages (skip the system prompt)
for message in st.session_state.chat_history:
    if message["role"] != "system":
        with st.chat_message(message["role"], avatar=AVATARS[message["role"]]):
            st.markdown(message["content"])
# Chat input
user_prompt = st.chat_input("Ask Scout a question...")

if user_prompt:
    with st.chat_message("user", avatar=AVATARS["user"]):
        st.markdown(user_prompt)

    with st.chat_message("assistant", avatar=AVATARS["assistant"]):
        with st.spinner("Scout is thinking..."):
            reply = get_response(st.session_state.chat_history, user_prompt)
        st.markdown(reply)