import streamlit as st
from agent_chatbot_langgraph import agent_chat

# Page config
st.set_page_config(page_title="LangGraph Chatbot", page_icon="🤖", layout="centered")

# Header
st.title("🤖 LangGraph Chatbot (Ollama + Llama3.1)")
st.caption("Built with LangGraph + LangChain + Streamlit + Ollama")

# Initialize chat history
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# User input
user_input = st.chat_input("Type your message here...")

# When user submits
if user_input:
    with st.spinner(" Thinking..."):
        bot_response = agent_chat(user_input)
        st.session_state.chat_history.append(("You", user_input))
        st.session_state.chat_history.append(("Bot", bot_response))

# Display chat messages in chat format
for sender, message in st.session_state.chat_history:
    if sender == "You":
        with st.chat_message("user"):
            st.markdown(message)
    else:
        with st.chat_message("assistant"):
            st.markdown(message)
