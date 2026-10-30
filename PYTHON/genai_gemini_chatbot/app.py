# import streamlit as st
# from google import genai


# # Gemini API key
# api_key = "AQ.Ab8RN6LEt-VW5E01XFYXQHmUj7RFndQw6XXYbkpXvn91CastAw"


# # Gemini client
# client = genai.Client(
#     api_key=api_key
# )


# # Streamlit page
# st.set_page_config(
#     page_title="Abdul Rehman Rammay",
#     page_icon="🤖"
# )


# st.title("🤖 My Gemini Chatbot")
# st.write("Ask anything to Gemini")


# # User input
# prompt = st.chat_input("Aslam Wafa Saab likho kuch...")


# # When user sends a message
# if prompt:

#     # Show user's message
#     with st.chat_message("user"):
#         st.write(prompt)

#     # Send message to Gemini
#     response = client.models.generate_content(
#     model="gemini-3.5-flash-lite",
#     contents=prompt
# )

#     # Show Gemini response
#     with st.chat_message("assistant"):
#         st.write(response.text)
# AQ.Ab8RN6LEt-VW5E01XFYXQHmUj7RFndQw6XXYbkpXvn91CastAw



import streamlit as st
from google import genai
from pathlib import Path

st.set_page_config(page_title="My Gemini Chatbot", page_icon="🧠")
st.title("🤖 My Gemini Chatbot")

api_key = "AQ.Ab8RN6LEt-VW5E01XFYXQHmUj7RFndQw6XXYbkpXvn91CastAw"
client = genai.Client(api_key=api_key)

system_prompt = Path("system_prompt.txt").read_text(encoding="utf-8")

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])

prompt = st.chat_input("Type your message...")

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})

    with st.chat_message("user"):
        st.write(prompt)

    try:
        contents = [
            {
                "role": "user" if m["role"] == "user" else "model",
                "parts": [{"text": m["content"]}]
            }
            for m in st.session_state.messages
        ]

        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=contents,
            config={
                "system_instruction": system_prompt
            }
        )

        answer = response.text or "No response received."
        st.session_state.messages.append(
            {"role": "assistant", "content": answer}
        )

        with st.chat_message("assistant"):
            st.write(answer)

    except Exception as e:
        st.error(f"Gemini API error: {e}")