
import streamlit as st
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

import os
from dotenv import load_dotenv

load_dotenv()

# LangSmith Tracking
langsmith_api_key = os.getenv("LANGSMITH_API_KEY")

if langsmith_api_key:
    os.environ["LANGSMITH_API_KEY"] = langsmith_api_key
    os.environ["LANGSMITH_TRACING"] = "true"
    os.environ["LANGCHAIN_PROJECT"] = "Q&A Chatbot project"


# Prompt Template
prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "You are a helpful assistant. Please respond to the user queries."),
        ("user", "Question: {question}")
    ]
)


# Generate Response
def generate_response(question, api_key, llm, temperature, max_tokens):

    chat_model = ChatOpenAI(
        model=llm,
        api_key=api_key,
        temperature=temperature,
        max_tokens=max_tokens
    )

    output_parser = StrOutputParser()

    chain = prompt | chat_model | output_parser

    answer = chain.invoke({"question": question})

    return answer


# Title of the app
st.title("Enhanced Q&A Chatbot with OpenAI")


# Sidebar for settings
st.sidebar.title("Settings")

api_key = st.sidebar.text_input(
    "Enter your OpenAI API Key:",
    type="password"
)


# Dropdown to select OpenAI models
llm = st.sidebar.selectbox(
    "Select an OpenAI Model",
    ["gpt-4o", "gpt-4-turbo", "gpt-4"]
)


# Adjust response parameters
temperature = st.sidebar.slider(
    "Temperature",
    min_value=0.0,
    max_value=1.0,
    value=0.7
)

max_tokens = st.sidebar.slider(
    "Max Tokens",
    min_value=50,
    max_value=300,
    value=150
)


# Main Interface
st.write("Go ahead and ask any question!")

user_input = st.text_input("You:")


if st.button("Generate Response"):

    if not api_key:
        st.warning("Please enter your OpenAI API Key.")

    elif not user_input:
        st.warning("Please enter your question.")

    else:
        try:
            with st.spinner("Generating response..."):

                response = generate_response(
                    user_input,
                    api_key,
                    llm,
                    temperature,
                    max_tokens
                )

                st.success("Response generated successfully!")
                st.write(response)

        except Exception as e:
            st.error(f"An error occurred: {e}")
