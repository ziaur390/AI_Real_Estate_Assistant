import streamlit as st
import os
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_chroma import Chroma
from langchain_community.embeddings import SentenceTransformerEmbeddings
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate

# -----------------------------
# Set Google API Key directly
# -----------------------------
os.environ["GOOGLE_API_KEY"] = "AIzaSyA3X01179SF6n2k43LKusbghxIep1Ws1wY"

# -----------------------------
# Load Chroma DB (precomputed embeddings)
# -----------------------------
embedding_model = SentenceTransformerEmbeddings(
    model_name="all-MiniLM-L6-v2",
    model_kwargs={"device": "cpu"}  # Force CPU usage
)
vector_store = Chroma(
    persist_directory=r"C:\Users\ziaur\OneDrive\Desktop\ai_real_esatate\results\chroma_db",
    embedding_function=embedding_model
)
retriever = vector_store.as_retriever(search_kwargs={"k": 5})

# -----------------------------
# Initialize Google Gemini LLM
# -----------------------------
llm = ChatGoogleGenerativeAI(model="gemini-1.5-flash", temperature=0.3)

# -----------------------------
# Prompt template for RAG + contextual guidance
# -----------------------------
prompt_template = """
You are a real estate assistant.

The user asked: {question}

Use ONLY the following context fetched from the database:
{context}

Instructions:
- Present database information in structured bullet points:
  - Property ID
  - Location
  - Type
  - Price
  - Bedrooms
  - Baths
  - Area
  - Purpose
- Provide additional guidance, pros/cons, or insights about the sector/area in Islamabad using Gemini.
- Highlight economy, education, tourism, or other relevant info if asked.
- If no relevant properties, reply: "Sorry, no matching properties found in our dataset."
- End the response with: "Let me know if you want more options or details!"
"""

PROMPT = PromptTemplate(
    template=prompt_template,
    input_variables=["context", "question"]
)

# -----------------------------
# Build RetrievalQA Chain
# -----------------------------
rag_chain = RetrievalQA.from_chain_type(
    llm=llm,
    chain_type="stuff",
    retriever=retriever,
    chain_type_kwargs={"prompt": PROMPT}
)

# -----------------------------
# Streamlit UI
# -----------------------------
st.set_page_config(page_title="Real Estate Chatbot", page_icon="🏡")
st.title("🏡 Islamabad Real Estate Assistant")

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display previous chat messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# User input
user_query = st.chat_input("Ask about properties, sectors, ROI, or Islamabad-specific areas...")

if user_query:
    st.session_state.messages.append({"role": "user", "content": user_query})
    with st.chat_message("user"):
        st.markdown(user_query)

    with st.chat_message("assistant"):
        with st.spinner("Fetching relevant properties and guidance..."):
            response = rag_chain.invoke({"query": user_query})["result"]
        st.markdown(response)

    st.session_state.messages.append({"role": "assistant", "content": response})
