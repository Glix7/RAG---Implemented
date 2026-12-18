import os

# Streamlit Cloud ships an old SQLite that Chroma rejects, so swap it out
try:
    __import__("pysqlite3")
    import sys
    sys.modules["sqlite3"] = sys.modules.pop("pysqlite3")
except ImportError:
    pass

import streamlit as st
from langchain_community.vectorstores import Chroma
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_core.prompts import ChatPromptTemplate

# Read the API key from Streamlit secrets (online) or .env (on your laptop)
from dotenv import load_dotenv
load_dotenv()  # works on your laptop using .env

try:
    if "GOOGLE_API_KEY" in st.secrets:  # works online on Streamlit Cloud
        os.environ["GOOGLE_API_KEY"] = st.secrets["GOOGLE_API_KEY"]
except Exception:
    pass

st.set_page_config(page_title="RAG Chatbot", page_icon="🤖")
st.title("🤖 RAG Chatbot")
st.caption("Ask questions about my AIML & RAG knowledge base PDF")


@st.cache_resource
def load_rag():
    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
    vectorstore = Chroma(persist_directory="chroma_db", embedding_function=embeddings)
    retriever = vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": 6})
    llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")
    prompt = ChatPromptTemplate.from_messages([
        ("system", """You are a helpful AI assistant.

Use ONLY the provided context to answer the question.

If the answer is not present in the context,
say: "I could not find the answer in the document."
"""),
        ("human", "Context:\n{context}\n\nQuestion:\n{question}\n"),
    ])
    return retriever, llm, prompt


retriever, llm, prompt = load_rag()

if "messages" not in st.session_state:
    st.session_state.messages = []

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

query = st.chat_input("Ask a question about the document...")

if query:
    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            docs = retriever.invoke(query)
            context = "\n\n".join(d.page_content for d in docs)
            response = llm.invoke(prompt.invoke({"context": context, "question": query}))
            answer = response.text
        st.markdown(answer)
        with st.expander("Sources"):
            for d in docs:
                st.caption(f"Page {d.metadata.get('page')}")
                st.write(d.page_content[:300] + "...")

    st.session_state.messages.append({"role": "assistant", "content": answer})