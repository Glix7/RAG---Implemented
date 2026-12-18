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

from dotenv import load_dotenv
load_dotenv()  # works on your laptop using .env

try:
    if "GOOGLE_API_KEY" in st.secrets:  # works online on Streamlit Cloud
        os.environ["GOOGLE_API_KEY"] = st.secrets["GOOGLE_API_KEY"]
except Exception:
    pass

st.set_page_config(page_title="The Oracle of Scrolls", page_icon="📜", layout="centered")

# ---------- ancient parchment theme ----------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Cinzel+Decorative:wght@700&family=Cinzel:wght@500;700&family=Cormorant+Garamond:ital,wght@0,500;0,600;1,500&display=swap');

html, body, [class*="css"], .stMarkdown, p, li, label, textarea {
    font-family: 'Cormorant Garamond', serif !important;
    font-size: 1.15rem;
    color: #3b2a1a;
}

.stApp {
    background:
        radial-gradient(ellipse at 15% 10%, rgba(255,245,215,0.75), transparent 45%),
        radial-gradient(ellipse at 90% 85%, rgba(120,75,30,0.28), transparent 50%),
        repeating-linear-gradient(0deg, rgba(110,75,35,0.035) 0 2px, transparent 2px 5px),
        linear-gradient(160deg, #f0e2bd 0%, #e0c791 55%, #cfb077 100%);
}
[data-testid="stHeader"] { background: transparent; }
#MainMenu, footer { visibility: hidden; }

.oracle-title {
    font-family: 'Cinzel Decorative', serif;
    font-size: 2.6rem;
    text-align: center;
    color: #5a1414;
    letter-spacing: 2px;
    margin: 0.2rem 0 0 0;
    text-shadow: 1px 1px 0 rgba(255,235,190,0.9), 2px 3px 6px rgba(70,40,10,0.35);
}
.oracle-sub {
    font-family: 'Cormorant Garamond', serif;
    font-style: italic;
    font-size: 1.3rem;
    text-align: center;
    color: #6b4a22;
    margin-top: 0.2rem;
}
.orn {
    text-align: center;
    color: #9a6b1f;
    font-size: 1.4rem;
    letter-spacing: 14px;
    margin: 0.4rem 0 1.2rem 0;
}

[data-testid="stChatMessage"] {
    background: linear-gradient(180deg, rgba(255,247,222,0.85), rgba(236,216,168,0.85));
    border: 1px solid #8a6a35;
    outline: 1px solid rgba(138,106,53,0.45);
    outline-offset: 3px;
    border-radius: 6px;
    padding: 0.9rem 1.1rem;
    margin-bottom: 1.1rem;
    box-shadow: 3px 5px 12px rgba(70,40,10,0.28), inset 0 0 22px rgba(160,115,50,0.22);
}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
    border-left: 5px solid #8b1e1e;
    background: linear-gradient(180deg, rgba(246,232,196,0.9), rgba(226,200,150,0.9));
}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"]) {
    border-left: 5px solid #9a6b1f;
}

[data-testid="stBottom"] > div { background: transparent; }
[data-testid="stChatInput"] {
    background: #f3e6c3;
    border: 2px solid #8a6a35;
    border-radius: 6px;
    box-shadow: 2px 3px 8px rgba(70,40,10,0.25);
}
[data-testid="stChatInput"] textarea { font-style: italic; }

[data-testid="stExpander"] {
    background: rgba(255,246,220,0.6);
    border: 1px dashed #8a6a35;
    border-radius: 6px;
}
[data-testid="stExpander"] summary p {
    font-family: 'Cinzel', serif !important;
    font-size: 0.95rem;
    color: #5a1414;
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #2d1e12, #1f1409);
    border-right: 3px double #b8892e;
}
[data-testid="stSidebar"] * { color: #e8d4a2 !important; }
.side-title {
    font-family: 'Cinzel', serif !important;
    font-size: 1.4rem;
    color: #e6b84a !important;
    text-align: center;
    border-bottom: 1px solid #b8892e;
    padding-bottom: 0.4rem;
}
</style>
""", unsafe_allow_html=True)

# ---------- header ----------
st.markdown('<div class="oracle-title">The Oracle of Scrolls</div>', unsafe_allow_html=True)
st.markdown('<div class="oracle-sub">Seek, and the ancient pages shall answer</div>', unsafe_allow_html=True)
st.markdown('<div class="orn">❦ ✦ ❦</div>', unsafe_allow_html=True)

# ---------- sidebar ----------
with st.sidebar:
    st.markdown('<div class="side-title">⚜ The Archive ⚜</div>', unsafe_allow_html=True)
    st.markdown("""
**Tome:** AIML & RAG Knowledge Base

**Magic used**
- Gemini embeddings
- ChromaDB vault
- Similarity retrieval
- Gemini scribe

*Ask only of what the scrolls contain. The Oracle will not invent what is not written.*
""")
    if st.button("🕯 Clear the parchment"):
        st.session_state.messages = []
        st.rerun()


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

USER_AVATAR, BOT_AVATAR = "🪶", "📜"

if "messages" not in st.session_state:
    st.session_state.messages = []

if not st.session_state.messages:
    with st.chat_message("assistant", avatar=BOT_AVATAR):
        st.markdown("*Greetings, seeker of knowledge. Inscribe thy question below, and I shall consult the scrolls.*")

for m in st.session_state.messages:
    with st.chat_message(m["role"], avatar=USER_AVATAR if m["role"] == "user" else BOT_AVATAR):
        st.markdown(m["content"])

query = st.chat_input("Inscribe thy question here...")

if query:
    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user", avatar=USER_AVATAR):
        st.markdown(query)

    with st.chat_message("assistant", avatar=BOT_AVATAR):
        with st.spinner("Consulting the ancient scrolls..."):
            docs = retriever.invoke(query)
            context = "\n\n".join(d.page_content for d in docs)
            response = llm.invoke(prompt.invoke({"context": context, "question": query}))
            answer = response.text
        st.markdown(answer)
        with st.expander("📜 Scrolls consulted"):
            for d in docs:
                st.caption(f"Folio {d.metadata.get('page')}")
                st.write(d.page_content[:300] + "...")

    st.session_state.messages.append({"role": "assistant", "content": answer})