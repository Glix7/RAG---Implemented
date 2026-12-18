# load pdf
# split into chunks
# create the embeddings
# store into chroma

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from dotenv import load_dotenv

load_dotenv()

loader = PyPDFLoader("document loader/AIML.pdf")
documents = loader.load()

splitter = RecursiveCharacterTextSplitter(
    chunk_size = 3000,
    chunk_overlap = 900,
)

chunks = splitter.split_documents(documents)

embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")

vectorstore = Chroma.from_documents(
    documents= chunks,
    embedding=embeddings,
    # storing locally in my own memory rather then using a server
    persist_directory="chroma_db"
)

