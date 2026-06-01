import os
from dotenv import load_dotenv

from langsmith import traceable

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import FAISS

from langchain_groq import ChatGroq

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import (
    RunnableParallel,
    RunnablePassthrough,
    RunnableLambda,
)
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

os.environ['LANGCHAIN_PROJECT'] = 'RAG CHATBOT'

PDF_PATH = "attention.pdf"


# Traced Setup Functions

@traceable(name="load_pdf")
def load_pdf(path: str):
    loader = PyPDFLoader(path)
    return loader.load()

@traceable(name="split_documents")
def split_documents(docs, chunk_size=1000, chunk_overlap=150):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    return splitter.split_documents(docs)

@traceable(name="build_vectorstore")
def build_vectorstore(splits):

    embeddings = OllamaEmbeddings(
        model="mxbai-embed-large:latest"
    )

    vectorstore = FAISS.from_documents(
        splits,
        embeddings
    )

    return vectorstore

@traceable(name="setup_pipeline")
def setup_pipeline(pdf_path: str):
    docs = load_pdf(pdf_path)
    splits = split_documents(docs)
    vectorstore = build_vectorstore(splits)
    return vectorstore

# LLM

llm = ChatGroq(
    model="llama-3.1-8b-instant",
    api_key=os.getenv("GROQ_API_KEY"),
    temperature=0
)

# Prompt


prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "Answer ONLY from the provided context. "
        "If the answer is not found in the context, say 'I don't know'."
    ),
    (
        "human",
        "Question: {question}\n\nContext:\n{context}"
    )
])

# Helper

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

# Build Vector Store

vectorstore = setup_pipeline(PDF_PATH)

retriever = vectorstore.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 4}
)

# RAG Chain

parallel = RunnableParallel({
    "context": retriever | RunnableLambda(format_docs),
    "question": RunnablePassthrough(),
})

chain = (
    parallel
    | prompt
    | llm
    | StrOutputParser()
)

# Query

print("PDF RAG ready. Ask a question (Ctrl+C to exit).")

while True:
    try:
        q = input("\nQ: ").strip()

        if not q:
            continue

        config = {
            "run_name": "pdf_rag_query"
        }

        ans = chain.invoke(
            q,
            config=config
        )

        print("\nA:", ans)

    except KeyboardInterrupt:
        print("\nExiting...")
        break