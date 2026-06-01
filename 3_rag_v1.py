from dotenv import load_dotenv
import os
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

# 1) Load PDF
loader = PyPDFLoader(PDF_PATH)
docs = loader.load()

# 2) Chunk
splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=150
)
splits = splitter.split_documents(docs)

# 3) Ollama Embeddings + FAISS
emb = OllamaEmbeddings(
    model="mxbai-embed-large:latest"
)

vs = FAISS.from_documents(splits, emb)

retriever = vs.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 4}
)

# 4) Prompt
prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "Answer ONLY from the provided context. "
        "If the answer is not present in the context, say 'I don't know.'"
    ),
    (
        "human",
        "Question: {question}\n\nContext:\n{context}"
    )
])

# 5) Groq LLM
llm = ChatGroq(
    model="llama-3.1-8b-instant",
    api_key=os.getenv("GROQ_API_KEY"),
    temperature=0
)

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

parallel = RunnableParallel({
    "context": retriever | RunnableLambda(format_docs),
    "question": RunnablePassthrough()
})

chain = (
    parallel
    | prompt
    | llm
    | StrOutputParser()
)

# 6) Ask Questions
print("PDF RAG ready. Ask a question (Ctrl+C to exit)")

while True:
    try:
        q = input("\nQ: ").strip()

        if not q:
            continue

        ans = chain.invoke(q)

        print("\nA:", ans)

    except KeyboardInterrupt:
        print("\nExiting...")
        break