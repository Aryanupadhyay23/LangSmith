import os
import json
import hashlib
from pathlib import Path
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

INDEX_ROOT = Path(".indices")
INDEX_ROOT.mkdir(exist_ok=True)

# PDF Processing

@traceable(name="load_pdf")
def load_pdf(path: str):
    return PyPDFLoader(path).load()


@traceable(name="split_documents")
def split_documents(
    docs,
    chunk_size=1000,
    chunk_overlap=150
):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )

    return splitter.split_documents(docs)


@traceable(name="build_vectorstore")
def build_vectorstore(
    splits,
    embed_model_name: str
):
    embeddings = OllamaEmbeddings(
        model=embed_model_name
    )

    return FAISS.from_documents(
        splits,
        embeddings
    )


# Fingerprinting


def _file_fingerprint(path: str) -> dict:
    p = Path(path)

    h = hashlib.sha256()

    with p.open("rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024),
            b""
        ):
            h.update(chunk)

    return {
        "sha256": h.hexdigest(),
        "size": p.stat().st_size,
        "mtime": int(p.stat().st_mtime)
    }


def _index_key(
    pdf_path: str,
    chunk_size: int,
    chunk_overlap: int,
    embed_model_name: str
) -> str:

    meta = {
        "pdf_fingerprint": _file_fingerprint(pdf_path),
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
        "embedding_model": embed_model_name,
        "format": "v1",
    }

    return hashlib.sha256(
        json.dumps(
            meta,
            sort_keys=True
        ).encode("utf-8")
    ).hexdigest()


# Index Load / Build


@traceable(name="load_index", tags=["index"])
def load_index_run(
    index_dir: Path,
    embed_model_name: str
):
    embeddings = OllamaEmbeddings(
        model=embed_model_name
    )

    return FAISS.load_local(
        str(index_dir),
        embeddings,
        allow_dangerous_deserialization=True
    )


@traceable(name="build_index", tags=["index"])
def build_index_run(
    pdf_path: str,
    index_dir: Path,
    chunk_size: int,
    chunk_overlap: int,
    embed_model_name: str
):

    docs = load_pdf(pdf_path)

    splits = split_documents(
        docs,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )

    vectorstore = build_vectorstore(
        splits,
        embed_model_name
    )

    index_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    vectorstore.save_local(
        str(index_dir)
    )

    (index_dir / "meta.json").write_text(
        json.dumps(
            {
                "pdf_path": os.path.abspath(pdf_path),
                "chunk_size": chunk_size,
                "chunk_overlap": chunk_overlap,
                "embedding_model": embed_model_name,
            },
            indent=2
        )
    )

    return vectorstore

# Cache Logic

def load_or_build_index(
    pdf_path: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
    embed_model_name: str = "mxbai-embed-large:latest",
    force_rebuild: bool = False,
):

    key = _index_key(
        pdf_path,
        chunk_size,
        chunk_overlap,
        embed_model_name
    )

    index_dir = INDEX_ROOT / key

    cache_hit = (
        index_dir.exists()
        and not force_rebuild
    )

    if cache_hit:
        print("Loading cached FAISS index...")
        return load_index_run(
            index_dir,
            embed_model_name
        )

    print("Building new FAISS index...")

    return build_index_run(
        pdf_path,
        index_dir,
        chunk_size,
        chunk_overlap,
        embed_model_name
    )

# LLM

llm = ChatGroq(
    model="openai/gpt-oss-120b",
    api_key=os.getenv("GROQ_API_KEY"),
    temperature=0
)

# Prompt

prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Answer ONLY from the provided context. "
            "If the answer is not present in the context, "
            "say 'I don't know'."
        ),
        (
            "human",
            "Question: {question}\n\n"
            "Context:\n{context}"
        ),
    ]
)


# Helpers

def format_docs(docs):
    return "\n\n".join(
        doc.page_content
        for doc in docs
    )


# Setup Pipeline

@traceable(
    name="setup_pipeline",
    tags=["setup"]
)
def setup_pipeline(
    pdf_path: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
    embed_model_name: str = "mxbai-embed-large:latest",
    force_rebuild: bool = False,
):

    return load_or_build_index(
        pdf_path=pdf_path,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        embed_model_name=embed_model_name,
        force_rebuild=force_rebuild,
    )


# Full RAG Run

@traceable(name="pdf_rag_full_run")
def setup_pipeline_and_query(
    pdf_path: str,
    question: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
    embed_model_name: str = "mxbai-embed-large:latest",
    force_rebuild: bool = False,
):

    vectorstore = setup_pipeline(
        pdf_path=pdf_path,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        embed_model_name=embed_model_name,
        force_rebuild=force_rebuild,
    )

    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 4}
    )

    parallel = RunnableParallel(
        {
            "context": retriever
            | RunnableLambda(format_docs),

            "question": RunnablePassthrough(),
        }
    )

    chain = (
        parallel
        | prompt
        | llm
        | StrOutputParser()
    )

    return chain.invoke(
        question,
        config={
            "run_name": "pdf_rag_query",
            "tags": ["qa"],
            "metadata": {"k": 4},
        }
    )

# CLI

if __name__ == "__main__":

    print(
        "PDF RAG ready. "
        "Ask a question (Ctrl+C to exit)."
    )

    while True:

        try:
            q = input("\nQ: ").strip()

            if not q:
                continue

            answer = setup_pipeline_and_query(
                PDF_PATH,
                q
            )

            print("\nA:", answer)

        except KeyboardInterrupt:
            print("\nExiting...")
            break