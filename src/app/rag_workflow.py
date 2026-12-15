import os
import hashlib
from langchain_huggingface import HuggingFaceEmbeddings
from langgraph.graph import StateGraph,START,END
from typing import TypedDict,Literal,List
from langchain_core.output_parsers import StrOutputParser
from langchain_community.document_loaders import TextLoader,DirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.documents import Document
from langchain_chroma import Chroma
from pathlib import Path
from dotenv import load_dotenv
load_dotenv()
from langchain_groq import ChatGroq
from langchain_ollama import ChatOllama
from langchain_groq import ChatGroq
from src.config.config import params_config

app_params = params_config.rag_app

from langfuse import get_client

langfuse = get_client()

system_prompt = langfuse.get_prompt(
    name="RAG System Prompt",
    type="text",
    label=app_params.prompt_label
)


REPO_ROOT = Path(__file__).resolve().parent.parent.parent
PROCESSED_TRANSCRIPTS_DIR = REPO_ROOT / "data" / "processed"
VECTOR_STORE_DIR = REPO_ROOT / "Saved-embeddings"
COLLECTION_NAME = "rag-demo"



groq_api_key = os.getenv("GROQ_API_KEY_G")
if not groq_api_key:
    raise RuntimeError("GROQ_API_KEY_G is missing from .env.")

llm1 = ChatGroq(
    model=app_params.llm,
    temperature=0.1,
    api_key=groq_api_key,
)
embedder = HuggingFaceEmbeddings(model_name=app_params.embedding_model)


chunk_size=app_params.chunk_size
chunk_overlap=app_params.chunk_overlap

def upsert_documents(
    vector_store: Chroma, chunk_size: int, chunk_overlap: int
) -> dict[str, int | list[str]]:
    transcript_paths = sorted(PROCESSED_TRANSCRIPTS_DIR.glob("*.txt"))
    loader = DirectoryLoader(
        path=PROCESSED_TRANSCRIPTS_DIR.as_posix(),
        loader_cls=TextLoader,
        show_progress=True,
    )
    docs = loader.load()
    chunker = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        encoding_name=app_params.tokenizer_encoding,
    )
    chunks = chunker.split_documents(docs)
    chunked_sources = {Path(chunk.metadata["source"]).name for chunk in chunks}
    skipped_files = [path.name for path in transcript_paths if path.name not in chunked_sources]

    if chunks:
        # Stable IDs make repeated sync requests update existing chunks instead
        # of appending duplicates to Chroma.
        source_indexes: dict[str, int] = {}
        ids = []
        for chunk in chunks:
            source = str(chunk.metadata.get("source", ""))
            source_index = source_indexes.get(source, 0)
            source_indexes[source] = source_index + 1
            ids.append(
                hashlib.sha256(
                    f"{source}:{source_index}:{chunk.page_content}".encode("utf-8")
                ).hexdigest()
            )
        count_before = vector_store._collection.count()
        vector_store.add_documents(chunks, ids=ids)
        count_after = vector_store._collection.count()
        chunks_added = max(0, count_after - count_before)
    else:
        chunks_added = 0

    return {
        "files_scanned": len(transcript_paths),
        "files_ingested": len(chunked_sources),
        "chunks_added": chunks_added,
        "skipped_files": skipped_files,
    }


def load_knowledge_base() -> Chroma:
    return Chroma(
        collection_name=app_params.collection_name,
        embedding_function=embedder,
        persist_directory=VECTOR_STORE_DIR.as_posix(),
    )


vs = load_knowledge_base()
retriever = vs.as_retriever(search_type=app_params.search_type,search_kwargs={"k":app_params.k})




class RagState(TypedDict):
    query:str
    retrieved_docs: list[Document] 
    prompt: ChatPromptTemplate 
    context:str
    response:str

def retrieve(state:RagState):
    retrievd_docs = retriever.invoke(state["query"])
    context = '\n\n'.join([doc.page_content for doc in retrievd_docs])
    return {'retrieved_docs':retrievd_docs,'context':context}

def augumentation(state:RagState):
    prompt = ChatPromptTemplate.from_messages([
        ('system',system_prompt.prompt),
        ("human","context:{context}\n\n query:{query}")
    ])
    return{"prompt":prompt}

def generate_response(state:RagState):
    prompt = state["prompt"]
    query = state['query']
    context =state['context']
    rag_chain = prompt | llm1 | StrOutputParser()
    response = rag_chain.invoke({"context":context,'query':query})
    return{"response":response}

graph = StateGraph(RagState)
graph.add_node('retrieve',retrieve)
graph.add_node('augumentation',augumentation)
graph.add_node('generate',generate_response)

graph.add_edge(START,"retrieve")
graph.add_edge('retrieve','augumentation')
graph.add_edge('augumentation','generate')
graph.add_edge('generate',END)

workflow = graph.compile()
