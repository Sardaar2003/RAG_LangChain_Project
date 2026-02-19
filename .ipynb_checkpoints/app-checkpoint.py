import streamlit as st

from ingestion.document_processor import DocumentProcessor
from ingestion.preprocessor import Preprocessor
from chunking.chunking_factory import ChunkingFactory
from embedding.embedder import Embedder
from indexing.index_manager import IndexManager
from retrieval.retriever import Retriever
from reranking.reranker import Reranker
from generation.generator import Generator
from evaluation.evaluator import Evaluator
from pipeline_runner import PipelineRunner
from evaluation.dashboard import Dashboard

# ===============================
# PAGE CONFIG
# ===============================
st.set_page_config(layout="wide")
st.title("🚀 FAANG RAG Experiment Platform")

# ===============================
# SESSION STATE INIT
# ===============================
if "api_key" not in st.session_state:
    st.session_state.api_key = ""

if "pipeline_ready" not in st.session_state:
    st.session_state.pipeline_ready = False

if "pipeline_objects" not in st.session_state:
    st.session_state.pipeline_objects = {}

# ===============================
# CACHE — HEAVY PIPELINE BUILD
# ===============================
@st.cache_resource(show_spinner=False)
def build_pipeline(path, strategy):
    """
    Cached pipeline builder.
    Runs once per document + strategy.
    Huge performance boost.
    """

    # Load + preprocess
    docs = DocumentProcessor().load(path)
    docs = Preprocessor().clean(docs)

    # Chunking
    splitter = ChunkingFactory.get(strategy)
    chunks = splitter.split_documents(docs)

    # Embeddings + Index
    embedder = Embedder().get()
    indexer = IndexManager()

    vectordb = indexer.build_vector_index(chunks, embedder)
    bm25, texts = indexer.build_keyword_index(chunks)

    # Retrieval + reranker
    retriever = Retriever(vectordb, bm25, texts)
    reranker = Reranker()

    return chunks, retriever, reranker

# ===============================
# SIDEBAR — API KEY CONFIG
# ===============================
st.sidebar.header("🔐 OpenAI Configuration")

api_key_input = st.sidebar.text_input(
    "Enter OpenAI API Key",
    value=st.session_state.api_key,
    type="password"
)

col1, col2 = st.sidebar.columns(2)

if col1.button("Save Key"):
    st.session_state.api_key = api_key_input
    st.sidebar.success("✅ API key saved")

if col2.button("Reset Key"):
    st.session_state.api_key = ""
    st.session_state.pipeline_ready = False
    st.sidebar.warning("API key cleared")

if not st.session_state.api_key:
    st.warning("⚠️ Please enter OpenAI API key in sidebar to continue.")
    st.stop()

st.sidebar.success("API Key Active")

# ===============================
# SIDEBAR — PIPELINE CONFIG
# ===============================
st.sidebar.header("⚙️ Pipeline Configuration")

strategy = st.sidebar.selectbox(
    "Chunking Strategy",
    ["fixed", "overlap", "large", "semantic", "section", "table"]
)

# ===============================
# DOCUMENT UPLOAD
# ===============================
st.header("📄 Document Upload")

file = st.file_uploader(
    "Upload PDF / TXT / Excel file",
    type=["pdf", "txt", "xlsx"]
)

# ===============================
# PROCESS DOCUMENT
# ===============================
if file:

    if st.button("🚀 Process Document"):

        st.session_state.pipeline_ready = False

        st.info("Processing document...")
        progress = st.progress(0)
        logs = st.empty()

        # Save file locally
        path = file.name
        with open(path, "wb") as f:
            f.write(file.getbuffer())

        # -------------------------
        logs.write("⚡ Building pipeline (cached if available)")
        progress.progress(20)

        chunks, retriever, reranker = build_pipeline(path, strategy)

        progress.progress(60)
        st.success(f"{len(chunks)} chunks created")

        # -------------------------
        logs.write("⚙️ Initializing generator + evaluator")

        generator = Generator(st.session_state.api_key)
        evaluator = Evaluator()

        # Store pipeline objects
        st.session_state.pipeline_objects = {
            "chunks": chunks,
            "retriever": retriever,
            "reranker": reranker,
            "generator": generator,
            "evaluator": evaluator,
        }

        progress.progress(100)
        st.session_state.pipeline_ready = True

        st.success("✅ Pipeline Ready — You can now ask questions!")

# ===============================
# QUERY SECTION
# ===============================
if st.session_state.pipeline_ready:

    st.divider()
    st.header("💬 Ask Questions")

    query = st.text_input("Enter your question")

    if st.button("Ask") and query:

        objs = st.session_state.pipeline_objects
        runner = PipelineRunner()

        with st.spinner("Running RAG pipeline..."):

            answer, metrics = runner.run(
                objs["chunks"],
                objs["retriever"],
                objs["reranker"],
                objs["generator"],
                objs["evaluator"],
                query
            )

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("💬 Answer")
            st.write(answer)

        with col2:
            Dashboard().show(metrics)

# ===============================
# STATUS PANEL
# ===============================
st.sidebar.divider()
st.sidebar.header("📊 System Status")

if st.session_state.pipeline_ready:
    st.sidebar.success("Pipeline Ready")
else:
    st.sidebar.warning("Pipeline Not Ready")

st.sidebar.write("⚡ Models & pipeline cached after first run")
