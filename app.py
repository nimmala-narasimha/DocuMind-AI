
import streamlit as st

from config import APP_NAME, APP_VERSION, TOP_K
from src.documind.ingestion.pipeline import DocumentIngestionPipeline
from src.documind.retrieval.retriever import DocumentRetriever
from src.documind.generation.answer_generator import AnswerGenerator


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title=APP_NAME,
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --------------------------------------------------
# CUSTOM DARK THEME
# --------------------------------------------------

st.markdown("""
<style>
.stApp {
    background-color: #0e1117;
    color: #f0f2f6;
}

[data-testid="stSidebar"] {
    background-color: #161b22;
    border-right: 1px solid #30363d;
}

.main-title {
    font-size: 34px;
    font-weight: 700;
    color: #ffffff;
}

.subtitle {
    color: #9ca3af;
    font-size: 15px;
}

[data-testid="stChatMessage"] {
    background-color: #171d27;
    border-radius: 12px;
    padding: 15px;
    margin-bottom: 12px;
}

.stButton button {
    border-radius: 8px;
    min-height: 40px;
}

div[data-testid="stMetric"] {
    background-color: #171d27;
    padding: 12px;
    border-radius: 10px;
}
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------

defaults = {
    "messages": [],
    "vector_store": None,
    "embedding_engine": None,
    "document_name": None,
    "document_stats": None,
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

with st.sidebar:

    st.markdown("## 📚 DocuMind AI")
    st.caption(f"Version {APP_VERSION}")

    st.divider()

    if st.button("➕ New Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.markdown("### 📄 Your Documents")

    uploaded_file = st.file_uploader(
        "Upload PDF or DOCX",
        type=["pdf", "docx"],
    )

    if uploaded_file is not None:

        if st.button("⚡ Process Document", type="primary",
                     use_container_width=True):

            try:
                with st.spinner("Processing your document..."):

                    pipeline = DocumentIngestionPipeline()

                    result = pipeline.ingest(
                        file_bytes=uploaded_file.getvalue(),
                        filename=uploaded_file.name,
                    )

                    st.session_state.vector_store = result["vector_store"]
                    st.session_state.embedding_engine = (
                        pipeline.embedding_engine
                    )
                    st.session_state.document_name = uploaded_file.name

                    st.session_state.document_stats = {
                        "pages": result["pages_extracted"],
                        "chunks": result["chunks_created"],
                        "vectors": result["vectors_stored"],
                    }

                    st.session_state.messages = []

                st.success("Document processed successfully!")

            except Exception as error:
                st.error(f"Processing failed: {error}")

    st.divider()

    if st.session_state.document_name:

        st.markdown("### ✅ Active Document")
        st.write(st.session_state.document_name)

        stats = st.session_state.document_stats

        if stats:
            st.metric("Pages", stats["pages"])
            st.metric("Text Chunks", stats["chunks"])
            st.metric("Vectors", stats["vectors"])

    else:
        st.info("Upload a document to get started.")

    st.divider()

    st.markdown("### 🤖 AI Model")
    st.caption("Ollama · llama3.2:3b")
    st.caption("Local AI inference")


# --------------------------------------------------
# MAIN CHAT AREA
# --------------------------------------------------

st.markdown(
    '<div class="main-title">DocuMind AI</div>',
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="subtitle">'
    'Your intelligent document assistant. Ask questions about your files.'
    '</div>',
    unsafe_allow_html=True,
)

st.divider()


# --------------------------------------------------
# EMPTY STATE
# --------------------------------------------------

if not st.session_state.messages:

    st.markdown("### 👋 Welcome to DocuMind AI")

    st.write(
        "Upload a PDF or DOCX document using the sidebar, "
        "process it, and start asking questions."
    )

    if st.session_state.document_name:
        st.success(
            f"Ready to answer questions about "
            f"{st.session_state.document_name}"
        )


# --------------------------------------------------
# DISPLAY CHAT HISTORY
# --------------------------------------------------

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if message["role"] == "assistant" and message.get("sources"):

            with st.expander("📚 View Sources"):

                for index, source in enumerate(
                    message["sources"], start=1
                ):

                    st.markdown(
                        f"**Source {index}: "
                        f"{source.get('source', 'Unknown')}**"
                    )

                    st.caption(
                        f"Page: {source.get('page') or 'Unavailable'}"
                    )

                    st.write(source["text"])

                    if index < len(message["sources"]):
                        st.divider()


# --------------------------------------------------
# CHAT INPUT
# --------------------------------------------------

question = st.chat_input(
    "Ask anything about your document..."
)

if question:

    if st.session_state.vector_store is None:

        st.warning("Please upload and process a document first.")

    else:

        # Save and display user question
        st.session_state.messages.append({
            "role": "user",
            "content": question,
        })

        with st.chat_message("user"):
            st.markdown(question)

        try:

            with st.chat_message("assistant"):

                with st.spinner("Searching and generating answer..."):

                    retriever = DocumentRetriever(
                        embedding_engine=st.session_state.embedding_engine,
                        vector_store=st.session_state.vector_store,
                    )

                    # Retrieve relevant document passages
                    relevant_documents = retriever.retrieve(
                        question,
                        top_k=TOP_K,
                    )

                    # Include previous conversation for follow-up context
                    previous_messages = st.session_state.messages[:-1][-6:]

                    conversation_context = "\n".join(
                        f"{'User' if m['role'] == 'user' else 'Assistant'}: "
                        f"{m['content']}"
                        for m in previous_messages
                    )

                    contextual_question = question

                    if conversation_context:
                        contextual_question = (
                            "Previous conversation:\n"
                            f"{conversation_context}\n\n"
                            "Current question:\n"
                            f"{question}\n\n"
                            "Use the previous conversation to understand "
                            "the current question. Answer using the "
                            "provided document context."
                        )

                    generator = AnswerGenerator()

                    answer = generator.generate_answer(
                        contextual_question,
                        relevant_documents,
                    )

                st.markdown(answer)

                with st.expander("📚 View Sources"):

                    for index, document in enumerate(
                        relevant_documents, start=1
                    ):

                        st.markdown(
                            f"**Source {index}: "
                            f"{document.get('source', 'Unknown')}**"
                        )

                        st.caption(
                            f"Page: {document.get('page') or 'Unavailable'}"
                        )

                        st.write(document["text"])

            # Save assistant response
            st.session_state.messages.append({
                "role": "assistant",
                "content": answer,
                "sources": relevant_documents,
            })

        except Exception as error:

            st.error(f"Question answering failed: {error}")
