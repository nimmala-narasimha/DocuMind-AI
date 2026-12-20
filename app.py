
import streamlit as st

from config import APP_NAME, APP_VERSION, TOP_K
from src.documind.ingestion.pipeline import DocumentIngestionPipeline
from src.documind.retrieval.retriever import DocumentRetriever
from src.documind.generation.answer_generator import AnswerGenerator


st.set_page_config(
    page_title=APP_NAME,
    page_icon="📚",
    layout="wide",
)

st.title("📚 DocuMind AI")
st.caption(f"Intelligent Document Assistant | Version {APP_VERSION}")

st.divider()

# Document upload
st.subheader("1. Upload your document")

uploaded_file = st.file_uploader(
    "Upload PDF or DOCX",
    type=["pdf", "docx"],
)

if uploaded_file is not None:
    if st.button("Process Document", type="primary"):

        try:
            with st.spinner("Processing document..."):
                pipeline = DocumentIngestionPipeline()

                result = pipeline.ingest(
                    file_bytes=uploaded_file.getvalue(),
                    filename=uploaded_file.name,
                )

                st.session_state["vector_store"] = result["vector_store"]
                st.session_state["embedding_engine"] = pipeline.embedding_engine
                st.session_state["document_name"] = uploaded_file.name

            st.success("Document processed successfully!")

            col1, col2, col3 = st.columns(3)
            col1.metric("Pages", result["pages_extracted"])
            col2.metric("Chunks", result["chunks_created"])
            col3.metric("Vectors", result["vectors_stored"])

        except Exception as error:
            st.error(f"Processing failed: {error}")

st.divider()

# Question answering
st.subheader("2. Ask your document")

if "vector_store" in st.session_state:

    st.success(f"Active document: {st.session_state['document_name']}")

    question = st.text_input(
        "Enter your question",
        placeholder="What is this document about?",
    )

    if st.button("Get Answer"):

        if not question.strip():
            st.warning("Please enter a question.")

        else:
            try:
                with st.spinner("Searching documents and generating answer..."):

                    retriever = DocumentRetriever(
                        embedding_engine=st.session_state["embedding_engine"],
                        vector_store=st.session_state["vector_store"],
                    )

                    relevant_documents = retriever.retrieve(
                        question,
                        top_k=TOP_K,
                    )

                    generator = AnswerGenerator()

                    answer = generator.generate_answer(
                        question,
                        relevant_documents,
                    )

                st.markdown("### Answer")
                st.write(answer)

                with st.expander("View retrieved sources"):
                    for index, document in enumerate(relevant_documents, start=1):
                        st.markdown(f"**Source {index}: {document.get('source', 'Unknown')}**")
                        st.caption(f"Page: {document.get('page') or 'Unavailable'}")
                        st.write(document["text"])

            except Exception as error:
                st.error(f"Question answering failed: {error}")

else:
    st.info("Upload and process a document before asking questions.")
