import os
import streamlit as st
from utils import extract_text_from_pdf, chunk_text, get_embeddings, semantic_search, call_chat_completion

st.set_page_config(page_title="AI Study Buddy", page_icon=":books:", layout="centered")

st.title("📚 AI Study Buddy")
st.markdown("Upload your lecture notes (PDF or TXT). Ask questions, get summaries, or generate short quizzes from your own material.")

# Sidebar - API key + options
st.sidebar.header("Configuration")
api_key = st.sidebar.text_input("OpenAI API Key", type="password")
if api_key:
    os.environ["OPENAI_API_KEY"] = api_key

model_choice = st.sidebar.selectbox("Model for responses", ["gpt-3.5-turbo", "gpt-4"], index=0)
chunk_size = st.sidebar.number_input("Chunk size (characters)", min_value=500, max_value=4000, value=1200, step=100)
top_k = st.sidebar.slider("Retrieval top K chunks", min_value=1, max_value=10, value=3)

uploaded_file = st.file_uploader("Upload PDF or TXT file", type=["pdf", "txt"])
if uploaded_file is None:
    st.info("Upload a PDF or TXT to begin. A sample file is included in the zip.")
    st.stop()

# Read contents
file_type = uploaded_file.type
if file_type == "application/pdf" or uploaded_file.name.lower().endswith(".pdf"):
    text = extract_text_from_pdf(uploaded_file)
else:
    text = uploaded_file.read().decode("utf-8")

st.success("Document loaded. Length: {} characters.".format(len(text)))

# Build embeddings for chunks (cached per session)
if "chunks" not in st.session_state or st.session_state.get("doc_text") != text:
    with st.spinner("Creating chunks and embeddings..."):
        chunks = chunk_text(text, size=int(chunk_size))
        embeddings = get_embeddings(chunks)
        st.session_state["chunks"] = chunks
        st.session_state["embeddings"] = embeddings
        st.session_state["doc_text"] = text
    st.success("Ready — {} chunks created.".format(len(chunks)))

# Tabs: Q&A, Summarize, Quiz
tab1, tab2, tab3 = st.tabs(["💬 Ask Doubts", "📝 Summarize", "🎯 Quiz Me"])

with tab1:
    st.header("Ask a question (answers sourced from the uploaded document)")
    question = st.text_input("Type your question here")
    if st.button("Answer"):
        if not question:
            st.warning("Please type a question.")
        else:
            # retrieve relevant chunks
            embeddings = st.session_state["embeddings"]
            chunks = st.session_state["chunks"]
            q_emb = get_embeddings([question])[0]
            top_texts = semantic_search(q_emb, embeddings, chunks, top_k=int(top_k))
            context = "\n\n---\n\n".join(top_texts)
            prompt = f"You are an assistant that answers questions using ONLY the provided context from a student's notes. If the answer is not contained, say you don't know. Context:\n{context}\n\nQuestion: {question}\nAnswer concisely and clearly, and cite which chunk (1-{len(chunks)}) the information came from where appropriate."
            with st.spinner("Generating answer..."):
                answer = call_chat_completion(prompt, model=model_choice)
            st.write("**Answer:**")
            st.write(answer)

with tab2:
    st.header("Summarize the document")
    summary_level = st.selectbox("Summary length", ["Short (3-5 lines)", "Medium (5-8 bullets)", "Long (detailed 2-3 paragraphs)"])
    if st.button("Summarize"):
        summary_prompt = f"Summarize the following study material into {summary_level.lower()}:\n\n{st.session_state['doc_text']}"
        with st.spinner("Generating summary..."):
            summary = call_chat_completion(summary_prompt, model=model_choice)
        st.write("**Summary:**")
        st.write(summary)

with tab3:
    st.header("Generate a short quiz")
    num_q = st.slider("Number of questions", min_value=2, max_value=10, value=5)
    if st.button("Generate Quiz"):
        quiz_prompt = f"Create {num_q} short quiz questions (format: question; correct answer; 3 options) based ONLY on the following text. Keep them clear and suitable for college students:\n\n{st.session_state['doc_text']}"
        with st.spinner("Generating quiz..."):
            quiz_text = call_chat_completion(quiz_prompt, model=model_choice)
        st.write("**Quiz:**")
        st.markdown(quiz_text.replace('\n', '  \n'))

st.sidebar.markdown("---")
st.sidebar.markdown("Made with ❤️ — AI Study Buddy\n\nInstructions:\n- Provide your OpenAI API key in the sidebar.\n- For large documents, increase chunk size or wait for embeddings to finish.\n")
