import streamlit as st
from rag_engine import *

st.set_page_config(page_title="Insurance AI Chatbot")

st.title("📄 Insurance Knowledge Chatbot")


# STEP 1 Load document
text = read_pdf("knowledge_base.pdf")


# STEP 2 Chunk document
chunks = chunk_text(text)


# STEP 3 Create embeddings
vectors = embed_texts(chunks)


# STEP 4 Build vector index
index = build_index(vectors)


# Chat UI
question = st.text_input("Ask a question about insurance")


if question:

    retrieved = retrieve(question, index, chunks)

    answer = generate_answer(question, retrieved)

    st.subheader("Answer")

    st.write(answer)

    # st.subheader("Retrieved Knowledge")

    # for chunk in retrieved:
    #     st.write(chunk)
