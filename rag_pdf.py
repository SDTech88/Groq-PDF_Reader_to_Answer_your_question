import os
import tempfile
import streamlit as st
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_classic.chains import create_retrieval_chain, create_history_aware_retriever
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory

load_dotenv()

st.title("Conversational RAG with PDF + Message History using GROQ")

groq_api_key = st.text_input("Provide the GROQ API key", type="password")
# google_api_key = (
#    st.secrets.get("GOOGLE_API_KEY")
#    or st.secrets.get("GEMINI_API_KEY")
#   or os.getenv("GOOGLE_API_KEY")
#   or os.getenv("GEMINI_API_KEY")
#)

if not groq_api_key: 
    st.info("Please enter your GROQ API key to continue.")
    st.stop()

#if not google_api_key:
#    st.error("Missing GOOGLE_API_KEY / GEMINI_API_KEY in Streamlit Secrets or environment.")
#    st.stop()

embd = GoogleGenerativeAIEmbeddings(
    model='gemini-embedding-001',
    google_api_key='AQ.Ab8RN6K2LcEf0i9KqVekD0xouHwHbpHlMTRCtxsygTNldMHhcQ',
    output_dimensionality=768,
)
model = ChatGroq(model="openai/gpt-oss-120b", groq_api_key=groq_api_key)

session_id = st.text_input("Please provide your Session ID:", value="default-session-id")

if "store" not in st.session_state:
    st.session_state.store = {}

uploaded_file = st.file_uploader("Upload Your PDF:", type="pdf")

if uploaded_file is not None:
    file_key = f"{uploaded_file.name}_{uploaded_file.size}"

    if st.session_state.get("vector_file_key") != file_key:
        with tempfile.TemporaryDirectory() as tmp_dir:
            temp_pdf = os.path.join(tmp_dir, "uploaded.pdf")
            with open(temp_pdf, "wb") as f:
                f.write(uploaded_file.getbuffer())

            loader = PyPDFLoader(temp_pdf)
            documents = loader.load()

        splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
        splits = splitter.split_documents(documents)

        persist_dir = os.path.join(tempfile.gettempdir(), f"chroma_{file_key}")
        vector = Chroma.from_documents(
            splits,
            embedding=embd,
            persist_directory=persist_dir,
        )
        vector.clear()
        st.session_state.vectorstore = vector
        st.session_state.vector_file_key = file_key

    retriever = st.session_state.vectorstore.as_retriever()

    contextualize_system_prompt = (
        "Given a chat history and the latest user question, "
        "reformulate the question to make it standalone. Do not answer, only rephrase."
    )
    contextualize_prompt = ChatPromptTemplate.from_messages([
        ("system", contextualize_system_prompt),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ])
    history_aware_retriever = create_history_aware_retriever(
        model, retriever, contextualize_prompt
    )

    system_prompt = (
        "You are a helpful AI assistant. For question answering, answer from the provided context only. "
        "If unsure, say I don't know.\n\nContext:\n{context}"
    )
    qa_prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ])

    document_chain = create_stuff_documents_chain(model, qa_prompt)
    retrieval_chain = create_retrieval_chain(history_aware_retriever, document_chain)

    def get_session_history(sid: str) -> ChatMessageHistory:
        if sid not in st.session_state.store:
            st.session_state.store[sid] = ChatMessageHistory()
        return st.session_state.store[sid]

    conversational_rag_chain = RunnableWithMessageHistory(
        retrieval_chain,
        get_session_history,
        input_message_key="input",
        history_messages_key="chat_history",
        output_messages_key="answer",
    )

    user_input = st.text_input("Ask a Question about Your PDF:")

    if user_input:
        response = conversational_rag_chain.invoke(
            {"input": user_input},
            config={"configurable": {"session_id": session_id}},
        )

        st.subheader("Assistant Answer:")
        st.write(response["answer"])

        session_history = get_session_history(session_id)
        with st.expander("Chat History"):
            st.write(session_history.messages)
