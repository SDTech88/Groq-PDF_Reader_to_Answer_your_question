from langchain_groq import ChatGroq
from langchain_community.document_loaders import PyPDFDirectoryLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma
import streamlit as st 
import os
import tempfile
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_classic.chains import create_retrieval_chain, create_history_aware_retriever
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory

load_dotenv()

st.title("conversation RAG with PDF + Message history using GROQ")

api_key = st.text_input('Provide with the GROQ API keay', type='password')

embd = GoogleGenerativeAIEmbeddings(model='gemini-embedding-001',google_api_key='AQ.Ab8RN6K2LcEf0i9KqVekD0xouHwHbpHlMTRCtxsygTNldMHhcQ', output_dimensionality= 32)

if api_key:
    model = ChatGroq(model='openai/gpt-oss-120b', groq_api_key = api_key)
    session_id = st.text_input("Please provide your Session ID: ", value='default-session_id')
    
    if 'store' not in st.session_state:
        st.session_state.store={}
        
    uploaded_file = st.file_uploader('Upload Your PDFs: ',type='pdf')
    
    if uploaded_file is not None:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(uploaded_file.getbuffer())
            temp_pdf = tmp.name
    
        try:
            # Pass temp_pdf to PyPDFLoader(temp_pdf) here
            ...
        finally:
            if os.path.exists(temp_pdf):
                os.remove(temp_pdf)
        
        loader = PyPDFLoader(temp_pdf)
        documents = loader.load()
        splitter = RecursiveCharacterTextSplitter(chunk_size = 1000, chunk_overlap=100)
        splits = splitter.split_documents(documents)
        vector = Chroma.from_documents(splits, embedding=embd, persist_directory='./chroma_datab')
        retriver =  vector.as_retriever()
        
        # Code for Storing History
        
        contextualize_system_prompt = '''Given a chat history and the latest user question, 
        reformulate the question to make it standalone/ DO not answer, only repharse.'''
        
        contextulize_prompt = ChatPromptTemplate.from_messages([('system', contextualize_system_prompt),
                                                                MessagesPlaceholder('chat_history'),
                                                                'human', '{input}'])
        
        history_aware_retriever = create_history_aware_retriever(model, retriver, contextulize_prompt)
        
        system_prompt = '''You are an helpfull AI assistant. For question answering, Answer from the provided context only. 
        if unsure, Say i dont know
        context
        {context}'''
        
        qa_prompt = ChatPromptTemplate.from_messages([('system',system_prompt),
                                                      MessagesPlaceholder('chat_history'),
                                                      ('human', '{input}')])
        
        document_chain = create_stuff_documents_chain(model, qa_prompt)
        
        retrival_chain = create_retrieval_chain(history_aware_retriever, document_chain)
        
        def get_session_history(session_id):
            if session_id not in st.session_state.store:
                st.session_state.store[session_id] = ChatMessageHistory()
            return st.session_state.store[session_id]
        
        conversational_rag_chain = RunnableWithMessageHistory(
            retrival_chain, 
            get_session_history,
            input_message_key='input',
            history_messages_key='chat_history',
            output_messages_key='answer'
        )
        
        user_input = st.text_input('Ask a Question about Your PDF: ')
        
        if user_input:
            session_history = get_session_history(session_id)
            response = conversational_rag_chain.invoke({'input':user_input},
                                                       config={'configurable':{'session_id':session_id}})
            
            st.subheader("Assistant Answer:")
            st.write(response['answer'])
            
            with st.expander('Chat History'):
                st.write(session_history.messages)
                
else:
    st.write('Please enter your API Key to continue')    
