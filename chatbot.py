import streamlit as st

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from transformers import pipeline
from langchain_huggingface.llms import HuggingFacePipeline

st.set_page_config(page_title="Local Document Chatbot with HuggingFace", page_icon="🤖", layout="wide")
st.title("🤖 Local Document Chatbot")

# Add sidebar with info
with st.sidebar:
    st.header("ℹ️ About")
    st.write("This chatbot uses LangChain + HuggingFace to answer questions about your documents.")
    st.divider()
    st.subheader("Settings")
    chunk_size = st.slider("Chunk Size", 500, 2000, 1000, 100)
    chunk_overlap = st.slider("Chunk Overlap", 0, 500, 200, 50)
    top_k = st.slider("Retrieve Top K Documents", 1, 10, 3)

# Load documents from a text file
@st.cache_resource
def load_and_process_documents():
    loader = TextLoader("dialogs.txt",encoding="utf-8")
    documents = loader.load()
    
    # Split documents into chunks
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    texts = splitter.split_documents(documents)
    
    # Create embeddings using HuggingFace
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    
    # Create a FAISS vector store
    vectorstore = FAISS.from_documents(texts, embeddings)
    return vectorstore, texts

with st.spinner("Loading documents and creating vector store..."):
    vectorstore, texts = load_and_process_documents()

st.success("✅ Document loaded and vector store created!")
st.info(f"📊 Total chunks: {len(texts)}")

# Display metrics in columns
col1, col2, col3 = st.columns(3)
with col1:
    st.metric("Documents Processed", len(texts))
with col2:
    st.metric("Embedding Model", "MiniLM-L6-v2")
with col3:
    st.metric("Vector Store", "FAISS")

# Retrieve relevant documents based on user query
retriever = vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": top_k})

# Q/A MODEL
@st.cache_resource
def load_qa_model():
    qa_pipeline = pipeline(task="text2text-generation", model="google/flan-t5-base", max_length=512, do_sample=False)
    llm = HuggingFacePipeline(pipeline=qa_pipeline)
    return llm

llm = load_qa_model()

# Chat memory
from langchain_classic.memory import ConversationBufferMemory
from langchain_classic.chains import ConversationalRetrievalChain
memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True)
qa_chain = ConversationalRetrievalChain.from_llm(llm=llm, retriever=retriever, memory=memory) 
st.info("💡 Ask questions about the document below:")

# conversation history
if "conversation" not in st.session_state:
    st.session_state.conversation = []

# Chat interface
user_input = st.text_input("Ask a question about your document:")

if user_input:
    with st.spinner("Thinking..."):
        response = qa_chain.invoke({"question": user_input, "chat_history": st.session_state.conversation})
        answer = response.get("answer", "No answer generated.")
        st.session_state.conversation.append((user_input, answer))
    
    st.write("**Assistant:**")
    st.write(answer)

# Display conversation history
if st.session_state.conversation:
    st.divider()
    st.subheader("Conversation History")
    for i, (question, answer) in enumerate(st.session_state.conversation, 1):
        st.write(f"**Q{i}:** {question}")
        st.write(f"**A{i}:** {answer}")


"""
LOCAL DOCUMENT CHATBOT WITH HUGGINGFACE AND LANGCHAIN
A Streamlit-based conversational AI application that enables users to upload and query 
local text documents using semantic search and generative language models.
CORE FUNCTIONALITY:
    The chatbot processes user documents by splitting them into optimized chunks,
    converting them into semantic embeddings, and using a retrieval-augmented generation
    (RAG) approach to answer questions based on document content.
CHUNK SIZE AND CHUNK OVERLAP MECHANISM:
    Chunk Size (500-2000 characters):
        - Determines the length of text segments extracted from documents
        - Smaller chunks (500-800 chars): Better for precise retrieval, increases
          vector database size, slower processing
        - Larger chunks (1500-2000 chars): Provides more context per chunk, faster
          retrieval, may miss specific information
        - Use case: Set smaller for detailed Q&A, larger for summarization tasks
    Chunk Overlap (0-500 characters):
        - Specifies the number of overlapping characters between consecutive chunks
        - Example: With 1000 char chunk and 200 char overlap:
          Chunk 1: chars 0-1000
          Chunk 2: chars 800-1800
          Chunk 3: chars 1600-2600
        - Prevents critical information from being lost at chunk boundaries
        - Higher overlap: Better information continuity, larger database size
        - Lower overlap: Faster processing, less redundancy
CHATBOT WORKFLOW:
    1. Document Loading: Reads "dialogs.txt" file using TextLoader
    2. Chunking: RecursiveCharacterTextSplitter breaks documents into semantic units
    3. Embedding: Converts text chunks to 384-dimensional vectors using
       all-MiniLM-L6-v2 model for semantic similarity
    4. Indexing: FAISS creates an efficient similarity search index over embeddings
    5. Query Processing: User question is converted to embedding vector
    6. Retrieval: Finds top K most similar document chunks via cosine similarity
    7. Context Assembly: Retrieved chunks are combined as context
    8. Generation: FLAN-T5 model generates answers using question + retrieved context
    9. Memory: ConversationBufferMemory maintains full chat history for context-aware
       multi-turn conversations
QUESTION TYPES THE CHATBOT CAN ANSWER:
    Supported:
        - Factual questions: "What is mentioned about X in the document?"
        - Summary questions: "Summarize the section about Y"
        - Comparison questions: "How does A compare to B in the documents?"
        - Definition questions: "What does term X mean?"
        - Reference questions: "Where in the document is X mentioned?"
        - Context questions: "Why is X important based on the document?"
    Limitations:
        - Cannot answer questions unrelated to document content
        - Cannot perform external knowledge lookup (only uses provided documents)
        - May struggle with very complex multi-step reasoning
        - Depends on document quality and relevance of retrieved chunks
PERFORMANCE PARAMETERS:
    top_k (1-10): Number of most relevant chunks retrieved per query
        - Higher values increase context but may introduce noise
        - Recommended: 3-5 for balanced retrieval
MODELS USED:
    Embeddings: sentence-transformers/all-MiniLM-L6-v2
        - 384 dimensions, optimized for semantic similarity
    LLM: google/flan-t5-base
        - Instruction-fine-tuned for zero-shot task generalization
        - Max output length: 512 tokens
"""
"""
Local Document Chatbot with HuggingFace and LangChain
This module implements a Streamlit-based chatbot application that enables users to:
1. Upload and process local text documents
2. Create vector embeddings for semantic search
3. Retrieve relevant document chunks based on user queries
4. Generate contextual answers using a fine-tuned language model
5. Maintain conversation history throughout the session
KEY COMPONENTS:
1. PAGE CONFIGURATION:
    - Sets up the Streamlit app with a custom title, icon, and wide layout
    - Provides a professional UI for the chatbot interface
2. SIDEBAR SETTINGS:
    - Chunk Size: Controls the size of text segments for processing (500-2000 chars)
      Usage: Smaller chunks = more precise retrieval, larger chunks = more context
    - Chunk Overlap: Defines overlap between consecutive chunks (0-500 chars)
      Usage: Prevents important information from being split across chunks
    - Top K Documents: Number of relevant chunks to retrieve per query (1-10)
      Usage: Higher values provide more context but may introduce noise
3. DOCUMENT LOADING AND PROCESSING (load_and_process_documents):
    - Loads text from "dialogs.txt" file
    - Splits documents into manageable chunks using RecursiveCharacterTextSplitter
    - Creates vector embeddings using sentence-transformers/all-MiniLM-L6-v2 model
    - Stores embeddings in FAISS (Facebook AI Similarity Search) vector database
    Usage: Enables semantic similarity search across documents
4. VECTOR STORE AND RETRIEVER:
    - FAISS vector store: Fast, efficient similarity search on embeddings
    - Retriever: Searches for top K most relevant chunks matching user queries
    Usage: Core mechanism for finding relevant document content
5. LANGUAGE MODEL (load_qa_model):
    - Uses google/flan-t5-base model for text-to-text generation
    - Generates contextual answers based on retrieved documents and chat history
    Usage: Provides natural language responses to user questions
6. CONVERSATION CHAIN:
    - ConversationalRetrievalChain: Combines retriever + LLM with memory
    - ConversationBufferMemory: Maintains full conversation history
    Usage: Enables multi-turn conversations with context awareness
7. SESSION STATE AND CHAT INTERFACE:
    - st.session_state.conversation: Stores all Q&A pairs during the session
    - User input handling: Processes questions and generates responses
    Usage: Maintains persistent conversation history across Streamlit reruns
8. CONVERSATION HISTORY DISPLAY:
    - Shows all previous questions and answers in chronological order
    Usage: Provides transparency and allows users to review past interactions
WORKFLOW:
User Input → Query Processing → Document Retrieval → LLM Generation → Response Display → History Storage
"""

