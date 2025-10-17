import os
from langchain_community.vectorstores import FAISS
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain.chains import RetrievalQA
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings 
from dotenv import load_dotenv


load_dotenv() 
groq_api_key = os.getenv("GROQ_API_KEY")

# --- 2. Load and split PDFs ---
docs = []
# Ensure the "Documents" directory exists
if not os.path.isdir("Documents"):
    print("Error: 'Documents' directory not found. Please create it and add your PDFs.")
    exit()

for filename in os.listdir("Documents"):
    if filename.endswith(".pdf"):
        loader = PyPDFLoader(os.path.join("Documents", filename))
        docs.extend(loader.load())

if not docs:
    print("No PDF files found in the 'Documents' directory.")
    exit()
    
splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
split_docs = splitter.split_documents(docs)

# --- 3. Create embeddings and FAISS vector store ---
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
vectorstore = FAISS.from_documents(split_docs, embeddings)

# --- 4. Build retriever and QA chain ---
retriever = vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": 3})
llm = ChatGroq(groq_api_key=groq_api_key, model="llama-3.1-8b-instant")
qa_chain = RetrievalQA.from_chain_type(llm=llm, retriever=retriever)

# --- 5. Ask a question ---
query = "Summarize the PDFs."
result = qa_chain.invoke(query) # Use .invoke() for newer LangChain versions

# The result is a dictionary, extract the 'result' key
print(f"Query: {query}\nAnswer: {result.get('result', 'No answer found.')}")
