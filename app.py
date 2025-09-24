import os
import pandas as pd
from langchain_community.document_loaders import TextLoader
from langchain.text_splitter import CharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.chains import RetrievalQA
from langchain_huggingface import HuggingFacePipeline
from transformers import pipeline

# Load dataset from TXT
file_path = "support_faq.txt"  # Ensure it exists
loader = TextLoader(file_path, encoding="utf-8")
documents = loader.load()

# Split text into chunks
text_splitter = CharacterTextSplitter(chunk_size=500, chunk_overlap=50)
docs = text_splitter.split_documents(documents)

# Create embeddings 
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

# Store in FAISS vector database
db = FAISS.from_documents(docs, embeddings)

# Create retriever
retriever = db.as_retriever(search_kwargs={"k": 2})

# Load local model for Q&A
model_name = "google/flan-t5-small"  # Small & fast
pipe = pipeline("text2text-generation", model=model_name)
llm = HuggingFacePipeline(pipeline=pipe)

# Create RetrievalQA
qa = RetrievalQA.from_chain_type(llm=llm, retriever=retriever)

# Test Q&A
while True:
    query = input("\nAsk a question (or type 'exit'): ")
    if query.lower() == "exit":
        break
    answer = qa.run(query)
    print(f"Answer: {answer}")
