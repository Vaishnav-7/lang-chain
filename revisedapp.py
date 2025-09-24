import pandas as pd
from langchain.chains import RetrievalQA
from langchain.vectorstores import FAISS
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.llms import HuggingFacePipeline
from transformers import pipeline
from langchain.text_splitter import CharacterTextSplitter


df = pd.read_csv("C:\\Users\\SRI VAISHNAV\\Desktop\\lang chain\\wiki_movie_plots_deduped.csv")  
df = df.dropna(subset=["Plot"])  # keep only rows with plots

# Combine all plots into text docs
documents = []
for idx, row in df.iterrows():
    title = row["Title"]
    plot = row["Plot"]
    documents.append(f"Movie: {title}\nPlot: {plot}")

# Split into chunks
text_splitter = CharacterTextSplitter(chunk_size=500, chunk_overlap=50)
docs = text_splitter.create_documents(documents)

# Use local embeddings (sentence transformers)
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
vectorstore = FAISS.from_documents(docs, embeddings)

# Retriever
retriever = vectorstore.as_retriever()

#  Local model (Flan-T5)
generator = pipeline("text2text-generation", model="google/flan-t5-base", max_length=256)
llm = HuggingFacePipeline(pipeline=generator)

# Build QA system
qa = RetrievalQA.from_chain_type(llm=llm, retriever=retriever)

print(" Movie Plot Q&A Chatbot Ready !")
while True:
    q = input("\nAsk about a movie (or 'exit'): ")
    if q.lower() == "exit":
        break
    try:
        answer = qa.run(q)
        print(f"\nAnswer:\n {answer}")
    except Exception as e:
        print(f"Error: {e}")

