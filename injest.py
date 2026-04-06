import pandas as pd
from langchain_community.document_loaders import DataFrameLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
import os

df = pd.read_csv("data/interview_questions.csv")

df['combined_text'] = "Role: " + df['role'] + " | Difficulty: " + df['difficulty'] + " | Question: " + df['question'] + " | Ideal Answer: " + df['answer']

# print(df['combined_text'].head())

print("Converting to documents...")
loader = DataFrameLoader(df, page_content_column="combined_text")
docs = loader.load()

# 3. Initialize the free local Embedding Model
print("Downloading embedding model (this takes a moment the first time)...")
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

print("Creating Vector Database...")
persist_directory = "chroma_db"
vectorstore = Chroma.from_documents(
    docs,
    embedding=embeddings,
    persist_directory=persist_directory
)

vectorstore.persist()

print(f"✅ Success! Vector database saved in the '{persist_directory}' folder.")