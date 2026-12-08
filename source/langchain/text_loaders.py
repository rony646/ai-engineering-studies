from langchain_community.document_loaders import TextLoader
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from dotenv import load_dotenv
import pprint
import re
import os

load_dotenv()

# Data cleaning function
def clean_text(text):
    # Remove unwanted characters (e.g., digits, special characters)
    text = re.sub(r"[^a-zA-Z\s]", "", text)

    # Normalize whitespace
    text = re.sub(r"\s+", " ", text).strip()

    # Convert to lowercase
    text = text.lower()

    return text

document = TextLoader("./doc/dream.txt").load()

# Clean the text

cleaned_documents = [clean_text(doc.page_content) for doc in document]

# Split the text into chars

text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)

# texts = text_splitter.split_text(cleaned_documents[0])

texts = text_splitter.split_documents(document)

texts = [clean_text(text.page_content) for text in texts]

# print(texts[:10])

# Load the OpenAI embeddings to vectorize the text

embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

# Create the retriver from loaded embeddings and documents

retriever = FAISS.from_texts(texts, embeddings).as_retriever(search_kwargs={"k": 1})

# Query the retriever

query = "What Martin Luther King Jr. said about alabama??"

docs = retriever.invoke(query)

# Chat with the model and our docs

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

prompt = ChatPromptTemplate.from_template("Please using the following docs {docs} to answer the question: {query}")

model = ChatOpenAI(model="gpt-4o-mini")

chain = prompt | model | StrOutputParser()

result = chain.invoke({"docs": docs, "query": query})

print(f"Model Response: {result}")
