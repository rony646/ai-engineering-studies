from operator import le
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Load your document (assuming a text file for this example)
text_loader = TextLoader("./doc/dream.txt")  # Ensure this file exists
documents = text_loader.load()  # Load documents

text_splitter = RecursiveCharacterTextSplitter(chunk_size=100, chunk_overlap=20, length_function=len)

# Split documents

splits = text_splitter.split_documents(documents)

for i, split in enumerate(splits):
    print(f"Split {i+1}: {split.page_content}")