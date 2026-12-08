from langchain_community.document_loaders import (
    TextLoader,
    PyPDFLoader,
    CSVLoader,
    DirectoryLoader,
)


dir_loader = DirectoryLoader(
    path="./data/",
    glob="**/*.txt",
    loader_cls=TextLoader,
)

dir_documents = dir_loader.load()

print("Directory Documents:", dir_documents)
print(len(dir_documents))