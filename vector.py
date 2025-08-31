from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
import os
import pandas as pd

df = pd.read_csv("stocks_df.csv")
embeddings = OllamaEmbeddings(model="llama3.2")
db_location = "./chrome_langchain_db"
add_documents = not os.path.exists(db_location)

if add_documents:
    documents = []
    ids = []
    for i, row in df.iterrows():
        # Compose content from available columns
        content = f"Stock: {row['Stock']}, Date: {row['Date']}, Close: {row['Close']}, Change Pct: {row['Change Pct']}"
        document = Document(
            page_content=content,
            metadata={"source": row["Stock"], "id": str(i)}
        )
        documents.append(document)
        ids.append(str(i))
    vector_store = Chroma(
        collection_name="stock_market",
        persist_directory=db_location,
        embedding_function=embeddings
    )
    vector_store.add_documents(documents=documents, ids=ids)
else:
    vector_store = Chroma(
        collection_name="stock_market",
        persist_directory=db_location,
        embedding_function=embeddings
    )

retriever = vector_store.as_retriever(
    search_kwargs={"k": 5}
)