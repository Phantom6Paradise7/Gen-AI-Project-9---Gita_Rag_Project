from langchain_ollama import OllamaEmbeddings
from langchain_core.vectorstores import InMemoryVectorStore
from load import load_pdf
from split import split_text

def build_vector_store(chunks):
  embeddings = OllamaEmbeddings(model="nomic-embed-text")
  vector_store = InMemoryVectorStore.from_texts(
    texts = [chunk.page_content for chunk in chunks],
    embedding=embeddings,
  )
  return vector_store

if __name__ == "__main__":
  chunks = split_text(load_pdf("data/gita.pdf"))
  store = build_vector_store(chunks)
  print(store)  