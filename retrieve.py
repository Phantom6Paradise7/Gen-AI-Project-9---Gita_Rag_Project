from load import load_pdf
from split import split_text
from embedding import build_vector_store

def retrieve(store, question, k = 4):
  results = store.similarity_search(question, k = k)
  context = ""
  for r in results:
    context += r.page_content + "\n\n"
  return context 

if __name__ == "__main__":
  store = build_vector_store(split_text(load_pdf("data/gita.pdf")))
  question = input("Question: ")
  print(retrieve(store, question))

  