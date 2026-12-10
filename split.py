from langchain_text_splitters import RecursiveCharacterTextSplitter
from load import load_pdf

def split_text(text):
  splitter = RecursiveCharacterTextSplitter(chunk_size = 600, chunk_overlap = 100)
  return splitter.create_documents([text])

if __name__ == "__main__":
  chunks = split_text(load_pdf("data/gita.pdf"))
  print(len(chunks))
  print(chunks[0].page_content)

