import os
from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

load_dotenv()

DATA_FOLDER = "Data"
DB_FAISS_PATH = "vectorstore/db_faiss"

def create_vector_db():
    if not os.path.exists(DATA_FOLDER):
        print(f"⚠️ Error: Folder '{DATA_FOLDER}' not found!")
        return

    # Support .txt and .pdf (using PyPDF2 as in your requirements)
    files = [f for f in os.listdir(DATA_FOLDER) if f.endswith(('.txt', '.pdf'))]
    
    if not files:
        print("⚠️ No .txt or .pdf files found!")
        return

    print(f"🔄 Processing {len(files)} files...")
    
    raw_text = ""
    for file in files:
        file_path = os.path.join(DATA_FOLDER, file)
        try:
            if file.endswith('.txt'):
                with open(file_path, 'r', encoding='utf-8') as f:
                    raw_text += f.read() + "\n"
            elif file.endswith('.pdf'):
                import PyPDF2
                with open(file_path, 'rb') as pdf_file:
                    reader = PyPDF2.PdfReader(pdf_file)
                    for page in reader.pages:
                        raw_text += page.extract_text() + "\n"
        except Exception as e:
            print(f"   ❌ Error reading {file}: {e}")

    if not raw_text.strip():
        print("⚠️ No content extracted from files!")
        return

    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)  # Increased overlap for better context
    chunks = text_splitter.split_text(raw_text)
    
    print(f"✅ Text split into {len(chunks)} chunks.")
    print("⏳ Downloading Local Model (First time takes ~1 min)...")

    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    
    print("🚀 Creating Database locally...")
    db = FAISS.from_texts(chunks, embeddings)
    db.save_local(DB_FAISS_PATH)
    
    print(f"🎉 Success! Database saved at '{DB_FAISS_PATH}'")

if __name__ == "__main__":
    create_vector_db()