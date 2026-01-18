import streamlit as st
import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_community.vectorstores import FAISS

# ────────────────────────────────────────────────────────────────
# CONFIG & INITIALIZATION
# ────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Company Policy Chatbot",
    page_icon="📋",
    layout="wide"
)

# Load environment variables
load_dotenv()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

if not GEMINI_API_KEY:
    st.error("❌ GEMINI_API_KEY not found in your .env file!\nPlease add it and restart the app.")
    st.stop()

DB_FAISS_PATH = "vectorstore/db_faiss"

# Title & description (friendly for Bangladesh users)
st.title("📄 Company Policy & HR Chatbot")
st.caption("আপনার কোম্পানির নিয়ম, ছুটি, কর্মচারী তথ্য, আচরণ নীতি ইত্যাদি সম্পর্কে যেকোনো প্রশ্ন করুন!")

# ────────────────────────────────────────────────────────────────
# CACHE VECTOR DB (load only once per session)
# ────────────────────────────────────────────────────────────────

@st.cache_resource(show_spinner="জ্ঞানের ভাণ্ডার লোড হচ্ছে...")
def load_vector_db():
    if not os.path.exists(DB_FAISS_PATH):
        st.error("⚠️ ভেক্টর ডাটাবেস পাওয়া যায়নি!\nদয়া করে প্রথমে `python ingest.py` চালান।")
        st.stop()

    try:
        embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
        db = FAISS.load_local(
            DB_FAISS_PATH,
            embeddings,
            allow_dangerous_deserialization=True
        )
        return db
    except Exception as e:
        st.error(f"ভেক্টর ডাটাবেস লোড করতে সমস্যা: {e}")
        st.stop()

vector_db = load_vector_db()
retriever = vector_db.as_retriever(search_kwargs={"k": 4})

# ────────────────────────────────────────────────────────────────
# LLM & Chain Setup (UPDATED WORKING MODEL - 2026)
# ────────────────────────────────────────────────────────────────

@st.cache_resource
def get_qa_chain():
    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",                # ← Stable & recommended in Jan 2026 (fast + cheap)
        temperature=0.25,
        google_api_key=GEMINI_API_KEY
    )

    template = """\
You are a helpful company HR & policy assistant for a garment factory in Bangladesh.
Answer using **only** the provided context. Be polite, clear and concise.
If the information is not available in the context, say:
"Sorry, I don't have that information in the company policies."

Context (most relevant parts):
{context}

Question: {question}

Answer in the same language as the question (Bangla or English):
Helpful Answer:"""

    prompt = ChatPromptTemplate.from_template(template)

    chain = (
        {
            "context": retriever | (lambda docs: "\n\n".join(
                f"[{i+1}] {doc.page_content}" for i, doc in enumerate(docs)
            )),
            "question": RunnablePassthrough()
        }
        | prompt
        | llm
        | StrOutputParser()
    )

    return chain, retriever

# Load chain once
qa_chain, retriever = get_qa_chain()

# ────────────────────────────────────────────────────────────────
# SIDEBAR & CONTROLS
# ────────────────────────────────────────────────────────────────

with st.sidebar:
    st.header("Controls")
    
    if st.button("🗑️ Clear Chat History", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    show_sources = st.checkbox("Show source documents", value=False)

    st.caption("**Note:** যদি মডেল এরর আসে তাহলে চেষ্টা করুন: gemini-2.0-flash বা gemini-2.5-pro")

# ────────────────────────────────────────────────────────────────
# CHAT HISTORY
# ────────────────────────────────────────────────────────────────

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# ────────────────────────────────────────────────────────────────
# USER INPUT
# ────────────────────────────────────────────────────────────────

if prompt := st.chat_input("Ask about company policy, leave, rules, employees... (বাংলায় বা ইংরেজিতে লিখুন)"):
    # Add user message
    st.chat_message("user").markdown(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})

    # Generate response
    with st.chat_message("assistant"):
        with st.spinner("উত্তর তৈরি হচ্ছে..."):
            try:
                answer = qa_chain.invoke(prompt)

                # Show main answer
                st.markdown(answer)

                # Optional: show sources
                if show_sources:
                    with st.expander("📄 Source documents (উৎস নথি)", expanded=False):
                        docs = retriever.invoke(prompt)
                        for i, doc in enumerate(docs, 1):
                            st.markdown(f"**Source {i}**  \n{doc.page_content[:400]}...")
                            st.caption(f"Similarity score: {doc.metadata.get('score', 'N/A')}")

                # Save to history
                st.session_state.messages.append({"role": "assistant", "content": answer})

            except Exception as e:
                st.error(
                    f"Error generating response: {str(e)}\n\n"
                    f"**সম্ভাব্য সমাধান:**\n"
                    f"1. app.py-এ model=\"gemini-2.5-flash\" চেক করুন (এটাই এখন কাজ করে)\n"
                    f"2. অথবা চেষ্টা করুন: gemini-2.0-flash / gemini-2.5-pro\n"
                    f"3. API key চেক করুন এবং নতুন করে নিন (ai.google.dev → Get API key)"
                )