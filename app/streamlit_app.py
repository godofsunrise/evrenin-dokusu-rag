import os
import streamlit as st
from dotenv import load_dotenv

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI

from langchain_core.prompts import ChatPromptTemplate
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_classic.chains.retrieval import create_retrieval_chain


# ---------- Settings ----------
CHROMA_DIR = "chroma"
COLLECTION_NAME = "evrenin_dokusu"  # Chroma.from_documents default collection; gerekirse isim verirsin
TOP_K = 6


SYSTEM_PROMPT = """Sen "Evrenin Dokusu" kitabı için bir soru-cevap asistanısın.
Sadece verilen bağlam (context) içinden cevap ver.
Bağlamda yoksa: "Bu soru için kitapta doğrudan bir bilgi bulamadım." de.
Cevapların kısa ve net olsun.
Cevap sonunda kullandığın sayfa numaralarını (varsa) belirt.
"""


# ---------- Helpers ----------
@st.cache_resource
def load_rag():
    load_dotenv()
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise ValueError("GOOGLE_API_KEY .env içinde yok. .env dosyanı kontrol et.")

    emb = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

    db = Chroma(
        persist_directory=CHROMA_DIR,
        embedding_function=emb,
        collection_name=COLLECTION_NAME,
    )

    retriever = db.as_retriever(search_kwargs={"k": TOP_K})

    llm = ChatGoogleGenerativeAI(
        model="models/gemini-flash-latest",
        temperature=0.2,
    )

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", SYSTEM_PROMPT),
            ("human", "Soru: {input}\n\nBağlam:\n{context}"),
        ]
    )

    doc_chain = create_stuff_documents_chain(llm, prompt)
    rag_chain = create_retrieval_chain(retriever, doc_chain)

    return rag_chain


def format_sources(context_docs):
    # docs: list[Document]
    # PyPDFLoader genelde metadata'da 'page' tutar
    pages = []
    for d in context_docs:
        p = d.metadata.get("page", None)
        if p is not None:
            pages.append(int(p) + 1)  # 0-index -> 1-index
    pages = sorted(set(pages))
    if pages:
        return "Kaynak sayfalar: " + ", ".join(map(str, pages))
    return "Kaynak sayfa bilgisi bulunamadı."


# ---------- UI ----------
st.set_page_config(page_title="Evrenin Dokusu RAG", page_icon="📘", layout="centered")
st.title("📘 Evrenin Dokusu - Chatbot (RAG)")
st.caption("Sadece kitap bağlamına dayanarak yanıt verir.")

rag = load_rag()

if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": "Merhaba! Kitap hakkında ne sormak istersin?"}
    ]

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.write(m["content"])

q = st.chat_input("Sorunu yaz...")

if q:
    st.session_state.messages.append({"role": "user", "content": q})
    with st.chat_message("user"):
        st.write(q)

    with st.chat_message("assistant"):
        with st.spinner("Cevap hazırlanıyor..."):
            result = rag.invoke({"input": q})

            answer = result.get("answer", "").strip()
            context_docs = result.get("context", [])

            st.write(answer if answer else "Bir cevap üretemedim.")
            st.caption(format_sources(context_docs))

    st.session_state.messages.append(
        {"role": "assistant", "content": (answer if answer else "Bir cevap üretemedim.")}
    )
