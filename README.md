# 📘 Evrenin Dokusu – RAG Chatbot

Stephen Hawking'in **Evrenin Dokusu** kitabı üzerine kurulmuş,  
yalnızca kitap içeriğine dayanarak cevap veren bir **RAG (Retrieval-Augmented Generation)** chatbotu.

Uygulama:
- PDF → parçalara bölünür
- Vektör veritabanına (ChromaDB) eklenir
- Kullanıcı soruları yalnızca bu bağlamdan cevaplanır
- Streamlit arayüzü ile etkileşim sağlanır

---

## 🚀 Özellikler
- 📄 PDF tabanlı bilgi alma
- 🧠 RAG mimarisi
- 🔍 Semantic search (HuggingFace embeddings)
- 💬 Streamlit sohbet arayüzü
- ❌ Halüsinasyon yok (kitapta yoksa söyler)

---

## 🖼️ Demo / Ekran Görüntüsü

Aşağıda çalışan uygulamadan bir ekran görüntüsü:

![Demo](assets/demo.png)

---

## 🗂️ Proje Yapısı

```text
evrenin-dokusu-rag/
├── app/
│   └── streamlit_app.py
├── data/
│   └── evrenindokusu.pdf
├── models/
├── chroma/              # (gitignore’da)
├── .env                 # (gitignore’da)
├── requirements.txt
├── README.md
