# 🧠 Local RAG Document Assistant

Aplikacja w języku Python implementująca system **Retrieval-Augmented Generation (RAG)**. Program pozwala na analizę i "rozmowę" z dowolnym dokumentem PDF, wykorzystując nowoczesny stack technologiczny AI.

## 🛠 Technologie
* **Python 3**
* **LangChain** - orkiestracja logiki AI.
* **HuggingFace (all-MiniLM-L6-v2)** - lokalne osadzenia (embeddings) działające na maszynie bez wysyłania danych na zewnątrz.
* **ChromaDB** - lokalna, wektorowa baza danych.
* **Groq API (Llama 3.1)** - błyskawiczny i darmowy model LLM do generowania odpowiedzi.

## 🚀 Jak uruchomić projekt lokalnie?

1. Sklonuj repozytorium:
```bash
git clone https://github.com/florep17/RAG-PDF-Assistant.git
cd Projekt_RAG