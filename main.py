import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_groq import ChatGroq
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate

# ==========================================
# 0. KONFIGURACJA I BEZPIECZEŃSTWO
# ==========================================
# Ładujemy zmienne z naszego ukrytego pliku .env
load_dotenv()

# Sprawdzamy, czy klucz na pewno się załadował
if not os.getenv("GROQ_API_KEY"):
    raise ValueError("Brak klucza! Upewnij się, że masz plik .env z wpisanym GROQ_API_KEY.")

print("Klucz załadowany bezpiecznie. Rozpoczynam pracę systemu RAG...")

# ==========================================
# 1. WCZYTANIE I POCIĘCIE DOKUMENTU (Data Ingestion)
# ==========================================
# Wczytujemy plik PDF (upewnij się, że masz plik o nazwie dokument.pdf w tym samym folderze)
loader = PyPDFLoader("dokument.pdf")
dokumenty = loader.load()

# Modele AI mają limit tekstu, który mogą "przeczytać" na raz.
# Dlatego tniemy cały PDF na mniejsze kawałki (tzw. chunks) po 1000 znaków.
# "overlap" oznacza, że kawałki na siebie nachodzą, żeby nie uciąć zdania w połowie.
text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
pociete_fragmenty = text_splitter.split_documents(dokumenty)
print(f"Pocięto dokument na {len(pociete_fragmenty)} fragmentów.")

# ==========================================
# 2. BAZA WEKTOROWA (Embeddings & Vector Store)
# ==========================================
# Używamy małego, darmowego modelu, który zamienia tekst na ciągi liczb (wektory).
# Działa to lokalnie na Twoim Macu.
model_embeddingowy = HuggingFaceEmbeddings(model_name="paraphrase-multilingual-MiniLM-L12-v2")

# Tworzymy bazę danych Chroma i zapisujemy w niej nasze wektory.
# Dzięki temu system będzie wiedział, gdzie szukać odpowiedzi.
baza_wektorowa = Chroma.from_documents(pociete_fragmenty, model_embeddingowy)

# Tworzymy tzw. "Retriever" - mechanizm, który będzie wyciągał 3 najbardziej pasujące fragmenty do pytania.
retriever = baza_wektorowa.as_retriever(search_kwargs={"k": 3})

# ==========================================
# 3. KONFIGURACJA MODELU JĘZYKOWEGO (LLM)
# ==========================================
# Podpinamy darmowy model Llama 3 przez API Groq
llm = ChatGroq(model_name="llama-3.1-8b-instant", temperature=0)

# ==========================================
# 4. TWORZENIE LOGIKI (Chain)
# ==========================================
# Mówimy modelowi, jak ma się zachowywać. To jest tzw. System Prompt.
system_prompt = (
    "Jesteś pomocnym asystentem. Odpowiedz na pytanie użytkownika korzystając TYLKO "
    "z dostarczonego kontekstu. Jeśli w kontekście nie ma informacji potrzebnych do "
    "odpowiedzi, napisz dokładnie te słowa: 'Niestety, nie znalazłem informacji na ten temat w dokumencie.' "
    "Nie zmyślaj i nie dodawaj wiedzy spoza kontekstu.\n\n"
    "Kontekst: {context}"
)

# Tworzymy szablon zapytania
prompt = ChatPromptTemplate.from_messages([
    ("system", system_prompt),
    ("human", "{input}"),
])

# Łączymy model LLM z naszym promptem (instrukcją)
question_answer_chain = create_stuff_documents_chain(llm, prompt)

# Łączymy wyszukiwarkę (retriever) z modelem generującym odpowiedź
rag_chain = create_retrieval_chain(retriever, question_answer_chain)

# ==========================================
# 5. TESTOWANIE W TERMINALU
# ==========================================
print("\nSystem gotowy! Zadaj pytanie dotyczące dokumentu (wpisz 'wyjscie' aby zakończyć).")

while True:
    pytanie = input("\nTwoje pytanie: ")
    if pytanie.lower() == 'wyjscie':
        break
        
    # --- NOWA CZĘŚĆ (DEBUGOWANIE) ---
    # Podglądamy, co fizycznie znalazła nasza wyszukiwarka w PDFie
    znalezione_dokumenty = retriever.invoke(pytanie)
    print("\n[DEBUG] --- Znalazłem te 3 fragmenty w PDF: ---")
    for i, doc in enumerate(znalezione_dokumenty):
        # Wypisujemy pierwsze 200 znaków każdego znalezionego fragmentu
        print(f"Fragment {i+1}: {doc.page_content[:200]}...")
    print("----------------------------------------------")
    # -------------------------------
        
    # Wysyłamy zapytanie do naszego systemu
    odpowiedz = rag_chain.invoke({"input": pytanie})
    
    print("\n--- Odpowiedź AI ---")
    print(odpowiedz["answer"])
    print("--------------------")