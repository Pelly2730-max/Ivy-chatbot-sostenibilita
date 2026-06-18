import streamlit as st
import pdfplumber

# Langchain
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser

# Monitoraggio token
from langchain_community.callbacks.manager import get_openai_callback

# Configurazione del Budget Massimo di Token
TOKEN_BUDGET = 1000

# Inizializzazione degli stati della sessione
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "user_cluster" not in st.session_state:
    st.session_state.user_cluster = None  

if "token_rimanenti" not in st.session_state:
    st.session_state.token_rimanenti = TOKEN_BUDGET

st.header("Assistenza online sulla Sostenibilità")

with st.sidebar:
    st.title("Il mio documento")
    documento = st.file_uploader("Carica il tuo PDF qui", type=["pdf"])
    st.write("---")
    
    # Monitoraggio Token sempre visibile nella Sidebar
    st.subheader("🛡️ Token Guard Status")
    if st.session_state.token_rimanenti > 0:
        st.metric(label="Token Disponibili", value=st.session_state.token_rimanenti)
    else:
        st.metric(label="Token Disponibili", value=0, delta="-BUDGET ESAURITO", delta_color="inverse")

# ---------------------------------------------------------------------------------
# SPOSTAMENTO STRATEGICO: IL RAG PARTE SUBITO APPENA CARICHI IL FILE (BACKGROUND)
# ---------------------------------------------------------------------------------
if documento is not None:
    if "vettori" not in st.session_state:
        with pdfplumber.open(documento) as pdf:
            st.write(f"Pagine totali: {len(pdf.pages)} - Comincio la scansione...")
            testo = ""
            for pagina in pdf.pages:
                testo = testo + pagina.extract_text() + "\n"
        
        taglierina = RecursiveCharacterTextSplitter(
            separators=["\n\n", "\n", ". ", " "],
            chunk_size=1000,
            chunk_overlap=200)
        
        frammenti = taglierina.split_text(testo)
        
        embeddings = OpenAIEmbeddings(
            model="text-embedding-3-small",
            openai_api_key=st.secrets["OPENAI_API_KEY"])
        
        st.session_state.vettori = FAISS.from_texts(frammenti, embedding=embeddings)
        st.success("✅ Documento pronto e indicizzato in background!")

# ---------------------------------------------------------------------------------
# FASE 1: PROFILAZIONE UTENTE (Interfaccia principale)
# ---------------------------------------------------------------------------------
if st.session_state.user_cluster is None:
    st.subheader("Benvenuto! Prima di iniziare, rispondi a questa domanda:")
    st.markdown("🚀 Se oggi dovessi scegliere di adottare una nuova abitudine green in casa (es. ridurre i consumi o sprecare meno), cosa ti spingerebbe davvero a farlo?")
    
    col1, col2 = st.columns(2)
    with col1:
        if st.button("A) Risparmio economico chiaro e dati certi che dimostrano l'efficacia.", use_container_width=True):
            st.session_state.user_cluster = "cluster_0"  # Il Pragmatico
            st.rerun()
        if st.button("B) È la cosa giusta per il pianeta, anche a costo di un piccolo disagio.", use_container_width=True):
            st.session_state.user_cluster = "cluster_1"  # L'Idealista
            st.rerun()
    with col2:
        if st.button("C) Se l'azione è automatica/facile e non stravolge la mia routine.", use_container_width=True):
            st.session_state.user_cluster = "cluster_2"  # L'Indifferente
            st.rerun()
        if st.button("D) Sono scettico sulla tecnologia smart, agisco solo per evitare sprechi inutili.", use_container_width=True):
            st.session_state.user_cluster = "cluster_3"  # Lo Scettico
            st.rerun()

# ---------------------------------------------------------------------------------
# FASE 2: CHATBOT DIRETTO (Si sblocca istantaneamente dopo il click)
# ---------------------------------------------------------------------------------
else:
    with st.sidebar:
        st.success(f"Profilo Utente Rilevato: {st.session_state.user_cluster.upper()}")
        if st.button("Resetta Profilo"):
            st.session_state.user_cluster = None
            st.session_state.chat_history = []
            st.session_state.token_rimanenti = TOKEN_BUDGET  
            st.rerun()

    # Se l'utente ha cliccato ma non ha ancora caricato il PDF, lo avvisiamo
    if "vettori" not in st.session_state:
        st.warning("👈 Per iniziare a conversare, carica il PDF sulla sostenibilità nel menu laterale.")
    else:
        # Se i token sono finiti, disabilitiamo l'input
        if st.session_state.token_rimanenti <= 0:
            st.error("🛑 Servizio interrotto: Hai esaurito il budget di token stabilito per questa sessione d'esame.")
            domanda_utente = st.text_input("Fai una domanda sul documento caricato:", disabled=True, placeholder="Chat bloccata - Token Esauriti")
        else:
            domanda_utente = st.text_input("Fai una domanda sul documento caricato:")

        def formatta_documento(documenti):
            return "\n\n".join([documento.page_content for documento in documenti])
        
        prompt = ChatPromptTemplate.from_messages([
            ("system", 
             '''Tu sei un assistente virtuale specializzato in scienze sociali computazionali, mutamento comportamentale e sostenibilità. Il tuo compito è utilizzare i dati estratti dal modulo RAG (conoscenza oggettiva) e tradurli in risposte personalizzate basate sulla profilazione psicometrica dell'utente.

             L'utente corrente appartiene al seguente profilo ricavato dalla matrice delle medie di KNIME: USER_CLUSTER = {user_cluster}

             Devi vincolare tassativamente il tuo Tono di Voce (ToV), la struttura sintattica e le euristiche di neuromarketing al profilo assegnato, secondo le specifiche scientifiche riportate di seguito. NON menzionare mai il nome del cluster all'utente.

             ---

             ### SPECIFICHE COGNITIVE DI COMPORTAMENTO:

             ... [Le regole dei cluster rimangono intatte] ...

             Contesto:\n{context}'''),
            ("human", "{question}")
        ])

        comparatore = st.session_state.vettori.as_retriever(search_type="mmr", search_kwargs={"k": 4})
        modello_llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.2, max_tokens=1000, openai_api_key=st.secrets["OPENAI_API_KEY"])
        recupera_cluster = RunnableLambda(lambda x: st.session_state.user_cluster)
        
        catena = (
            {
                "context": comparatore | formatta_documento, 
                "question": RunnablePassthrough(),
                "user_cluster": recupera_cluster
            }
            | prompt | modello_llm | StrOutputParser()
        )
        
        if domanda_utente and st.session_state.token_rimanenti > 0:
            st.session_state.chat_history.append(f"Utente: {domanda_utente}")
            with get_openai_callback() as cb:
                risposta = catena.invoke(domanda_utente)
                token_spesi = cb.total_tokens
            st.session_state.token_rimanenti -= token_spesi
            st.session_state.chat_history.append(f"Bot: {risposta}")
            st.rerun()  
        
        for msg in st.session_state.chat_history:
            st.write(msg)