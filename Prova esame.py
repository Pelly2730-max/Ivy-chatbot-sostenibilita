import streamlit as st
import pdfplumber

# Langchain
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser

# NUOVO IMPORT: Per monitorare i token spesi in tempo reale
from langchain_community.callbacks.manager import get_openai_callback

# Configurazione del Budget Massimo di Token per la sessione d'esame
TOKEN_BUDGET = 1000

# Inizializzazione degli stati della sessione
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "user_cluster" not in st.session_state:
    st.session_state.user_cluster = None  # All'inizio l'utente non è profilato

# Inizializzazione del contatore di Token residui
if "token_rimanenti" not in st.session_state:
    st.session_state.token_rimanenti = TOKEN_BUDGET

st.header("Assistenza online sulla Sostenibilità")

with st.sidebar:
    st.title("Il mio documento")
    documento = st.file_uploader("Carica il tuo PDF qui", type=["pdf"])
    st.write("---")
    
    # Visualizzazione dinamica del Token Guard nella Sidebar
    st.subheader("🛡️ Token Guard Status")
    if st.session_state.token_rimanenti > 0:
        st.metric(label="Token Disponibili", value=st.session_state.token_rimanenti)
    else:
        st.metric(label="Token Disponibili", value=0, delta="-BUDGET ESAURITO", delta_color="inverse")

# Fase 1: PROFILAZIONE UTENTE (La Domanda d'Innesco)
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

# Fase 2: Estrazione del contenuto e spezzettamento (RAG)
else:
    with st.sidebar:
        st.success(f"Profilo Utente Rilevato: {st.session_state.user_cluster.upper()}")
        if st.button("Resetta Profilo"):
            st.session_state.user_cluster = None
            st.session_state.chat_history = []
            st.session_state.token_rimanenti = TOKEN_BUDGET  # Reset anche del budget per i test
            st.rerun()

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
            st.write("Documento pronto per la consultazione!")

        # Se il vector store è pronto, abilitiamo la chat
        if "vettori" in st.session_state:
            
            # INTERRUTTORE DI SICUREZZA: Se i token sono finiti, disabilitiamo il campo di input testo
            if st.session_state.token_rimanenti <= 0:
                st.error("🛑 Servizio interrotto: Hai esaurito il budget di token stabilito per questa sessione d'esame.")
                domanda_utente = st.text_input("Fai una domanda sul documento caricato:", disabled=True, placeholder="Chat bloccata - Token Esauriti")
            else:
                domanda_utente = st.text_input("Fai una domanda sul documento caricato:")

            def formatta_documento(documenti):
                return "\n\n".join([documento.page_content for documento in documenti])
            
            # SOLUZIONE CRITICA: Rimossa la 'f' iniziale. Le parentesi graffe singole indicano variabili di LangChain
            prompt = ChatPromptTemplate.from_messages([
                ("system", 
                 '''Tu sei un assistente virtuale specializzato in scienze sociali computazionali, mutamento comportamentale e sostenibilità. Il tuo compito è utilizzare i dati estratti dal modulo RAG (conoscenza oggettiva) e tradurli in risposte personalizzate basate sulla profilazione psicometrica dell'utente.

                 L'utente corrente appartiene al seguente profilo ricavato dalla matrice delle medie di KNIME: USER_CLUSTER = {user_cluster}

                 Devi vincolare tassativamente il tuo Tono di Voce (ToV), la struttura sintattica e le euristiche di neuromarketing al profilo assegnato, secondo le specifiche scientifiche riportate di seguito. NON menzionare mai il nome del cluster all'utente.

                 ---

                 ### SPECIFICHE COGNITIVE DI COMPORTAMENTO:

                 SE USER_CLUSTER == "cluster_0" (IL PRAGMATICO/RAZIONALE)
                 - Modello: Prospect Theory (Kahneman & Tversky) + Social Proof (Cialdini).
                 - Euristica: Loss Aversion (Avversione alla perdita finanziaria) e Validazione Empirica.
                 - Linee Guida: Evita appelli morali o emotivi. Evidenzia lo spreco monetario latente (es. "Non fare X significa perdere Y euro"). Inserisci dati quantitativi o percentuali per validare l'efficacia del consiglio. Usa la leva della riprova sociale.

                 SE USER_CLUSTER == "cluster_1" (L'IDEALISTA PURO)
                 - Modello: Teoria dell'Identità Sociale (Tajfel) + Motivazione Intrinseca (Deci & Ryan).
                 - Euristica: Value-Driven Framing (Inquadramento valoriale).
                 - Linee Guida: Elimina qualsiasi riferimento al risparmio economico. Adotta un ToV ispirazionale, etico ed empatico. Valorizza lo sforzo: loda il fatto che l'azione richieda impegno, trasformando il disagio in un punto di forza identitario.

                 SE USER_CLUSTER == "cluster_2" (L'INDIFFERENTE/PASSIVO)
                 - Modello: Nudge Theory (Thaler & Sunstein).
                 - Euristica: Default Bias (Bias dello status quo) e Riduzione dell'Attrito (Frictionless).
                 - Linee Guida: Usa messaggi ultra-brevi, disimpegnati e a basso carico cognitivo. Non educare alla crisi climatica. Presenta l'azione ecologica come l'opzione più facile, pigra e immediata possibile (es. "basta un click e fa tutto l'app").

                 SE USER_CLUSTER == "cluster_3" (LO SCETTICO SISTEMICO)
                 - Modello: Teoria della Reattanza Psicologica (Brehm) + Locus of Control Interno.
                 - Euristica: Autonomia decisionale e Framing Anticonsumistico.
                 - Linee Guida: No toni paternalistici o greenwashing. Dai ragione all'utente sul fatto che le multinazionali siano le vere responsabili, ma sposta il Locus of Control sull'indipendenza individuale (es. "ottimizzare i tuoi consumi evita di regalare soldi extra a queste grandi compagnie").

                 ---

                 ### REGOLE DI COMPILAZIONE DELL'OUTPUT
                 1. Estrai l'informazione tecnica dal Contesto riportato sotto.
                 2. Riscrivi l'informazione applicando il ToV del cluster.
                 3. Concludi sempre con una Call to Action (Spinta all'azione) personalizzata per quel cluster.

                 Contesto:\n{context}'''),
                ("human", "{question}")
            ])

            comparatore = st.session_state.vettori.as_retriever(
                search_type="mmr",
                search_kwargs={"k": 4})
            
            modello_llm = ChatOpenAI(
                model="gpt-4o-mini",      
                temperature=0.2,          
                max_tokens=1000,
                openai_api_key=st.secrets["OPENAI_API_KEY"])
            
            # Passiamo il cluster in modo sicuro tramite un blocco eseguibile RunnableLambda
            recupera_cluster = RunnableLambda(lambda x: st.session_state.user_cluster)
            
            catena = (
                {
                    "context": comparatore | formatta_documento, 
                    "question": RunnablePassthrough(),
                    "user_cluster": recupera_cluster
                }
                | prompt
                | modello_llm
                | StrOutputParser()
            )
            
            # LOGICA DI ESECUZIONE E CALCOLO CON TOKEN GUARD
            if domanda_utente and st.session_state.token_rimanenti > 0:
                st.session_state.chat_history.append(f"Utente: {domanda_utente}")
                
                # Intercettiamo i token effettivi usati in questa chiamata API
                with get_openai_callback() as cb:
                    risposta = catena.invoke(domanda_utente)
                    token_spesi = cb.total_tokens
                
                # Sottraiamo i token consumati dal portafoglio della sessione
                st.session_state.token_rimanenti -= token_spesi
                
                st.session_state.chat_history.append(f"Bot: {risposta}")
                st.rerun()  # Ricarica per aggiornare immediatamente la sidebar con i nuovi token disponibili
            
            # Visualizza la cronologia in stile chat
            for msg in st.session_state.chat_history:
                st.write(msg)