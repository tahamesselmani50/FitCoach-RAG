import json

import pandas as pd
import streamlit as st

from config import ROOT, get_settings
from src.embeddings import load_model
from src.generator import GenerationError
from src.rag_pipeline import answer_question, diagnose, generate_from_diagnostic, prepare_corpus

st.set_page_config(page_title="FitCoach AI | RAG", page_icon="🏋️", layout="wide")
st.html("<style>" + (ROOT / "assets/style.css").read_text(encoding="utf-8") + "</style>")

PAGES = ["Accueil", "Assistant", "Bibliothèque scientifique", "Diagnostic RAG", "Évaluation"]
LOGO = """<span class="fit-brand"><svg width="34" height="34" viewBox="0 0 36 36"
aria-hidden="true"><rect width="36" height="36" rx="9" fill="#a3e635"/><path
d="M8 14v8m4-11v14m0-7h10m0-7v14m4-11v6m2 6 3 3"
stroke="#0b0f0c" stroke-width="2.2" stroke-linecap="round"/><circle cx="26" cy="24" r="4"
fill="#a3e635" stroke="#0b0f0c" stroke-width="2"/></svg> FitCoach AI</span>"""

def go(page):
    st.session_state.page = page

@st.cache_resource(show_spinner="Préparation du corpus, de l’index et du modèle…")
def resources(embedding_model, chunk_size, chunk_overlap):
    load_model(embedding_model)
    return prepare_corpus(get_settings())

def read_results():
    path = ROOT / "evaluation/results.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else []

def render_response(result):
    display = result["answer"]
    for source in result["sources"]:
        label = source["citation"]
        display = display.replace(f"[{label}]", f'[{label}, p. {source["original_page_number"]}]({source["source_url"]})')
    st.markdown(display)
    st.caption(f'{result["total_s"]:.2f} s · {result["model"]}')
    if result["sources"]:
        st.markdown("**Sources citées**")
    for source in result["sources"]:
        with st.expander(f'{source["citation"]} · {source["document_name"]} · p. {source["original_page_number"]}'):
            st.markdown(f'[Ouvrir la page du PDF]({source["source_url"]})')
            st.write(source["text"])

def measures(documents, chunks):
    columns = st.columns(3)
    for col, title, value in zip(columns, ("Documents", "Pages indexées", "Passages"),
                                 (len(documents), sum(len(d["pages"]) for d in documents), len(chunks))):
        col.metric(title, value)

def home(documents, chunks, settings):
    st.html("""<div class="fit-hero"><div class="fit-eyebrow">Assistant scientifique</div>
    <h1>Train smarter.<br>Eat better.<br>Recover stronger.</h1>
    <p>Posez une question sur l’entraînement, la nutrition ou la récupération et consultez les pages scientifiques qui étayent la réponse.</p></div>""")
    st.button("Ouvrir l’assistant", type="primary", on_click=go, args=("Assistant",))
    measures(documents, chunks)
    st.subheader("Explorer les thèmes")
    topics = [("Musculation", "Renforcement, volume et hypertrophie."),
              ("Nutrition", "Protéines et synthèse musculaire."),
              ("Récupération", "Sommeil et fatigue après l’effort."),
              ("Gestion du poids", "Activité physique et repères généraux.")]
    for col, (name, copy) in zip(st.columns(4), topics):
        col.html(f'<div class="fit-topic"><strong>{name}</strong><small>{copy}</small></div>')
    st.divider()
    st.caption(f'Index FAISS chargé · Groq / {settings.model} · {st.session_state.get("api_status", "Connexion à vérifier dans cette session")}')
    if st.button("Vérifier la connexion Groq"):
        from groq import Groq, APIError
        if not settings.api_key or settings.api_key == "gsk_votre_cle":
            st.session_state.api_status = "Clé Groq à configurer"
        else:
            try:
                models = Groq(api_key=settings.api_key, timeout=10, max_retries=0).models.list().data
                st.session_state.api_status = ("Connexion vérifiée et modèle actif" if
                    any(m.id == settings.model and m.active for m in models) else "Modèle absent du catalogue")
            except APIError:
                st.session_state.api_status = "Connexion ou authentification indisponible"
        st.rerun()
    st.caption("Usage éducatif. Pour un avis adapté à votre situation, consultez un professionnel qualifié.")

def coach(index, chunks, settings):
    title, action = st.columns([3, 1], vertical_alignment="center")
    title.title("Assistant")
    history = st.session_state.setdefault("history", [])
    if action.button("Nouvelle conversation"):
        history.clear()
        st.rerun()
    suggested = None
    if not history:
        st.markdown("Posez une question en français ou en anglais. Chaque réponse s’appuie sur des passages du corpus.")
        for question in (
            "Quel est le rôle des protéines après la musculation ?",
            "Comment le sommeil contribue-t-il à la récupération ?",
            "Quelle est la fréquence minimale hebdomadaire de renforcement musculaire recommandée aux adultes ?",
            "Quel rôle joue l’activité physique dans la gestion du poids ?",
        ):
            if st.button(question):
                suggested = question
    for question, result in history:
        with st.chat_message("user"):
            st.text(question)
        with st.chat_message("assistant"):
            render_response(result)
    question = st.chat_input("Votre question documentaire", max_chars=1000) or suggested
    if question:
        with st.chat_message("user"):
            st.text(question)
        with st.chat_message("assistant"):
            try:
                with st.spinner("Recherche des passages et génération de la réponse…"):
                    result = answer_question(question, index, chunks, settings)
            except (GenerationError, ValueError) as exc:
                st.error(str(exc))
            else:
                history.append((question, result))
                st.session_state.last_result = result
                st.session_state.api_status = "Génération vérifiée"
                st.rerun()

def library(documents, chunks):
    st.title("Bibliothèque scientifique")
    measures(documents, chunks)
    for doc in documents:
        with st.container(border=True):
            st.subheader(doc["title"])
            st.caption(f'{doc["author"]} · {doc["year"]} · PDF · {len(doc["pages"])} / {doc["page_count"]} pages indexées')
            st.write(doc["description"])
            st.caption(doc["license"])
            st.link_button("Consulter la source officielle", doc["url"])
    st.subheader("Lire un extrait")
    d = st.selectbox("Document", documents, format_func=lambda item: item["title"])
    p = st.selectbox("Page du PDF", d["pages"], format_func=lambda item: str(item["page_number"]))
    st.text(p["clean"])

def lab(documents, index, chunks, stats, settings):
    st.title("Diagnostic RAG")
    st.caption("Loading → Parsing → Chunking → Embeddings → Indexing → Retrieval → Context Augmentation → Generation")
    name = st.radio("Étape à inspecter", ["Corpus", "Prétraitement", "Chunks", "Indexation", "Retrieval", "Génération"],
                    horizontal=True)
    if name == "Corpus":
        st.subheader("Documents chargés")
        st.table(pd.DataFrame([{"Document": d["title"], "Format": d["format"], "Pages PDF": d["page_count"],
           "Pages utilisées": len(d["pages"]), "Taille (Kio)": round(d["bytes"] / 1024), "Statut": d["status"]}
          for d in documents]).set_index("Document"))
        return
    if name == "Prétraitement":
        st.subheader("Extraction et nettoyage")
        doc = st.selectbox("Document", documents, format_func=lambda d: d["title"])
        page = st.selectbox("Page originale", doc["pages"], format_func=lambda p: str(p["original_page_number"]))
        a, b = st.columns(2)
        a.caption("Texte brut")
        a.code(page["raw"], language=None, height=360, wrap_lines=True)
        b.caption("Texte nettoyé")
        b.code(page["clean"], language=None, height=360, wrap_lines=True)
        return
    if name == "Chunks":
        st.subheader(f"{len(chunks)} passages")
        st.caption(f'Découpage de {settings.chunk_size} caractères · Chevauchement cible {settings.chunk_overlap}')
        a, b = st.columns(2)
        defaults = [next((i for i, c in enumerate(chunks) if c["chunk_id"] == chunk_id), fallback)
                    for chunk_id, fallback in (("protein-p1-3", 0), ("activity-p1-1", min(1, len(chunks) - 1)))]
        for i, col in enumerate((a, b)):
            c = col.selectbox(f"Passage {i+1}", chunks, index=defaults[i], format_func=lambda x: x["chunk_id"])
            col.markdown(f'**{c["chunk_id"]}** · Page {c["original_page_number"]} · {c["character_count"]} caractères')
            col.write(" ".join(c["text"].splitlines()))
            col.caption(c["document_name"])
            col.markdown(f'Identifiant du document **{c["document_id"]}** · [PDF, page originale]({c["source_url"]})')
            with col.expander("Métadonnées"):
                st.json({k: v for k, v in c.items() if k != "text"})
        return
    if name == "Indexation":
        st.subheader("Embeddings et index FAISS")
        st.code(settings.embedding_model, language=None)
        a, b, c = st.columns(3)
        a.metric("Vecteurs", index.ntotal)
        b.metric("Dimension", index.d)
        c.metric("Temps des embeddings", f'{stats["embedding_s"]:.2f} s')
        st.write(f'**Matrice {stats["shape"]}** · {type(index).__name__} · similarité cosinus avec vecteurs normalisés')
        return
    if name == "Retrieval":
        with st.form("diagnostic_form"):
            question = st.text_input("Question analysée", value=st.session_state.get("diag_question", ""), max_chars=1000)
            top_k = st.slider("Top-k", 1, 10, min(settings.top_k, 10))
            submitted = st.form_submit_button("Rechercher les passages", type="primary")
        if submitted:
            try:
                st.session_state.diagnostic = diagnose(question, index, chunks, settings, top_k)
                st.session_state.diag_question = question
            except ValueError as exc:
                st.error(str(exc))
    run = st.session_state.get("diagnostic")
    if name == "Retrieval" and run:
        st.subheader(run["question"])
        st.caption(f'{len(run["retrieved"])} passages · {run["retrieval_s"]:.3f} s · Similarité cosinus')
        table = pd.DataFrame([{"Rang": c["citation"], "Source": c["document_name"],
                              "Page": c["original_page_number"], "Similarité": round(c["score"], 4)}
                             for c in run["retrieved"]])
        st.table(table.set_index("Rang"))
        st.bar_chart(table, x="Rang", y="Similarité", color="#A3E635", height=155)
        for c in run["retrieved"]:
            with st.expander(f'{c["citation"]} · {c["document_name"]} · p. {c["original_page_number"]}'):
                st.write(c["text"])
                st.link_button("Page originale", c["source_url"])
    if name == "Génération":
        if run and st.button("Générer avec ces passages", type="primary"):
            try:
                with st.spinner("Génération Groq…"):
                    st.session_state.last_result = generate_from_diagnostic(run, settings)
                    st.session_state.api_status = "Génération vérifiée"
            except GenerationError as exc:
                st.error(str(exc))
        record = st.session_state.get("last_result")
        if record and run and record["messages"] != run["messages"]:
            record = None
        if record:
            st.subheader(record["question"])
            with st.container(border=True):
                render_response(record)
            st.caption(f'Retrieval {record["retrieval_s"]:.3f} s · Génération {record["generation_s"]:.3f} s')
            if record["usage"]:
                usage = record["usage"]
                st.caption(f'Tokens · Entrée {usage["prompt_tokens"]} · Sortie {usage["completion_tokens"]} · Total {usage["total_tokens"]}')
        selected = record or run
        if selected:
            with st.expander("Prompt final" if record else "Aperçu du prompt"):
                st.json(selected["messages"])

def evaluation():
    st.title("Évaluation")
    rows = read_results()
    if not rows:
        st.info("Les cinq résultats seront affichés après l’exécution de python -m scripts.evaluate.")
        return
    a, b, c = st.columns(3)
    a.metric("Scénarios exécutés", len(rows))
    b.metric("Sources correctes", sum(r.get("sources_correct") == "Oui" for r in rows))
    times = {r["id"]: r["total_s"] for r in rows if "total_s" in r}
    c.metric("Temps moyen", f"{sum(times.values())/len(times):.2f} s" if times else "Indisponible")
    if times:
        st.bar_chart(pd.DataFrame.from_dict(times, orient="index", columns=["Secondes"]), color="#A3E635", height=170)
    for row in rows:
        with st.expander(f'{row["id"]} · {row["type"]} · {row["question"]}'):
            st.markdown("**Attendu**")
            st.write(row["expected"])
            st.write("Pages attendues", row["expected_pages"] + row.get("alternate_pages", []))
            if "answer" in row:
                st.markdown("**Réponse générée**")
                render_response(row)
            else:
                st.error(row["error"])
            st.caption(f'Retrieval {row["relevance"]} · Sources correctes {row["sources_correct"]}')
            st.write(row["analysis"])
    csv = ROOT / "evaluation/results.csv"
    if csv.exists():
        st.download_button("Exporter les résultats CSV", csv.read_bytes(), "fitcoach-evaluation.csv", "text/csv")

with st.sidebar:
    st.html(LOGO)
    st.caption("Entraînement · Nutrition · Récupération")
    st.divider()
    st.radio("Navigation", PAGES, key="page", label_visibility="collapsed")

page = st.session_state.page
if page == "Évaluation":
    evaluation()
else:
    try:
        settings = get_settings()
        docs, index, chunks, stats = resources(settings.embedding_model, settings.chunk_size, settings.chunk_overlap)
    except (OSError, ValueError, RuntimeError) as exc:
        st.error(f"Impossible de préparer le corpus. {exc}")
        st.stop()
    if page == "Accueil":
        home(docs, chunks, settings)
    elif page == "Assistant":
        coach(index, chunks, settings)
    elif page == "Bibliothèque scientifique":
        library(docs, chunks)
    else:
        lab(docs, index, chunks, stats, settings)
