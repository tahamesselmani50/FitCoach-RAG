# FitCoach AI

<img src="assets/logo.svg" alt="Logo FitCoach AI" width="44">

**Train smarter. Eat better. Recover stronger.**

FitCoach RAG est un assistant documentaire sur la musculation, la nutrition sportive, le sommeil et la récupération. Il répond aux questions saisies en français ou en anglais. Par défaut, la réponse est en français. Chaque citation ouvre la page du PDF dont est issu le passage. L’application est destinée à un usage éducatif général.

## Application

- **Accueil** — mesures du corpus et vérification du modèle Groq.
- **Assistant** — saisie, suggestions, historique de session, passages et citations.
- **Bibliothèque scientifique** — références, périmètre des pages indexées et extraits.
- **Diagnostic RAG** — texte brut et nettoyé, inspection des chunks, index, recherche sans appel Groq et prompt de génération.
- **Évaluation** — cinq cas relus, mesures et export CSV.

![Interface avec réponse et citation](screenshots/07_interface.png)

## Installation sur Windows

L’environnement testé utilise Python **3.14.3**. Exécuter les commandes depuis la racine du dépôt dans PowerShell.

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Dans `.env`, remplacer la valeur fictive de `GROQ_API_KEY` par une clé Groq Cloud. Le modèle utilisé lors des essais est `openai/gpt-oss-20b`. Le bouton **Vérifier la connexion Groq** vérifie sa présence dans le catalogue. Le téléchargement de documents et la recherche vectorielle n’appellent pas le LLM.

```powershell
.\.venv\Scripts\python.exe -m scripts.download_corpus
.\.venv\Scripts\python.exe -m scripts.build_index
.\.venv\Scripts\python.exe -m streamlit run app.py --server.headless true
```

Ouvrir [l’application locale](http://localhost:8501). La première construction télécharge le modèle d’embedding multilingue depuis Hugging Face. Les PDF sont vérifiés par SHA-256. L’index local est régénéré quand le corpus, le modèle ou les paramètres de découpage changent.

## Pipeline et traçabilité

```mermaid
flowchart LR
  A["1. Loading"] --> B["2. Parsing & Preprocessing"]
  B --> C["3. Chunking & Metadata"]
  C --> D["4. Embeddings"]
  D --> E["5. Indexing & Storage"]
  E --> F["6. Retrieval"]
  F --> G["7. Context Augmentation"]
  G --> H["8. Answer Generation"]
```

| Étape | Implémentation | Choix |
| --- | --- | --- |
| Loading | `src/loader.py` · `load_documents()` | Manifeste JSON et validation des fichiers |
| Parsing et préparation | `src/loader.py` · `extract_text()`, `src/preprocessing.py` · `clean_text()` | PyMuPDF par page et par bloc |
| Chunking et métadonnées | `src/chunking.py` · `create_chunks()` | LangChain, 800 caractères et chevauchement cible de 150 |
| Embeddings | `src/embeddings.py` · `generate_embeddings()`, `embed_query()` | Sentence Transformers local, vecteurs normalisés |
| Indexation | `src/vector_store.py` · `build_index()`, `save_index()`, `load_index()` | FAISS IndexFlatIP, index persistant validé |
| Retrieval | `src/retrieval.py` · `retrieve_chunks()` | Cosinus, Top-k de 5 par défaut |
| Augmentation | `src/prompts.py` · `build_prompt()` | Question et extraits accompagnés de leurs identifiants et pages |
| Génération | `src/generator.py` · `generate_answer()`, `validate_citations()` | Groq, réponse contextualisée et validation des références |

`src/rag_pipeline.py` orchestre `prepare_corpus()`, `diagnose()` et `answer_question()`. Le modèle d’embedding exact est `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`, avec la révision enregistrée dans le code. Si les cinq premiers passages viennent du même PDF et qu’un autre apparaît parmi les cinq suivants, le dernier passage est remplacé par le meilleur passage de cet autre PDF. Le score reste la similarité cosinus avec la question.

## Corpus

Le manifeste [sources.json](data/sources.json) fournit les auteurs, URL, conditions d’utilisation, empreintes et pages originales. Les cinq PDF sont téléchargés auprès des éditeurs. **34 pages** sont indexées.

| Source | Pages indexées |
| --- | --- |
| [International Society of Sports Nutrition Position Stand: protein and exercise](https://doi.org/10.1186/s12970-017-0177-8) | 1–7 |
| [What’s your move? — Adults](https://odphp.health.gov/sites/default/files/2019-11/PAG_MYW_Adult_FS.pdf) | 1–2 |
| [Are You at a Healthy Weight?](https://www.nhlbi.nih.gov/sites/default/files/publications/are_you_at_a_healthy_weight.pdf) | 1–5 |
| [The Sleep and Recovery Practices of Athletes](https://doi.org/10.3390/nu13041330) | 1–10 |
| [Resistance Training Recommendations to Maximize Muscle Hypertrophy](https://doi.org/10.47206/ijsc.v1i1.81) | 1, 7–11, 13, 15, 19, 21 |

## Tests, mesures et preuves

```powershell
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = '1'
.\.venv\Scripts\python.exe -m pytest -q -p no:faulthandler
.\.venv\Scripts\python.exe -m scripts.evaluate
# Avec Streamlit lancé et Chrome installé
.\.venv\Scripts\python.exe -m scripts.capture_screenshots
```

La commande Pytest ci-dessus évite une interaction entre le gestionnaire de fautes natif de Pytest et la DLL FAISS dans l’environnement Windows testé. Elle exécute les dix tests du dépôt, dont une intégration qui mesure la dimension réelle et vérifie une recherche sémantique. La génération Groq est testée séparément avec les cinq cas du tableau. Une nouvelle exécution consigne le texte brut du LLM et remet les appréciations à vérifier. Elle consomme des requêtes Groq.

**Mesures** — 266 vecteurs de dimension 384, embeddings en 2,24 s sur CPU. Dix tests automatisés réussis. Les cinq scénarios ont été exécutés avec Groq, en **0,62 à 1,16 s** par scénario après le chargement initial du modèle. La vérification Chrome a couvert les cinq pages, la question libre, les citations, l’historique, le diagnostic et le téléchargement du CSV.

| Cas | Retrieval pertinent | Sources correctes | Observation |
| --- | --- | --- | --- |
| T1, protéines | Oui | Non | La réponse extrapole sur le moment optimal et la durée de l’effet. |
| T2, fréquence | Oui | Oui | La fréquence est attestée par le NHLBI, p. 3. |
| T3, protéines et sommeil | Oui | Non | Les deux thèmes ont des passages, mais la réponse extrapole sur la fenêtre optimale. |
| T4, reformulation | Oui | Oui | Le passage pertinent du NHLBI est retrouvé à nouveau. |
| T5, information absente | Non | Oui | Le modèle s’abstient, sans citation inventée. |

Les scores désignent la similarité vectorielle. La validation des identifiants évite les références inexistantes, mais l’appui de chaque affirmation doit encore être relu. Le prochain levier est de vérifier l’appui phrase par phrase. Les cinq scénarios constituent des cas d’étude, avec une première exécution conservée dans [baseline.json](evaluation/baseline.json).

[Résultats détaillés](evaluation/results.json) · [Export CSV](evaluation/results.csv) · [Sept captures](screenshots/) · [Spécification](PROJECT_SPEC.md)
