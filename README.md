# SemanticScholar Search — Recherche sémantique hybride et PageRank

Projet de Fouille de Données Massives (Big Data Mining), construit à partir du sujet fourni.
Objectif : comparer la recherche lexicale, trois familles d'embeddings et le classement par graphe,
puis les combiner dans une interface Streamlit.

## Important : démo vs benchmark
- `data/raw/demo_documents.csv` contient seulement 12 documents fictifs/rédigés pour tester le pipeline.
- Ce corpus de démonstration **ne satisfait pas** l'exigence académique de 100 000 documents.
- Pour l'évaluation finale, utiliser un corpus réel (par exemple OGB ogbn-arxiv / Semantic Scholar, selon l'accès et la licence),
  vérifier le nombre de documents et disposer des titres, résumés et arêtes de citations.
- Les résultats et tableaux sont générés par les scripts. Aucun résultat n'est prérempli comme s'il avait été mesuré.

## Architecture
- `src/semantic_search/data_pipeline.py` : chargement, nettoyage et stockage Parquet.
- `src/semantic_search/lexical.py` : TF-IDF, BM25 et extraction de mots-clés TextRank.
- `src/semantic_search/embeddings.py` : LSA, FastText et Sentence-BERT.
- `src/semantic_search/graph_rank.py` : PageRank from scratch et Personalized PageRank.
- `src/semantic_search/ranking.py` : scoring hybride.
- `app.py` : interface Streamlit.
- `run_experiments.py` : expériences et exports de tableaux/figures.
- `tests/` : tests unitaires de base.

## 1. Prérequis
Windows 10/11, Python 3.10 ou 3.11 recommandé, VS Code et Git facultatif.
Le pipeline peut être lourd sur un PC avec peu de RAM. Commencer par la démo; pour 100k+ documents,
traiter par lots et prévoir suffisamment de RAM/disque. Ne pas charger toutes les matrices denses en mémoire.

## 2. Installation dans VS Code
Ouvrir ce dossier dans VS Code, puis dans le terminal PowerShell :

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Si PowerShell bloque l'activation, utiliser :
```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```
et remplacer `python` par `.\.venv\Scripts\python.exe` dans les commandes suivantes.

## 3. Lancer la démo
```powershell
python -m src.semantic_search.data_pipeline --input data/raw/demo_documents.csv --output data/processed/documents.parquet
python run_experiments.py --input data/processed/documents.parquet --demo
streamlit run app.py
```
Le premier lancement de Sentence-BERT peut télécharger le modèle `sentence-transformers/all-MiniLM-L6-v2`.
Pour un test sans téléchargement de modèle, désactiver les embeddings denses dans l'interface ou utiliser le mode lexical.

## 4. Format du corpus réel
CSV UTF-8 attendu :
- `doc_id` : identifiant unique de document (chaîne)
- `title` : titre
- `abstract` : résumé ou texte
- `references` : facultatif, identifiants de documents cités séparés par `;`

Les fichiers d'arêtes peuvent aussi être fournis séparément avec deux colonnes : `source,target`.
Les identifiants doivent correspondre à `doc_id`. Les citations hors corpus sont ignorées.
Le nombre de documents et le taux de valeurs manquantes doivent être consignés dans le rapport.

## 5. Contrat des modules
1. Text mining : tokenisation, stop words, lemmatisation optionnelle, bigrammes/trigrammes exploratoires,
   TF-IDF, BM25 et TextRank.
2. Embeddings : LSA/SVD 300 dimensions si les données le permettent; FastText entraîné sur le corpus;
   Sentence-BERT pré-entraîné et indexation de recherche.
3. Graphe : PageRank par itération de puissance avec alpha=0.85, traitement des nœuds sans sortie,
   et Personalized PageRank.
4. Classement : score hybride `λ1 * Sim_Dense + λ2 * BM25_normalisé + λ3 * log(PageRank)`.

## 6. Expériences obligatoires
Le script `run_experiments.py` exporte des mesures disponibles pour l'environnement et le corpus fourni :
- comparaison LSA / FastText / Sentence-BERT : temps d'encodage et temps de requête;
- impact de PageRank sur le Top-10 (scores lexicaux/sémantiques seuls vs hybride);
- comparaison de mots-clés TF-IDF et TextRank sur des documents;
- convergence PageRank pour alpha ∈ {0.5, 0.85, 0.95}.
Certaines mesures sont marquées indisponibles si un modèle ou des données sont absents. Ne pas les remplacer par des nombres inventés.

## 7. Limites et reproductibilité
- La lemmatisation est optionnelle et nécessite spaCy + un modèle linguistique installé.
- FastText peut être coûteux à entraîner et ses résultats dépendent des paramètres et du corpus.
- La version de base privilégie la lisibilité et une exécution locale. Pour 100k+ documents, optimiser le calcul distribué
  avec PySpark/GraphFrames ou Dask, une indexation FAISS/Qdrant, et un stockage Parquet partitionné.
- Le PageRank `from scratch` fourni est adapté à un graphe creux modéré; pour des millions d'arêtes, préférer un moteur graphe distribué.
- Pour un rapport honnête, enregistrer la configuration, les versions, la machine, le corpus et les dates d'exécution.

## 8. Structure
```text
SemanticScholar_Search/
├── app.py
├── run_experiments.py
├── requirements.txt
├── README.md
├── REPORT_TEMPLATE.md
├── data/
│   ├── raw/demo_documents.csv
│   ├── processed/
│   └── indexes/
├── notebooks/
├── outputs/figures/
├── outputs/tables/
├── src/semantic_search/
└── tests/
```
