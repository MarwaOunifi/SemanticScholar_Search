# Rapport technique — Moteur de recherche sémantique et PageRank

> Remplacer chaque champ entre crochets par les informations issues de l'exécution réelle.
> Ne pas inclure de métriques non mesurées.

## 1. Contexte et problématique
Les moteurs lexicaux retrouvent les documents partageant les mots de la requête, mais peuvent manquer des synonymes et formulations proches. Le projet combine Text Mining, embeddings et autorité structurelle de graphe.

## 2. Données
- Source et URL : [à renseigner]
- Licence / conditions : [à vérifier]
- Nombre de documents avant nettoyage : [mesuré]
- Nombre de documents après nettoyage : [mesuré]
- Nombre de nœuds et d'arêtes : [mesuré]
- Champs disponibles : [mesuré]
- Limites et biais : [à discuter]

Le sujet exige au moins 100 000 documents avec texte et liens/citations.

## 3. Architecture et choix techniques
Décrire les quatre modules, le format Parquet, la configuration machine, versions Python/librairies et la stratégie d'indexation.

## 4. Expérience 1 — Comparaison des embeddings
Insérer `outputs/tables/embedding_comparison.csv`. Comparer le temps d'encodage, la taille de l'index, le temps par requête et la qualité qualitative sur 10 requêtes. Décrire les requêtes et les critères d'évaluation.

## 5. Expérience 2 — Impact PageRank
Comparer Top-10 lexical/sémantique pur, classement avec PageRank et Personalized PageRank. Inclure les titres et expliquer les différences. Si le corpus ne contient pas de citations exploitables, signaler cette limite.

## 6. Expérience 3 — TF-IDF vs TextRank
Analyser `outputs/tables/keyword_comparison.csv` sur 20 documents : termes composés, pertinence thématique et mots-clés manquants.

## 7. Expérience 4 — Convergence PageRank
Insérer `outputs/figures/pagerank_convergence.png`. Comparer alpha=0.5, 0.85 et 0.95 à partir des courbes mesurées.

## 8. Limites et pistes d'amélioration
Discuter du matériel, du corpus, des coûts mémoire, des modèles, de la pertinence sans jugements humains, du passage à l'échelle et de la qualité des citations.

## 9. Conclusion
Synthèse fondée sur les résultats réellement obtenus.

## Références
Ajouter les références des datasets, bibliothèques et modèles utilisés, avec date de consultation.
