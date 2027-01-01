
import csv
import gzip
from collections import defaultdict
from pathlib import Path

import pandas as pd


# Chemins du projet
BASE_DIR = Path(__file__).resolve().parent
OGB_DIR = BASE_DIR / "data" / "raw" / "ogb"
MAPPING_FILE = OGB_DIR / "ogbn_arxiv" / "mapping" / "nodeidx2paperid.csv.gz"
EDGES_FILE = OGB_DIR / "ogbn_arxiv" / "raw" / "edge.csv.gz"
TEXT_FILE = OGB_DIR / "titleabs.tsv"
OUTPUT_FILE = BASE_DIR / "data" / "processed" / "ogbn_arxiv_documents.parquet"


def load_mapping(path):
    """Associe chaque indice du graphe à l'identifiant de l'article."""
    node_to_paper = []

    with gzip.open(path, "rt", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        header = next(reader, None)

        for row in reader:
            if len(row) < 2:
                continue

            try:
                node_idx = int(row[0])
            except ValueError:
                continue

            while len(node_to_paper) <= node_idx:
                node_to_paper.append(None)

            node_to_paper[node_idx] = row[1].strip()

    return node_to_paper


def load_texts(path):
    """Charge les titres et résumés disponibles."""
    texts = {}

    with open(path, "r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f, delimiter="\t")

        for row in reader:
            if len(row) < 3:
                continue

            paper_id = row[0].strip()
            title = row[1].strip()
            abstract = "\t".join(row[2:]).strip()

            if paper_id and title:
                texts[paper_id] = {
                    "title": title,
                    "abstract": abstract,
                }

    return texts


def load_references(path, node_to_paper):
    """Construit les listes de voisins à partir des arêtes du graphe."""
    references = defaultdict(list)

    with gzip.open(path, "rt", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)

        for row in reader:
            if len(row) < 2:
                continue

            try:
                source = int(row[0])
                target = int(row[1])
            except ValueError:
                continue

            if (
                source < len(node_to_paper)
                and target < len(node_to_paper)
                and node_to_paper[source] is not None
                and node_to_paper[target] is not None
            ):
                references[source].append(node_to_paper[target])

    return references


def main():
    print("1/4 - Chargement des identifiants...")
    node_to_paper = load_mapping(MAPPING_FILE)
    print("Nombre de nœuds :", sum(x is not None for x in node_to_paper))

    print("\n2/4 - Chargement des titres et résumés...")
    texts = load_texts(TEXT_FILE)
    print("Nombre de textes :", len(texts))

    print("\n3/4 - Construction des liens du graphe...")
    references = load_references(EDGES_FILE, node_to_paper)
    print("Nombre de nœuds avec des liens :", len(references))

    print("\n4/4 - Création du corpus...")
    documents = []

    for node_idx, paper_id in enumerate(node_to_paper):
        if paper_id is None or paper_id not in texts:
            continue

        item = texts[paper_id]

        documents.append({
            "doc_id": paper_id,
            "title": item["title"],
            "abstract": item["abstract"],
            "references": ";".join(references.get(node_idx, [])),
            "text": item["title"] + " " + item["abstract"],
        })

    if not documents:
        raise RuntimeError(
            "Aucun document créé. Vérifiez la correspondance des identifiants."
        )

    output = pd.DataFrame(documents)

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    output.to_parquet(OUTPUT_FILE, index=False)

    print("\nCorpus créé avec succès !")
    print("Documents :", len(output))
    print("Colonnes :", ", ".join(output.columns))
    print("Fichier :", OUTPUT_FILE)
    print("Taille :", round(OUTPUT_FILE.stat().st_size / (1024**2), 2), "Mo")
    print("\nExemple :")
    print(output[["doc_id", "title"]].head(3).to_string(index=False))


if __name__ == "__main__":
    main()
