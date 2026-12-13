"""Run from the project root: python evaluation/benchmark_search.py baseline"""
import argparse
import csv
from pathlib import Path
import sys
from statistics import mean
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

# One target per pair. These are 15 factual questions and 15 paraphrases.
PAIRS = [
 ("BCN-001","Which basilica has branching columns?","Where can I see a church interior resembling a forest designed by Gaudi?"),
 ("BCN-013","Where can I see Picasso's interpretations of Las Meninas?","Which collection shows Pablo's early art and his take on Velazquez?"),
 ("BCN-037","Which park has the dragon staircase?","Where can I walk past a mosaic dragon and enjoy the view from a terrace?"),
 ("PAR-007","Where is the Mona Lisa?","Which former royal palace displays Leonardo's famous portrait?"),
 ("PAR-008","Where are Monet's Water Lilies displayed?","Which gallery has oval rooms devoted to paintings of a lily pond?"),
 ("PAR-016","Which museum has Impressionist paintings in a railway station?","Where can I see French art inside an old train terminal?"),
 ("ROM-001","Which amphitheatre hosted gladiatorial shows?","Where did crowds watch gladiators fight in ancient times?"),
 ("ROM-019","Which temple has a circular opening in its dome?","Where can I look up and see daylight through an oculus?"),
 ("ROM-031","Which fountain features Oceanus?","Where do visitors throw coins into the water for luck?"),
 ("LON-027","Where are the Crown Jewels kept?","Which fortress holds the royal regalia?"),
 ("LON-037","Where can I see dinosaur skeletons?","Which museum should I visit with a child who loves fossils and prehistoric animals?"),
 ("LON-008","Which park beside Buckingham Palace has a colour in its name?","Which royal park named for the colour of grass has tree-lined paths by the palace?"),
 ("AMS-015","Where did Anne Frank hide?","Where can I visit the secret annex used by a Jewish diarist's family?"),
 ("AMS-028","Where can I see Rembrandt's Night Watch?","Which Dutch art museum houses the painting The Night Watch?"),
 ("AMS-047","Where can I learn about microbes?","Which interactive museum focuses on life too small to see with the naked eye?"),
]
CITIES = dict(BCN="Barcelona",PAR="Paris",ROM="Rome",LON="London",AMS="Amsterdam")

def evaluate(retrieve):
    rows = []
    for target, direct, paraphrase in PAIRS:
        city = CITIES[target[:3]]
        for kind, question in (("direct", direct), ("paraphrase", paraphrase)):
            hits = retrieve(question,city)
            ids = [r["id"] for r in hits]
            rank = ids.index(target)+1 if target in ids else 0
            rows.append(dict(city=city,kind=kind,query=question,expected_id=target,
                top_result=hits[0]["name"] if hits else "",retrieved_ids=" ".join(ids),
                rank=rank or "miss",hit1=int(rank==1),hit5=int(rank>0),rr5=1/rank if rank else 0))
    return rows

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("label",choices=["baseline","improved"],default="baseline",nargs="?")
    label=parser.parse_args().label
    out = HERE / f"search_{label}.csv"
    if out.exists():
        sys.exit(f"{out.name} already exists. Rename it before repeating this run.")
    from src.preprocessing import load_data, preprocess_documents
    from src.embeddings import load_embedding_model
    from src.retriever import load_index, search, VECTOR_DIR
    docs = preprocess_documents(load_data())
    index = load_index()
    ids = [d.metadata["id"] for d in docs]
    if index.ntotal!=len(ids) or np.load(VECTOR_DIR/"document_ids.npy",allow_pickle=False).tolist()!=ids:
        sys.exit("Index mismatch. Rebuild embeddings and the FAISS index.")
    if any(t not in ids for t,_,_ in PAIRS):
        sys.exit("Some target IDs are missing. Check the dataset.")
    model = load_embedding_model()
    rows = evaluate(lambda q,c: search(query=q,city=c,model=model,index=index,documents=docs,top_k=5))
    with out.open("x",newline="",encoding="utf-8-sig") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for group in ("direct","paraphrase","all"):
        part=[r for r in rows if group=="all" or r["kind"]==group]
        print(f"{group} ({len(part)})  Hit@1 {mean(r['hit1'] for r in part):.1%}  "
              f"Hit@5 {mean(r['hit5'] for r in part):.1%}  MRR@5 {mean(r['rr5'] for r in part):.3f}")
    print("Saved",out)

if __name__=="__main__":
    main()
