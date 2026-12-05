"""Compare original vs improved: quality metrics + TF-IDF classifier on gold test."""
import csv, collections, json, pathlib, re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
D = pathlib.Path(__file__).parent / "data"
def load(n):
    with open(D/n, encoding="utf-8") as f: return list(csv.DictReader(f))
def metrics(rows):
    texts=[r["text"] for r in rows]; labels=[r["label"] for r in rows]
    c=collections.Counter(labels)
    norm=[re.sub(r"\s+"," ",t.lower()).strip() for t in texts]
    return {"rows":len(rows),"classes":dict(c),
      "duplicate_rate":round(1-len(set(norm))/len(norm),4),
      "balance_ratio_max_min":round(max(c.values())/min(c.values()),2),
      "avg_chars":round(sum(len(t) for t in texts)/len(texts),1)}
orig, imp, gold = load("original.csv"), load("improved.csv"), load("gold_test.csv")
result={"original":metrics(orig),"improved":metrics(imp),"gold_test_rows":len(gold)}
for name,train in [("original",orig),("improved",imp)]:
    vec=TfidfVectorizer(ngram_range=(1,2))
    X=vec.fit_transform([r["text"] for r in train])
    clf=LogisticRegression(max_iter=1000).fit(X,[r["label"] for r in train])
    pred=clf.predict(vec.transform([r["text"] for r in gold]))
    result[name+"_classifier"]={"model":"TF-IDF(1-2gram)+LogisticRegression",
      "gold_accuracy":round(accuracy_score([r["label"] for r in gold],pred),4),
      "report":classification_report([r["label"] for r in gold],pred,output_dict=True,zero_division=0)}
pathlib.Path("evaluation_results.json").write_text(json.dumps(result,indent=2))
print(json.dumps({k:(v if not isinstance(v,dict) or "report" not in v else {kk:vv for kk,vv in v.items() if kk!="report"}) for k,v in result.items()},indent=2))
