import sys, glob, os, re, hashlib
import pandas as pd

root = sys.argv[1]
ws = re.compile(r"\s+")

def norm(s):
    return ws.sub(" ", str(s)).strip()

def h(s):
    return hashlib.md5(s.encode("utf-8")).digest()

balanced_map = {
    "Economy": "Economy_40k.csv", "Education": "Education_40k.csv",
    "Entertainment": "Entertainment_40k.csv", "International": "International_40k.csv",
    "National": "National_40k.csv", "Politics": "politics_40k.csv",
    "Science&Technology": "ScienceTechnology_40k.csv", "Sports": "Sports_40k.csv",
}

# Raw: hash full News text and its first 150 chars, across ALL categories, remembering category
full_all, pref_all = {}, {}
bad_dates = 0; total = 0; date_examples = set()
date_re = re.compile(r"^\d{4}/\d{2}/\d{2}$")
for path in sorted(glob.glob(os.path.join(root, "RawDataset", "*", "*.csv"))):
    cat = os.path.basename(os.path.dirname(path))
    for chunk in pd.read_csv(path, usecols=["News", "Date"], dtype=str, chunksize=20000):
        for news, d in zip(chunk["News"].fillna(""), chunk["Date"].fillna("")):
            total += 1
            if not date_re.match(d):
                bad_dates += 1
                if len(date_examples) < 5: date_examples.add(d)
            n = norm(news)
            full_all.setdefault(h(n), set()).add(cat)
            pref_all.setdefault(h(n[:150]), set()).add(cat)
print(f"Raw rows={total}, dates not YYYY/MM/DD={bad_dates} {date_examples}")
print(f"Raw unique normalized News texts={len(full_all)}")

for cat, fname in balanced_map.items():
    bpath = os.path.join(root, "BalancedDataset", fname)
    df = pd.read_csv(bpath, dtype=str)
    if cat == "Economy":
        print("\nBalanced columns:", list(df.columns))
    arts = df["article"].fillna("").map(norm)
    full_hit = same_cat = pref_hit = 0
    for a in arts:
        k = h(a)
        if k in full_all:
            full_hit += 1
            if cat in full_all[k]: same_cat += 1
        elif h(a[:150]) in pref_all:
            pref_hit += 1
    n = len(df)
    print(f"{fname}: rows={n} class={df['class'].value_counts().to_dict()} "
          f"dup_articles={arts.duplicated().sum()} empty={(arts=='').sum()} "
          f"| exact match in raw={full_hit} ({full_hit/n:.1%}), of which same category={same_cat} "
          f"| prefix-only match={pref_hit} | no match={n-full_hit-pref_hit}")
