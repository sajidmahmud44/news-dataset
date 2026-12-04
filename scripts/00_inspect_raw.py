import sys, glob, os, re, collections
import pandas as pd

root = sys.argv[1]
pd.set_option("display.width", 250, "display.max_colwidth", 80)

# 2. Columns and first 3 rows of one CSV
f = os.path.join(root, "RawDataset", "Economy", "somoyer_alo_2020_economy_text.csv")
head = pd.read_csv(f, nrows=3)
print("COLUMNS:", list(head.columns))
for _, r in head.iterrows():
    print("---")
    for c in head.columns:
        v = str(r[c]).replace("\n", " ")
        print(f"  {c!r}: {v[:200]}{'...' if len(v) > 200 else ''}")

# 3. Date values and years, per file (loading only Date/Category/Heading/Source)
print("\n=== PER FILE ===")
year_re = re.compile(r"(20\d\d|19\d\d|২০[০-৯][০-৯])")
bn = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")
cat_years = collections.defaultdict(collections.Counter)
all_samples = {}
for path in sorted(glob.glob(os.path.join(root, "RawDataset", "*", "*.csv"))):
    cat = os.path.basename(os.path.dirname(path))
    name = os.path.basename(path)
    df = pd.read_csv(path, usecols=["Category", "Heading", "Date", "Source"], dtype=str)
    d = df["Date"].fillna("")
    years = d.map(lambda s: (m.group(1).translate(bn) if (m := year_re.search(s)) else "none"))
    yc = years.value_counts().sort_index()
    cat_years[cat].update(years.tolist())
    print(f"\n{cat}/{name}: rows={len(df)}  empty_heading={df['Heading'].isna().sum()}  empty_date={(d=='').sum()}")
    print("  Category values:", df["Category"].value_counts().head(3).to_dict())
    print("  Source values:", df["Source"].value_counts().head(3).to_dict())
    print("  Date samples:", d.drop_duplicates().sample(min(4, d.nunique()), random_state=0).tolist())
    print("  Years:", yc.to_dict())

print("\n=== YEARS PER CATEGORY ===")
for cat, c in cat_years.items():
    print(cat, dict(sorted(c.items())), "total", sum(c.values()))
