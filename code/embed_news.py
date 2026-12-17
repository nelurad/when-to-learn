"""Encode HuffPost headlines (News Category Dataset, Misra 2022) once with a frozen sentence encoder.
Writes $CS_WORKDIR/.cache/news/meta.parquet (date, year, ym, y, category; 2012-2017 rows)
and emb_minilm.npy (float16, 384-d, mean-pooled, L2-normalized). Text = "headline. short_description".
Usage: python embed_news.py [--check N]   (--check re-encodes the first N rows and compares with the cache)"""
import os, sys, json, time
import numpy as np, pandas as pd, torch
from transformers import AutoTokenizer, AutoModel

CACHE = os.path.join(os.environ.get("CS_WORKDIR", "."), ".cache", "news")
MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def load_rows():
    rows = [json.loads(l) for l in open(f"{CACHE}/data.json")]
    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["date"])
    df = df[(df.date.dt.year >= 2012) & (df.date.dt.year <= 2017)].reset_index(drop=True)
    df["year"] = df.date.dt.year
    df["ym"] = df.date.dt.strftime("%Y-%m")
    cats = sorted(df.category.unique())
    df["y"] = df.category.map({c: i for i, c in enumerate(cats)})
    df["text"] = df.headline.fillna("") + ". " + df.short_description.fillna("")
    return df


def encode(texts, bs=256):
    tok = AutoTokenizer.from_pretrained(MODEL); mod = AutoModel.from_pretrained(MODEL).eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), bs):
            b = tok(list(texts[i:i + bs]), padding=True, truncation=True, max_length=64, return_tensors="pt")
            h = mod(**b).last_hidden_state
            m = b["attention_mask"].unsqueeze(-1).float()
            e = (h * m).sum(1) / m.sum(1).clamp(min=1e-9)
            out.append(torch.nn.functional.normalize(e, dim=1).numpy().astype(np.float16))
    return np.concatenate(out)


if __name__ == "__main__":
    df = load_rows()
    if "--check" in sys.argv:
        n = int(sys.argv[sys.argv.index("--check") + 1])
        meta = pd.read_parquet(f"{CACHE}/meta.parquet"); X = np.load(f"{CACHE}/emb_minilm.npy")
        assert len(meta) == len(df) and (meta.y.values == df.y.values).all(), "row order or labels differ"
        e = encode(df.text.values[:n]).astype(np.float32)
        print("rows", len(df), "max abs diff on first", n, float(np.abs(e - X[:n].astype(np.float32)).max()))
    else:
        t = time.time()
        X = encode(df.text.values)
        df[["date", "year", "ym", "y", "category"]].to_parquet(f"{CACHE}/meta.parquet")
        np.save(f"{CACHE}/emb_minilm.npy", X)
        print("done", len(df), df.y.nunique(), f"{time.time() - t:.0f}s")
