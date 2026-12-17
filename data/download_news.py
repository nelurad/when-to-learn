"""Download the News Category Dataset (Misra 2022; Hugging Face heegyu/news-category-dataset, data.json)
into ./.cache/news/. Then run code/embed_news.py to build the sentence embeddings.
Exported from analysis_notebook.ipynb (download lines only)."""
import os, json, pandas as pd
from huggingface_hub import hf_hub_download
os.makedirs(os.path.join(os.environ.get("CS_WORKDIR", "."),".cache","news"),exist_ok=True)
p=hf_hub_download("heegyu/news-category-dataset","data.json",repo_type="dataset",local_dir=os.path.join(os.environ.get("CS_WORKDIR", "."),".cache","news"))
print("saved", p)
