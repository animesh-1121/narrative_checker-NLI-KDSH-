"""
Narrative Consistency Checker
FINAL Pathway-Compatible Version
"""

import os
import re
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
import pandas as pd
import torch
import pathway as pw

from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForSequenceClassification


# =============================================================================
# CONFIG
# =============================================================================

@dataclass
class Config:
    data_dir: str = "./data"
    novels_dir: str = "./data/novels"
    output_dir: str = "./output"

    chunk_size: int = 350
    chunk_overlap: int = 80
    top_k: int = 6
    contradiction_threshold: float = 0.6

    embed_model: str = "sentence-transformers/all-mpnet-base-v2"
    nli_model: str = "roberta-large-mnli"


# =============================================================================
# PATHWAY SCHEMA
# =============================================================================

class NovelChunk(pw.Schema):
    book_name: str
    chunk_id: int
    text: str


# =============================================================================
# UTILS
# =============================================================================

def clean_gutenberg(text: str) -> str:
    text = re.sub(r"\*\*\* START OF THE PROJECT GUTENBERG.*?\*\*\*", "", text, flags=re.S)
    text = re.sub(r"\*\*\* END OF THE PROJECT GUTENBERG.*?\*\*\*", "", text, flags=re.S)
    return text.strip()


def chunk_text(text: str, size: int, overlap: int) -> List[str]:
    words = text.split()
    chunks = []
    i = 0
    while i < len(words):
        chunks.append(" ".join(words[i:i + size]))
        i += size - overlap
    return chunks


# =============================================================================
# PATHWAY DOCUMENT STORE (FIXED FOR YOUR VERSION)
# =============================================================================

def build_novel_store(config: Config):
    print("Building Pathway document store...")

    rows: List[Tuple[str, int, str]] = []

    for fname in os.listdir(config.novels_dir):
        if not fname.endswith(".txt"):
            continue

        book = fname.replace(".txt", "")
        with open(os.path.join(config.novels_dir, fname), encoding="utf-8") as f:
            text = clean_gutenberg(f.read())

        chunks = chunk_text(text, config.chunk_size, config.chunk_overlap)

        for i, chunk in enumerate(chunks):
            rows.append((book, i, chunk))

    table = pw.debug.table_from_rows(
        schema=NovelChunk,
        rows=rows
    )

    # ✅ CORRECT API FOR YOUR PATHWAY VERSION
    df = pw.debug.table_to_pandas(table)

    embedder = SentenceTransformer(config.embed_model)
    embeddings = embedder.encode(
        df["text"].tolist(),
        batch_size=16,
        show_progress_bar=True,
        convert_to_numpy=True
    )

    return df, embeddings, embedder


# =============================================================================
# NLI MODEL
# =============================================================================

class ContradictionModel:
    def __init__(self, model_name: str):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
        self.model.to(self.device)
        self.model.eval()

    def score(self, premise: str, hypothesis: str) -> float:
        inputs = self.tokenizer(
            premise,
            hypothesis,
            truncation=True,
            return_tensors="pt"
        ).to(self.device)

        with torch.no_grad():
            logits = self.model(**inputs).logits

        probs = torch.softmax(logits, dim=1)[0]
        return probs[2].item()  # contradiction


# =============================================================================
# PIPELINE
# =============================================================================

class NarrativePipeline:
    def __init__(self, config: Config):
        self.config = config
        self.nli = ContradictionModel(config.nli_model)

    def process_story(
        self,
        backstory: str,
        novel_df: pd.DataFrame,
        embeddings: np.ndarray,
        embedder: SentenceTransformer
    ):
        query_emb = embedder.encode(backstory, convert_to_numpy=True)

        sims = np.dot(embeddings, query_emb) / (
            np.linalg.norm(embeddings, axis=1) * np.linalg.norm(query_emb) + 1e-8
        )

        top_idx = np.argsort(sims)[-self.config.top_k:][::-1]

        scores = []
        for idx in top_idx:
            chunk = novel_df.iloc[idx]["text"]
            scores.append(self.nli.score(chunk, backstory))

        max_score = max(scores)

        if max_score >= self.config.contradiction_threshold:
            return 0, f"Contradiction detected (score={max_score:.2f})"

        return 1, f"Consistent (max contradiction score={max_score:.2f})"


# =============================================================================
# MAIN
# =============================================================================

def main():
    config = Config()
    os.makedirs(config.output_dir, exist_ok=True)

    novel_df, embeddings, embedder = build_novel_store(config)

    test_df = pd.read_csv(os.path.join(config.data_dir, "test_fixed.csv"))

    pipeline = NarrativePipeline(config)
    results = []

    for _, row in test_df.iterrows():
        pred, rationale = pipeline.process_story(
            backstory=row["backstory"],
            novel_df=novel_df,
            embeddings=embeddings,
            embedder=embedder
        )

        results.append({
            "story_id": row["story_id"],
            "prediction": pred,
            "rationale": rationale
        })

    pd.DataFrame(results).to_csv(
        os.path.join(config.output_dir, "results.csv"),
        index=False
    )

    print("DONE. Results saved to output/results.csv")


if __name__ == "__main__":
    main()
