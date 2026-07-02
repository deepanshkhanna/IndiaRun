"""Embedding generation and semantic fit."""

from __future__ import annotations

import os
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

from src.config import (
    BGE_QUERY_PREFIX,
    CAND_EMB_PATH,
    CAND_IDS_PATH,
    CPU_BATCH_SIZE,
    EMBED_DIM,
    GPU_BATCH_SIZE,
    JD_EMB_PATH,
    JD_TEXT,
    MODEL_LOCAL_DIR,
    MODEL_NAME,
)


def _resolve_model_path() -> str:
    if MODEL_LOCAL_DIR.exists() and any(MODEL_LOCAL_DIR.iterdir()):
        return str(MODEL_LOCAL_DIR)
    return MODEL_NAME


_FASTEMBED_MODEL = None


def _get_fastembed_model():
    global _FASTEMBED_MODEL
    if _FASTEMBED_MODEL is None:
        from fastembed import TextEmbedding

        _FASTEMBED_MODEL = TextEmbedding(model_name=MODEL_NAME)
    return _FASTEMBED_MODEL


def _encode_fastembed(texts: List[str], is_query: bool = False) -> np.ndarray:
    model = _get_fastembed_model()
    if is_query:
        texts = [BGE_QUERY_PREFIX + t for t in texts]
    texts = [t[:2000] if t else "" for t in texts]
    emb = list(model.embed(texts, batch_size=64))
    arr = np.asarray(emb, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-12)
    return arr / norms


def load_model(device: str = "cpu"):
    os.environ.setdefault("HF_HUB_OFFLINE", "0")
    from sentence_transformers import SentenceTransformer

    path = _resolve_model_path()
    return SentenceTransformer(path, device=device)


def encode_texts(
    texts: List[str],
    device: str = "cpu",
    batch_size: Optional[int] = None,
    is_query: bool = False,
) -> np.ndarray:
    # CPU path: ONNX via fastembed (same BGE-base weights, much faster on CPU)
    if device == "cpu":
        return _encode_fastembed(texts, is_query=is_query)

    import torch

    model = load_model(device=device)
    bs = batch_size or GPU_BATCH_SIZE
    if is_query:
        texts = [BGE_QUERY_PREFIX + t for t in texts]
    with torch.inference_mode():
        emb = model.encode(
            texts,
            batch_size=bs,
            show_progress_bar=len(texts) > 500,
            normalize_embeddings=True,
            convert_to_numpy=True,
            device=device,
        )
    return emb.astype(np.float32)


def save_embedding_cache(
    candidate_ids: List[str],
    cand_emb: np.ndarray,
    jd_emb: np.ndarray,
) -> None:
    CAND_EMB_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.save(CAND_EMB_PATH, cand_emb.astype(np.float32))
    np.save(CAND_IDS_PATH, np.array(candidate_ids, dtype=object))
    np.save(JD_EMB_PATH, jd_emb.astype(np.float32))


def load_embedding_cache() -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    cand_emb = np.load(CAND_EMB_PATH, allow_pickle=False)
    cand_ids = np.load(CAND_IDS_PATH, allow_pickle=True)
    jd_emb = np.load(JD_EMB_PATH, allow_pickle=False)
    return cand_emb, cand_ids, jd_emb


def cache_exists() -> bool:
    return CAND_EMB_PATH.exists() and CAND_IDS_PATH.exists() and JD_EMB_PATH.exists()


def compute_semantic_fit(
    candidate_ids: List[str],
    profile_texts: List[str],
    device: str = "cpu",
    use_cache: bool = True,
) -> np.ndarray:
    if use_cache and cache_exists():
        cand_emb, cached_ids, jd_emb = load_embedding_cache()
        id_to_idx = {str(cid): i for i, cid in enumerate(cached_ids)}
        missing = [i for i, cid in enumerate(candidate_ids) if str(cid) not in id_to_idx]
        if not missing:
            idx = [id_to_idx[str(cid)] for cid in candidate_ids]
            aligned = cand_emb[idx]
            cos = aligned @ jd_emb.reshape(-1)
            M = np.clip((cos + 1.0) / 2.0, 0.0, 1.0)
            return minmax_stretch(M)

        missing_ids = [candidate_ids[i] for i in missing]
        missing_texts = [profile_texts[i] for i in missing]
        new_emb = encode_texts(missing_texts, device=device, is_query=False)
        aligned = np.zeros((len(candidate_ids), EMBED_DIM), dtype=np.float32)
        for i, cid in enumerate(candidate_ids):
            if str(cid) in id_to_idx:
                aligned[i] = cand_emb[id_to_idx[str(cid)]]
        mi = 0
        for i in missing:
            aligned[i] = new_emb[mi]
            mi += 1
        cos = aligned @ jd_emb.reshape(-1)
        M = np.clip((cos + 1.0) / 2.0, 0.0, 1.0)
        return minmax_stretch(M)

    jd_emb = encode_texts([JD_TEXT], device=device, is_query=True)[0]
    cand_emb = encode_texts(profile_texts, device=device, is_query=False)
    cos = cand_emb @ jd_emb
    M = np.clip((cos + 1.0) / 2.0, 0.0, 1.0)
    return minmax_stretch(M)


def minmax_stretch(M: np.ndarray) -> np.ndarray:
    lo, hi = float(M.min()), float(M.max())
    if hi - lo < 1e-9:
        return np.full_like(M, 0.5)
    return (M - lo) / (hi - lo)


def download_model_to_local(device: str = "cuda") -> None:
    """Download and persist model weights for offline ranking."""
    MODEL_LOCAL_DIR.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HUB_OFFLINE"] = "0"
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(MODEL_NAME, device="cpu")
    model.save(str(MODEL_LOCAL_DIR))
