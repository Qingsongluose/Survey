import os
import json
import re

from src.local_env import configure_local_environment

# Cache paths must exist in the environment before importing model libraries.
configure_local_environment()

import numpy as np
import torch
from sentence_transformers import SentenceTransformer
import h5py
from src.utils import tokenCounter
import faiss

os.environ.setdefault("HF_ENDPOINT", os.environ.get("MESS_HF_ENDPOINT", "https://hf-mirror.com"))

class database():
    def __init__(self, db_path, embedding_model) -> None:
        print(f"[*] Initializing Database (Local Mode)...")
        if not os.path.isdir(db_path):
            raise FileNotFoundError(
                f"Database directory not found: {db_path}. "
                "Add the FAISS database files described in database/README.md."
            )
        
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"    > Device: {self.device}")

        print(f"    > Loading Model: {embedding_model}...")
        try:
            self.embedding_model = SentenceTransformer(
                embedding_model, 
                trust_remote_code=True,
                device=str(self.device)
            )
            print("    > [Success] Model loaded successfully!")
        except Exception as e:
            print(f"\n[!!! Error !!!] Model load failed: {e}")
            raise e

        print(f"    > Loading JSON Database...")
        self.paper_index = {}
        json_path = os.path.join(db_path, 'arxiv_paper_db.json')
        
        if os.path.exists(json_path):
            try:
                with open(json_path, 'r', encoding='utf-8') as f:
                    raw_data = json.load(f)
                    data = raw_data.get('cs_paper_info', raw_data.get('_default', raw_data))
                    for k, v in data.items():
                        if isinstance(v, dict) and 'id' in v:
                            self.paper_index[v['id']] = v
                print(f"    > Loaded {len(self.paper_index)} papers.")
            except Exception as e:
                print(f"    [Error] JSON corrupted: {e}")
                raise
        else:
            raise FileNotFoundError(f"Paper metadata file missing: {json_path}")
        
        self.token_counter = tokenCounter()
        self._document_embedding_cache = {}

        print(f"    > Loading FAISS Indices...")
        self.has_faiss = False
        try:
            title_index_path = os.path.join(db_path, 'faiss_paper_title_embeddings.bin')
            abs_index_path = os.path.join(db_path, 'faiss_paper_abs_embeddings.bin')
            if os.path.exists(title_index_path) and os.path.exists(abs_index_path):
                self.title_loaded_index = faiss.read_index(title_index_path)
                self.abs_loaded_index = faiss.read_index(abs_index_path)
                self.id_to_index, self.index_to_id = self.load_index_arxivid(db_path)
                self.has_faiss = True
                print("    > [Success] FAISS ready.")
            else:
                missing = [p for p in [title_index_path, abs_index_path] if not os.path.exists(p)]
                raise FileNotFoundError(f"FAISS index files missing: {missing}")
        except Exception as e:
            print(f"    [Error] FAISS load failed: {e}")
            raise

    def load_index_arxivid(self, db_path):
        with open(os.path.join(db_path, 'arxivid_to_index_abs.json'), 'r') as f:
            mapping = json.load(f)
        return {k: int(v) for k, v in mapping.items()}, {int(v): k for k, v in mapping.items()}

    def get_ids_from_query(self, query, num, shuffle=False):
        return [paper_id for paper_id, _ in self.get_ids_with_scores_from_query(query, num, shuffle)]

    def get_ids_from_queries(self, queries, num, shuffle=False):
        return [
            [paper_id for paper_id, _ in result]
            for result in self.get_ids_with_scores_from_queries(queries, num, shuffle)
        ]

    def get_ids_with_scores_from_query(self, query, num, shuffle=False):
        """Return FAISS scores as well as IDs for auditable retrieval decisions."""
        if not self.has_faiss:
            return []
        vector = self.embedding_model.encode(['search_query: ' + query], show_progress_bar=False)[0]
        return self.search_index_with_scores(vector, num, self.abs_loaded_index)

    def get_ids_with_scores_from_queries(self, queries, num, shuffle=False):
        if not self.has_faiss:
            return []
        vectors = self.embedding_model.encode(
            ['search_query: ' + query for query in queries], show_progress_bar=False
        )
        return [self.search_index_with_scores(vector, num, self.abs_loaded_index) for vector in vectors]

    def search_index(self, vector, k, index):
        return [paper_id for paper_id, _ in self.search_index_with_scores(vector, k, index)]

    def search_index_with_scores(self, vector, k, index):
        vector = np.array([vector]).astype('float32')
        distances, indices = index.search(vector, k)
        return [
            (self.index_to_id[idx], float(distances[0][rank]))
            for rank, idx in enumerate(indices[0])
            if idx != -1
        ]

    @staticmethod
    def _cosine_scores(query_vector, document_vectors):
        query_vector = np.asarray(query_vector, dtype='float32')
        document_vectors = np.asarray(document_vectors, dtype='float32')
        query_norm = np.linalg.norm(query_vector)
        document_norms = np.linalg.norm(document_vectors, axis=1)
        denominator = np.maximum(query_norm * document_norms, 1e-12)
        return np.dot(document_vectors, query_vector) / denominator

    def rank_texts_by_query(self, query, texts, num=None):
        """Cosine-rank a small in-memory set; used for tree-path routing."""
        if not texts:
            return []
        query_vector = self.embedding_model.encode(
            ['search_query: ' + query], show_progress_bar=False
        )[0]
        document_vectors = self.embedding_model.encode(
            ['search_document: ' + text for text in texts], show_progress_bar=False
        )
        scores = self._cosine_scores(query_vector, document_vectors)
        order = np.argsort(-scores)
        limit = len(texts) if num is None else min(max(0, num), len(texts))
        return [(int(index), float(scores[index])) for index in order[:limit]]

    def rank_ids_by_query(self, query, candidate_ids, num=None):
        """Rank only a supplied paper pool instead of searching then intersecting."""
        ids = [paper_id for paper_id in dict.fromkeys(candidate_ids) if paper_id in self.paper_index]
        if not ids:
            return []
        missing = [paper_id for paper_id in ids if paper_id not in self._document_embedding_cache]
        if missing:
            texts = [
                f"{self.paper_index[paper_id].get('title', '')}\n{self.paper_index[paper_id].get('abs', '')}"
                for paper_id in missing
            ]
            vectors = self.embedding_model.encode(
                ['search_document: ' + text for text in texts], show_progress_bar=False
            )
            self._document_embedding_cache.update(dict(zip(missing, vectors)))
        query_vector = self.embedding_model.encode(
            ['search_query: ' + query], show_progress_bar=False
        )[0]
        vectors = [self._document_embedding_cache[paper_id] for paper_id in ids]
        scores = self._cosine_scores(query_vector, vectors)
        order = np.argsort(-scores)
        limit = len(ids) if num is None else min(max(0, num), len(ids))
        return [ids[int(index)] for index in order[:limit]]

    @staticmethod
    def _minmax(values, flat_value=1.0):
        values = np.asarray(values, dtype='float32')
        if values.size == 0:
            return values
        low = float(values.min())
        high = float(values.max())
        if high - low < 1e-12:
            return np.full_like(values, flat_value, dtype='float32')
        return (values - low) / (high - low)

    def get_root_candidate_signals(self, topic, candidate_ids, similarity_threshold=0.45):
        """Compute deterministic relevance, future-support, and diversity signals.

        Future support is the accumulated semantic similarity to later papers in
        the same Phase-1 anchor pool.  It estimates whether a candidate can seed
        an evolutionary trajectory without using citation metadata or an LLM.
        """
        ids = [paper_id for paper_id in dict.fromkeys(candidate_ids) if paper_id in self.paper_index]
        if not ids:
            return {}
        missing = [paper_id for paper_id in ids if paper_id not in self._document_embedding_cache]
        if missing:
            texts = [
                f"{self.paper_index[paper_id].get('title', '')}\n{self.paper_index[paper_id].get('abs', '')}"
                for paper_id in missing
            ]
            vectors = self.embedding_model.encode(
                ['search_document: ' + text for text in texts], show_progress_bar=False
            )
            self._document_embedding_cache.update(dict(zip(missing, vectors)))

        document_vectors = np.asarray(
            [self._document_embedding_cache[paper_id] for paper_id in ids], dtype='float32'
        )
        document_norms = np.maximum(np.linalg.norm(document_vectors, axis=1, keepdims=True), 1e-12)
        normalized_documents = document_vectors / document_norms
        query_vector = self.embedding_model.encode(
            ['search_query: ' + topic], show_progress_bar=False
        )[0].astype('float32')
        query_vector = query_vector / max(float(np.linalg.norm(query_vector)), 1e-12)
        relevance_raw = np.dot(normalized_documents, query_vector)
        pairwise = np.dot(normalized_documents, normalized_documents.T)

        dates = self.get_date_from_ids(ids)
        years = []
        for date in dates:
            try:
                years.append(int(str(date)[:4]))
            except (TypeError, ValueError):
                years.append(0)

        future_raw = []
        for source_index, source_year in enumerate(years):
            support = 0.0
            if source_year:
                for target_index, target_year in enumerate(years):
                    similarity = float(pairwise[source_index, target_index])
                    if target_year > source_year and similarity >= similarity_threshold:
                        support += similarity
            future_raw.append(support)

        relevance = self._minmax(relevance_raw, flat_value=1.0)
        future_support = self._minmax(future_raw, flat_value=0.0)
        signals = {}
        for index, paper_id in enumerate(ids):
            signals[paper_id] = {
                'topic_relevance_raw': float(relevance_raw[index]),
                'topic_relevance': float(relevance[index]),
                'future_support_raw': float(future_raw[index]),
                'future_support': float(future_support[index]),
                'similarities': {
                    other_id: float(pairwise[index, other_index])
                    for other_index, other_id in enumerate(ids)
                },
            }
        return signals
    
    def batch_search(self, query_vectors, top_k=1, title=False):
        if not self.has_faiss: return []
        query_vectors = np.array(query_vectors).astype('float32')
        if title:
            distances, indices = self.title_loaded_index.search(query_vectors, top_k)
        else:
            distances, indices = self.abs_loaded_index.search(query_vectors, top_k)
        results = []
        for i, query in enumerate(query_vectors):
            result = [(self.index_to_id[idx], distances[i][j]) for j, idx in enumerate(indices[i]) if idx != -1]
            results.append([_[0] for _ in result])
        return results

    def get_titles_from_citations(self, citations):
        if not self.has_faiss: return [""] * len(citations)
        q = self.get_embeddings_documents(citations)
        batch_results = self.batch_search(q, 1, title=True)
        flat_ids = []
        for res in batch_results:
            if res:
                flat_ids.append(res[0])
            else:
                flat_ids.append("Unknown")
        return flat_ids

    def get_embeddings_documents(self, batch_text):
        batch_text = ['search_document: ' + _ for _ in batch_text]
        return self.embedding_model.encode(batch_text, show_progress_bar=False)

    def get_paper_info_from_ids(self, ids):
        return [self.paper_index.get(pid) for pid in ids if pid in self.paper_index]

    def get_title_from_ids(self, ids):
        return [self.paper_index.get(pid, {}).get('title', 'Unknown') for pid in ids]
    
    def get_abs_from_ids(self, ids):
        return [self.paper_index.get(pid, {}).get('abs', '') for pid in ids]

    def get_paper_from_ids(self, ids, max_len=1500):
        h5_path = './paper_content.h5'
        h5_data = {}
        if os.path.exists(h5_path):
            try:
                with h5py.File(h5_path, 'r') as f:
                    for pid in ids:
                        if pid in f: h5_data[pid] = str(f[pid][()])
            except: pass
        results = []
        for pid in ids:
            content = h5_data.get(pid, self.paper_index.get(pid, {}).get('abs', ''))
            results.append(self.token_counter.text_truncation(content, max_len))
        return results

    def _normalize_date(self, value):
        if value is None:
            return ""
        if isinstance(value, (int, float)):
            year = int(value)
            return f"{year:04d}-01-01" if 1900 <= year <= 2100 else ""
        if isinstance(value, (list, tuple)):
            for item in value:
                normalized = self._normalize_date(item)
                if normalized:
                    return normalized
            return ""

        text = str(value).strip()
        if not text:
            return ""

        patterns = [
            r"(19|20)\d{2}[-/.](0?[1-9]|1[0-2])[-/.](0?[1-9]|[12]\d|3[01])",
            r"(19|20)\d{2}[-/.](0?[1-9]|1[0-2])",
            r"(19|20)\d{2}",
        ]
        for pattern in patterns:
            match = re.search(pattern, text)
            if not match:
                continue
            date_text = match.group(0).replace("/", "-").replace(".", "-")
            parts = date_text.split("-")
            if len(parts) == 1:
                return f"{parts[0]}-01-01"
            if len(parts) == 2:
                return f"{int(parts[0]):04d}-{int(parts[1]):02d}-01"
            return f"{int(parts[0]):04d}-{int(parts[1]):02d}-{int(parts[2]):02d}"
        return ""

    def get_date_from_ids(self, ids):
        date_keys = (
            "date",
            "published",
            "published_date",
            "publication_date",
            "update_date",
            "created",
            "year",
        )
        dates = []
        for pid in ids:
            paper = self.paper_index.get(pid, {})
            normalized = ""
            for key in date_keys:
                normalized = self._normalize_date(paper.get(key))
                if normalized:
                    break
            dates.append(normalized)
        return dates
