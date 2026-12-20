from typing import List

import hnswlib
import numpy as np

from vcache.vcache_core.cache.embedding_store.vector_db.vector_db import (
    SimilarityMetricType,
    VectorDB,
)

"""
Run 'sudo apt-get install build-essential' on Linux Debian/Ubuntu to install the build-essential package
"""


class HNSWLibVectorDB(VectorDB):
    """
    HNSWLib-based vector database implementation for efficient similarity search.
    """

    def __init__(
        self,
        similarity_metric_type: SimilarityMetricType = SimilarityMetricType.COSINE,
        max_capacity: int = 100000,
    ):
        """Initializes the HNSWLib vector database.

        Args:
            similarity_metric_type (SimilarityMetricType): The similarity metric
                to use for comparisons.
            max_capacity (int): The maximum number of vectors the database can store.
        """
        self.embedding_count = 0
        self.__next_embedding_id = 0
        self.similarity_metric_type = similarity_metric_type
        self.space = None
        self.dim = None
        self.max_elements = max_capacity
        self.ef_construction = None
        self.M = None
        self.ef = None
        self.index = None

    def add(self, embedding: List[float]) -> int:
        """Adds an embedding vector to the database.

        Args:
            embedding (List[float]): The embedding vector to add.

        Returns:
            int: The unique ID assigned to the added embedding.
        """
        if self.index is None:
            self._init_vector_store(len(embedding))
        self.index.add_items(embedding, self.__next_embedding_id)
        self.embedding_count += 1
        self.__next_embedding_id += 1
        return self.__next_embedding_id - 1

    def remove(self, embedding_id: int) -> int:
        """Marks an embedding for deletion in the database.

        Note:
            HNSWLib does not physically remove data, but marks it as deleted.

        Args:
            embedding_id (int): The ID of the embedding to remove.

        Returns:
            int: The ID of the removed embedding.

        Raises:
            ValueError: If the index has not been initialized.
        """
        if self.index is None:
            raise ValueError("Index is not initialized")
        self.index.mark_deleted(embedding_id)
        self.embedding_count -= 1
        return embedding_id

    def get_knn(self, embedding: List[float], k: int) -> List[tuple[float, int]]:
        """Gets k-nearest neighbors for a given embedding.

        Args:
            embedding (List[float]): The query embedding vector.
            k (int): The number of nearest neighbors to return.

        Returns:
            List[tuple[float, int]]: A list of tuples containing similarity
            scores and embedding IDs.
        """
        if self.index is None:
            return []
        k_ = min(k, self.embedding_count)
        if k_ == 0:
            return []

        query = np.asarray(embedding, dtype=np.float32)
        if query.ndim == 1:
            query = query.reshape(1, -1)

        try:
            if self.ef is not None:
                self.index.set_ef(max(int(self.ef), int(k_)))
            ids, similarities = self.index.knn_query(query, k=k_)
        except Exception:
            try:
                self.index.set_ef(max(int(k_) * 4, int(self.ef or 0), 100))
                ids, similarities = self.index.knn_query(query, k=k_)
            except Exception:
                found = False
                for kk in range(int(k_) - 1, 0, -1):
                    try:
                        self.index.set_ef(max(int(kk) * 4, int(self.ef or 0), 100))
                        ids, similarities = self.index.knn_query(query, k=kk)
                        k_ = kk
                        found = True
                        break
                    except Exception:
                        continue
                if not found:
                    return []
        metric_type = self.similarity_metric_type.value
        similarity_scores = [
            self.transform_similarity_score(sim, metric_type) for sim in similarities[0]
        ]
        id_list = [int(id) for id in ids[0]]
        return list(zip(similarity_scores, id_list))

    def reset(self) -> None:
        """Resets the vector database to an empty state."""
        if self.dim is None:
            return
        self._init_vector_store(self.dim)
        self.embedding_count = 0
        self.__next_embedding_id = 0

    def _init_vector_store(self, embedding_dim: int):
        """Initializes the HNSWLib index.

        Args:
            embedding_dim (int): The dimension of the embedding vectors.

        Raises:
            ValueError: If the similarity metric type is invalid.
        """
        metric_type = self.similarity_metric_type.value
        match metric_type:
            case "cosine":
                self.space = "cosine"
            case "euclidean":
                self.space = "l2"
            case _:
                raise ValueError(f"Invalid similarity metric type: {metric_type}")
        self.dim = embedding_dim
        self.ef_construction = 350
        self.M = 52
        self.ef = 400
        self.index = hnswlib.Index(space=self.space, dim=self.dim)
        self.index.init_index(
            max_elements=self.max_elements,
            ef_construction=self.ef_construction,
            M=self.M,
        )
        self.index.set_ef(self.ef)

    def is_empty(self) -> bool:
        """Checks if the vector database is empty.

        Returns:
            bool: True if the database contains no embeddings, False otherwise.
        """
        return self.embedding_count == 0

    def size(self) -> int:
        """Gets the number of embeddings in the vector database.

        Returns:
            int: The number of embeddings in the vector database.
        """
        return self.embedding_count

    def save_checkpoint(self, filepath: str) -> dict:
        """Save the HNSW index and return the state needed to restore it."""
        if self.index is None:
            return {
                "is_empty": True,
                "embedding_count": 0,
                "next_embedding_id": 0,
            }
        self.index.save_index(filepath)
        return {
            "is_empty": False,
            "embedding_count": self.embedding_count,
            "next_embedding_id": self.__next_embedding_id,
            "dim": self.dim,
            "space": self.space,
            "ef": self.ef,
        }

    def load_checkpoint(self, filepath: str, state: dict) -> None:
        """Restore a previously saved HNSW index."""
        if state.get("is_empty", False):
            self.index = None
            self.embedding_count = 0
            self.__next_embedding_id = 0
            return

        self.dim = int(state["dim"])
        self.space = str(state["space"])
        self.ef = int(state.get("ef") or 400)
        self.index = hnswlib.Index(space=self.space, dim=self.dim)
        self.index.load_index(filepath, max_elements=self.max_elements)
        self.index.set_ef(self.ef)
        self.embedding_count = int(state["embedding_count"])
        self.__next_embedding_id = int(state["next_embedding_id"])
