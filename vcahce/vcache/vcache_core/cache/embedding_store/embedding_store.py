import os
import pickle
import threading
from typing import List

from vcache.vcache_core.cache.embedding_store.embedding_metadata_storage import (
    EmbeddingMetadataStorage,
)
from vcache.vcache_core.cache.embedding_store.embedding_metadata_storage.embedding_metadata_obj import (
    EmbeddingMetadataObj,
)
from vcache.vcache_core.cache.embedding_store.vector_db.vector_db import VectorDB


class EmbeddingStore:
    """
    Store for managing embeddings and their associated metadata.
    """

    def __init__(
        self,
        vector_db: VectorDB,
        embedding_metadata_storage: EmbeddingMetadataStorage,
    ):
        """Initializes the embedding store.

        Args:
            vector_db (VectorDB): The vector database for storing embeddings.
            embedding_metadata_storage (EmbeddingMetadataStorage): The storage for
                embedding metadata.
        """
        self.vector_db = vector_db
        self.embedding_metadata_storage = embedding_metadata_storage
        self._add_lock = threading.Lock()
        self._remove_lock = threading.Lock()

    def add_embedding(
        self, embedding: List[float], prompt: str, response: str, id_set: int
    ) -> int:
        """Adds an embedding and its metadata to the store.

        This operation is thread-safe.

        Args:
            embedding (List[float]): The embedding vector to add.
            response (str): The response associated with the embedding.
            id_set (int): The set identifier for the embedding. This is used in the
                benchmark to identify if the nearest neighbor is from the same set
                (if the cached response is correct or incorrect).

        Returns:
            int: The ID of the added embedding.
        """
        with self._add_lock:
            embedding_id = self.vector_db.add(embedding)
            metadata = EmbeddingMetadataObj(
                embedding_id=embedding_id,
                prompt=prompt,
                response=response,
                id_set=id_set,
            )
            self.embedding_metadata_storage.add_metadata(
                embedding_id=embedding_id, metadata=metadata
            )
            return embedding_id

    def remove(self, embedding_id: int) -> int:
        """Removes an embedding and its metadata from the store.

        This operation is thread-safe.

        Args:
            embedding_id (int): The ID of the embedding to remove.

        Returns:
            int: The ID of the removed embedding.
        """
        with self._remove_lock:
            self.embedding_metadata_storage.remove_metadata(embedding_id)
            return self.vector_db.remove(embedding_id)

    def get_knn(self, embedding: List[float], k: int) -> List[tuple[float, int]]:
        """Gets k-nearest neighbors for a given embedding.

        Args:
            embedding (List[float]): The embedding to find neighbors for.
            k (int): The number of neighbors to return.

        Returns:
            List[tuple[float, int]]: A list of tuples containing similarity scores
            and embedding IDs.
        """
        return self.vector_db.get_knn(embedding, k)

    def reset(self) -> None:
        """Resets the embedding store to an empty state."""
        self.embedding_metadata_storage.flush()
        return self.vector_db.reset()

    def calculate_storage_consumption(self) -> int:
        """Calculates the storage consumption of the embedding store.

        Returns:
            int: The storage consumption in bytes.
        """
        # TODO: Add metadata logic
        return -1

    def get_metadata(self, embedding_id: int) -> "EmbeddingMetadataObj":
        """Gets metadata for a specific embedding.

        Args:
            embedding_id (int): The ID of the embedding.

        Returns:
            EmbeddingMetadataObj: The metadata object for the embedding.
        """
        return self.embedding_metadata_storage.get_metadata(embedding_id)

    def update_metadata(
        self, embedding_id: int, metadata: "EmbeddingMetadataObj"
    ) -> "EmbeddingMetadataObj":
        """Updates metadata for a specific embedding.

        Args:
            embedding_id (int): The ID of the embedding.
            metadata (EmbeddingMetadataObj): The new metadata object.

        Returns:
            EmbeddingMetadataObj: The updated metadata object.
        """
        return self.embedding_metadata_storage.update_metadata(embedding_id, metadata)

    def is_empty(self) -> bool:
        """Checks if the embedding store is empty.

        Returns:
            bool: True if the store is empty, False otherwise.
        """
        return self.vector_db.is_empty()

    def vector_db_size(self) -> int:
        """Gets the number of embeddings in the vector database.

        Returns:
            int: The number of embeddings in the vector database.
        """
        return self.vector_db.size()

    def save_checkpoint(self, directory: str, slot: int) -> None:
        """Atomically save the vector index and in-memory metadata."""
        if not hasattr(self.vector_db, "save_checkpoint"):
            raise TypeError("Configured vector DB does not support checkpoints")
        if not hasattr(self.embedding_metadata_storage, "metadata_storage"):
            raise TypeError("Configured metadata storage does not support checkpoints")

        os.makedirs(directory, exist_ok=True)
        index_path = os.path.join(directory, f"cache_index_{slot}.bin")
        state_path = os.path.join(directory, f"cache_state_{slot}.pkl")
        tmp_index_path = f"{index_path}.tmp.{os.getpid()}"
        tmp_state_path = f"{state_path}.tmp.{os.getpid()}"
        try:
            vector_db_state = self.vector_db.save_checkpoint(tmp_index_path)
            state = {
                "vector_db": vector_db_state,
                "metadata_storage": self.embedding_metadata_storage.metadata_storage,
            }
            with open(tmp_state_path, "wb") as checkpoint_file:
                pickle.dump(state, checkpoint_file, protocol=pickle.HIGHEST_PROTOCOL)
                checkpoint_file.flush()
                os.fsync(checkpoint_file.fileno())
            if os.path.exists(tmp_index_path):
                os.replace(tmp_index_path, index_path)
            os.replace(tmp_state_path, state_path)
        finally:
            for tmp_path in (tmp_index_path, tmp_state_path):
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)

    def load_checkpoint(self, directory: str, slot: int) -> None:
        """Restore the vector index and in-memory metadata from a checkpoint."""
        if not hasattr(self.vector_db, "load_checkpoint"):
            raise TypeError("Configured vector DB does not support checkpoints")
        if not hasattr(self.embedding_metadata_storage, "metadata_storage"):
            raise TypeError("Configured metadata storage does not support checkpoints")

        index_path = os.path.join(directory, f"cache_index_{slot}.bin")
        state_path = os.path.join(directory, f"cache_state_{slot}.pkl")
        with open(state_path, "rb") as checkpoint_file:
            state = pickle.load(checkpoint_file)
        self.vector_db.load_checkpoint(index_path, state["vector_db"])
        self.embedding_metadata_storage.metadata_storage = state["metadata_storage"]
