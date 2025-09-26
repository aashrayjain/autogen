import logging
from typing import Any, List

from autogen_core import CancellationToken, Component
from autogen_core.memory import Memory, MemoryContent, MemoryMimeType, MemoryQueryResult, UpdateContextResult
from autogen_core.model_context import ChatCompletionContext
from autogen_core.models import SystemMessage
from pydantic import BaseModel, Field
import mariadb
import numpy as np
import openai  # For embedding generation
import numpy as np
import json

logger = logging.getLogger(__name__)

class MariaDBMemoryConfig(BaseModel):
    host: str = "localhost"
    port: int = 3306
    user: str = "root"
    password: str = "1234"
    database: str = "autogen_memory"
    table_name: str = "agent_memory"
    embedding_size: int = 1536
    top_k: int = 5

class MariaDBMemory(Memory, Component[MariaDBMemoryConfig]):
    component_config_schema = MariaDBMemoryConfig
    component_provider_override = "autogen_ext.memory.mariadb._mariadb_memory.MariaDBMemory"

    def __init__(self, config: MariaDBMemoryConfig | None = None) -> None:
        self.config = config or MariaDBMemoryConfig()
        self.conn = mariadb.connect(
            host=self.config.host,
            port=self.config.port,
            user=self.config.user,
            password=self.config.password,
            database=self.config.database
        )
        self.cursor = self.conn.cursor()

    async def add(self, content: MemoryContent, cancellation_token: CancellationToken | None = None) -> None:
        """Add a memory content object to MariaDB with vector embedding."""
    
        # Get text from MemoryContent
        if content.mime_type in (MemoryMimeType.TEXT, MemoryMimeType.MARKDOWN):
            text_content = str(content.content)
        elif content.mime_type == MemoryMimeType.JSON:
            text_content = json.dumps(content.content)
        else:
            raise NotImplementedError(f"{content.mime_type} not supported.")
        
        # Generate embedding
        embedding_vector = openai.Embedding.create(
            model="text-embedding-3-large",
            input=text_content
        )["data"][0]["embedding"]
        
        # Convert to np.float32 for MariaDB VECTOR
        embedding_vector = np.array(embedding_vector, dtype=np.float32)
        
        # Serialize metadata to JSON
        metadata_json = json.dumps(content.metadata) if content.metadata else None

        # Insert into MariaDB
        sql = f"""
            INSERT INTO {self.config.table_name} (content, embedding, metadata)
            VALUES (%s, %s, %s)
        """
        self.cursor.execute(sql, (text_content, embedding_vector.tobytes(), metadata_json))
        self.conn.commit()

    async def query(self, query: str | MemoryContent, cancellation_token: CancellationToken | None = None, **kwargs: Any) -> MemoryQueryResult:
        """Query top-k similar memory entries from MariaDB using vector similarity."""

        top_k = kwargs.pop("top_k", self.config.top_k)

        # Extract query text
        if isinstance(query, str):
            query_text = query
        elif isinstance(query, MemoryContent):
            query_text = str(query.content)
        else:
            raise TypeError("'query' must be str or MemoryContent")

        # Generate embedding for query
        query_embedding = openai.Embedding.create(
            model="text-embedding-3-large",
            input=query_text
        )["data"][0]["embedding"]
        query_vector = np.array(query_embedding, dtype=np.float32).tobytes()

        # Query MariaDB using VECTOR similarity
        sql = f"""
            SELECT content, metadata
            FROM {self.config.table_name}
            ORDER BY embedding <-> %s
            LIMIT %s
        """
        self.cursor.execute(sql, (query_vector, top_k))
        results = self.cursor.fetchall()

        # Convert results to MemoryContent
        memories = []
        for content, metadata_json in results:
            metadata = json.loads(metadata_json) if metadata_json else {}
            memories.append(MemoryContent(
                content=content,
                mime_type=MemoryMimeType.TEXT,
                metadata=metadata
            ))

        return MemoryQueryResult(results=memories)

    async def update_context(self, model_context: ChatCompletionContext) -> UpdateContextResult:
        """
        Fetch top-k relevant memories from MariaDB and add them to the model context
        as a single SystemMessage.
        """

        # 1️⃣ Get the last message from the context to use as the query
        messages = await model_context.get_messages()
        if messages:
            last_message = str(messages[-1].content)
        else:
            last_message = ""

        # 2️⃣ Query MariaDB memory for relevant entries
        query_results = await self.query(last_message)

        # 3️⃣ Combine retrieved memories into a single string
        combined_content = "\n\n".join([str(m.content) for m in query_results.results])

        # 4️⃣ Add as a SystemMessage into model_context
        await model_context.add_message(SystemMessage(content=combined_content))

        # 5️⃣ Return the memories that were used
        return UpdateContextResult(memories=query_results)

    async def clear(self) -> None:
        """Delete all rows from MariaDB memory table."""
        sql = f"DELETE FROM {self.config.table_name}"
        self.cursor.execute(sql)
        self.conn.commit()

    async def close(self) -> None:
        self.cursor.close()
        self.conn.close()