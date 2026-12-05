"""Public API for saved instances, source-document ingestion, and independent questions.

Importing this package does not load model credentials, create files, or prepare
search representations. Only an explicit ask call uses the shared LLM provider.
"""

from .api import KnowledgeAgent, create_instance, list_instances, open_instance

__all__ = ["KnowledgeAgent", "create_instance", "list_instances", "open_instance"]
