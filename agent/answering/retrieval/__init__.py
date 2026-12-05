"""House interchangeable retrieval methods used by the answering workflow.

Each method exports retrieve(question, instance_path) and returns a list of
passages shaped as {"text": str, "metadata": dict}. Metadata belongs to the
passage's source document. Storage IDs stay inside the retrieval method.

Choose the method through the import in answering/workflow.py. This package
does not select methods, prepare search indexes, or access source storage.
"""
