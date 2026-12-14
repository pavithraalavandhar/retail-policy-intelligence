import os
from pathlib import Path
from llama_index.core import Document
import app.config


def parse_document(file_path: str) -> list[Document]:
    from llama_parse import LlamaParse
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(file_path)
    if path.suffix.lower() != '.pdf':
        raise ValueError('Only PDF files are supported')
    api_key = os.getenv('LLAMA_CLOUD_API_KEY')
    if not api_key:
        raise ValueError('LLAMA_CLOUD_API_KEY is missing')
    documents = LlamaParse(api_key=api_key, result_type='markdown',
                           split_by_page=True, verbose=False).load_data(str(path))
    if not documents:
        raise ValueError('No content extracted from PDF')
    for page, doc in enumerate(documents, 1):
        doc.metadata.update(filename=path.name, file_type='.pdf',
                            page_number=page, content_type='text')
    return documents
