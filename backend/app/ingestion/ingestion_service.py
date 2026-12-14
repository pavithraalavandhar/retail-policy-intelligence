"""Policy document ingestion and vector indexing."""

import hashlib
import logging
import re

from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import text, create_engine
from sqlalchemy.engine import URL
from sqlalchemy.exc import ProgrammingError

from llama_index.core import (
    StorageContext,
    VectorStoreIndex,
)

from llama_index.core.schema import TextNode

from app.config import get_settings

from app.database.vector_store import (
    get_vector_store,
)

from app.ingestion.document_parser import (
    parse_document,
)

from app.ingestion.image_parser import (
    extract_images,
)

from app.ingestion.section_chunking import (
    chunk_documents,
    heading_catalog,
)

from app.ingestion.table_parser import (
    extract_tables_and_clean_text,
)

from app.llm import get_embedding_model


logger = logging.getLogger(__name__)


def get_validated_table_name() -> str:

    table = get_settings().vector_physical_table

    if not re.fullmatch(
        r"[A-Za-z_][A-Za-z0-9_]*",
        table or "",
    ):
        raise ValueError(
            "Invalid vector table identifier"
        )

    return table


def cleanup_document_vectors(
    document_id: str,
) -> int:

    settings = get_settings()

    table = get_validated_table_name()

    url = URL.create(
        "postgresql+psycopg2",
        username=settings.ingest_user,
        password=settings.ingest_password,
        host=settings.db_host,
        port=settings.db_port,
        database=settings.db_name,
    )

    engine = create_engine(
        url,
        pool_pre_ping=True,
    )

    try:

        with engine.begin() as conn:

            result = conn.execute(
                text(
                    f'DELETE FROM "{table}" '
                    "WHERE metadata_->>"
                    "'policy_document_id' = :id"
                ),
                {"id": document_id},
            )

            deleted_count = result.rowcount

        # Invalidate cached retrieval only after the deletion commits.
        from app.retrieval.rag_retriever import refresh_rag_retriever

        refresh_rag_retriever()
        return deleted_count

    finally:

        engine.dispose()


def file_sha256(path: str) -> str:

    digest = hashlib.sha256()

    with open(path, "rb") as handle:

        for block in iter(
            lambda: handle.read(1 << 20),
            b"",
        ):
            digest.update(block)

    return digest.hexdigest()


def find_existing_document(
    file_hash: str,
) -> dict | None:

    from app.database.sql_connection import (
        get_database_engine,
    )

    table = get_validated_table_name()

    sql = text(
        "SELECT "
        "metadata_->>'policy_document_id' "
        "AS document_id, "
        "metadata_->>'filename' AS filename "
        f'FROM "{table}" '
        "WHERE metadata_->>'file_hash' = :h "
        "LIMIT 1"
    )

    try:

        with get_database_engine().connect() as conn:

            row = conn.execute(
                sql,
                {"h": file_hash},
            ).mappings().first()

    except ProgrammingError as exc:

        if getattr(
            exc.orig,
            "pgcode",
            None,
        ) == "42P01":

            return None

        raise

    return dict(row) if row else None


def build_table_nodes(
    tables: list[dict],
    common: dict,
) -> list[TextNode]:

    nodes = []

    for table in tables:

        metadata = table.get(
            "metadata", {}
        )

        content = table.get(
            "search_text", ""
        ).strip()

        if not content:
            continue

        nodes.append(
            TextNode(
                text=content,
                metadata={
                    **common,
                    "content_type": "table",
                    "table_id": table["table_id"],
                    "page_number": metadata.get(
                        "page_number"
                    ),
                    "section_title": metadata.get(
                        "section_title", ""
                    ),
                    "section_path": metadata.get(
                        "section_path", ""
                    ),
                    "section_titles": metadata.get(
                        "section_titles", []
                    ),
                    "original_markdown": table.get(
                        "original_markdown", ""
                    ),
                    "table_headers": table["headers"],
                    "table_rows": table["rows"],
                    "row_pages": table.get("row_pages", []),
                    "page_start": metadata.get("page_start"),
                    "page_end": metadata.get("page_end"),
                    "validation_status": metadata.get("validation_status", "review_required"),
                    "extraction_method": "markdown",
                },
            )
        )

    return nodes


def normalize_text(value: str) -> str:

    return " ".join(
        re.findall(
            r"\w+",
            value.casefold(),
        )
    )


def resolve_image_section(
    image: dict,
    text_nodes: list,
) -> dict:

    description = normalize_text(
        " ".join(image.get(k) or "" for k in ("section_heading", "title", "description"))
    )

    page_number = str(
        image.get("page_number")
    )

    candidates = {}

    for node in text_nodes:

        metadata = node if isinstance(node, dict) else node.metadata

        if str(
            metadata.get("page_number")
        ) != page_number:
            continue

        title = metadata.get(
            "section_title", ""
        )

        path = metadata.get(
            "section_path", ""
        )

        titles = metadata.get(
            "section_titles", []
        )

        title_without_number = re.sub(
            r"^\d+(?:\.\d+)*[.)]?\s+",
            "",
            title,
        )

        normalized_title = normalize_text(
            title_without_number
        )

        if not normalized_title or not path:
            continue

        if (
            f" {normalized_title} "
            in f" {description} "
        ):

            candidates[path] = {
                "section_title": title,
                "section_path": path,
                "section_titles": titles,
            }

    # Single matching section.
    if len(candidates) == 1:
        return next(iter(candidates.values()))

    # Multiple matching sections:
    # prefer the most specific child section.
    if candidates:

        ordered = sorted(
            candidates.values(),
            key=lambda item: len(
                item["section_titles"]
            ),
            reverse=True,
        )

        best = ordered[0]

        best_titles = best["section_titles"]

        # All other candidates must be ancestors
        # of the selected section.
        same_hierarchy = all(
            candidate["section_titles"]
            == best_titles[
                :len(candidate["section_titles"])
            ]
            for candidate in ordered[1:]
        )

        if same_hierarchy:
            return best

    # No match or unrelated matching sections.
    return {
        "section_title": "",
        "section_path": "",
        "section_titles": [],
    }

def build_image_nodes(
    images: list[dict],
    common: dict,
    text_nodes: list,
) -> list[TextNode]:

    nodes = []

    for image in images:

        description = (
            image.get("description") or ""
        ).strip()

        if (
            not description
            or description.upper() == "NO_DIAGRAM"
        ):
            continue

        section = resolve_image_section(
            image,
            text_nodes,
        )

        context = "\n".join(
            section["section_titles"]
        )

        content = (
            f"{context}\n\n{description}"
            if context
            else description
        )

        nodes.append(
            TextNode(
                text=content,
                metadata={
                    **common,
                    **section,
                    "content_type": "image",
                    "image_id": image["image_id"],
                    "image_path": image.get(
                        "image_path", ""
                    ),
                    "image_type": image.get(
                        "image_type", ""
                    ),
                    "page_number": image.get(
                        "page_number"
                    ),
                    "extraction_method": "azure_vision",
                    "visual_type": image.get("visual_type", ""),
                    "visual_title": image.get("title", ""),
                    "validation_status": "unverified",
                },
            )
        )

    return nodes


def validate_nodes(nodes: list) -> list:

    valid_nodes = []

    for node in nodes:

        content = node.get_content(
            metadata_mode="none"
        ).strip()

        if not content:

            logger.warning(
                "Skipping empty node type=%s page=%s",
                node.metadata.get("content_type"),
                node.metadata.get("page_number"),
            )

            continue

        if "■" in content or "\ufffd" in content:
            node.metadata["validation_status"] = "review_required"
        node.set_content(content)

        valid_nodes.append(node)

    return valid_nodes


def ingest_document(
    file_path: str,
    document_id: str,
    original_filename: str,
) -> dict:

    path = Path(file_path)

    if (
        not path.is_file()
        or path.suffix.lower() != ".pdf"
    ):
        raise ValueError(
            "A valid PDF is required"
        )

    vector_store = get_vector_store()

    # SHA-256 duplicate document check.
    file_hash = file_sha256(str(path))

    existing = find_existing_document(
        file_hash
    )

    if existing:

        logger.info(
            "Duplicate upload filename=%s document=%s",
            original_filename,
            existing["document_id"],
        )

        return {
            "status": "duplicate",
            "document_id": existing["document_id"],
            "filename": existing["filename"],
            "total_chunks": 0,
        }

    common = {
        "policy_document_id": document_id,
        "filename": original_filename,
        "source": original_filename,
        "file_type": ".pdf",
        "file_hash": file_hash,
        "ingested_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "active": True,
    }

    # STEP 1: PDF parsing.

    logger.info(
        "STEP 1 START parsing document=%s",
        document_id,
    )

    parsed = parse_document(str(path))

    logger.info(
        "STEP 1 COMPLETE pages=%d",
        len(parsed),
    )

    # STEP 2: Markdown table extraction.

    logger.info("STEP 2 START tables")

    tables, text_documents = (
        extract_tables_and_clean_text(parsed)
    )

    logger.info(
        "STEP 2 COMPLETE tables=%d text_pages=%d",
        len(tables),
        len(text_documents),
    )

    # STEP 3: Structure-aware text chunking.

    logger.info("STEP 3 START chunking")

    text_nodes = chunk_documents(
        text_documents
    )

    for node in text_nodes:

        node.metadata.update({
            **common,
            "content_type": "text",
            "extraction_method": "llamaparse",
        })

    logger.info(
        "STEP 3 COMPLETE text_nodes=%d",
        len(text_nodes),
    )

    table_nodes = build_table_nodes(
        tables,
        common,
    )

    # STEP 4: Image extraction.

    logger.info(
        "STEP 4 START image extraction"
    )

    extracted_images = extract_images(
        str(path),
        document_id,
    )

    image_nodes = build_image_nodes(
        extracted_images,
        common,
        heading_catalog(parsed),
    )

    logger.info(
        "STEP 4 COMPLETE image_nodes=%d",
        len(image_nodes),
    )

    # Preserve competing diagram evidence rather than silently deleting it.
    # A shared section is a candidate overlap, not proof of equivalence.
    for image_node in image_nodes:
        for text_node in text_nodes:
            if (image_node.metadata.get("page_number") == text_node.metadata.get("page_number")
                and image_node.metadata.get("section_path")
                and image_node.metadata.get("section_path") == text_node.metadata.get("section_path")
                and re.search(r"(?:```|~~~)mermaid\b", text_node.get_content(metadata_mode="none"), re.I)):
                image_node.metadata["validation_status"] = "diagram_overlap_review"
                text_node.metadata["validation_status"] = "diagram_overlap_review"
    # STEP 5: Combine and validate nodes.

    all_nodes = validate_nodes(
        text_nodes
        + table_nodes
        + image_nodes
    )

    if not all_nodes:

        raise ValueError(
            "No searchable content extracted from PDF"
        )

    counts = {
        "text": 0,
        "table": 0,
        "image": 0,
    }

    for index, node in enumerate(all_nodes):

        content_type = node.metadata[
            "content_type"
        ]

        node.metadata.update({
            "chunk_index": index,
            "content_type_index": counts[
                content_type
            ],
        })

        counts[content_type] += 1

        keys = list(node.metadata.keys())

        node.excluded_embed_metadata_keys = keys
        node.excluded_llm_metadata_keys = keys

    logger.info(
        "STEP 5 COMPLETE text=%d tables=%d images=%d",
        counts["text"],
        counts["table"],
        counts["image"],
    )

    # STEP 6: Generate embeddings and index.

    logger.info(
        "STEP 6 START indexing total_nodes=%d",
        len(all_nodes),
    )

    try:

        VectorStoreIndex(
            nodes=all_nodes,
            storage_context=(
                StorageContext.from_defaults(
                    vector_store=vector_store
                )
            ),
            embed_model=get_embedding_model(),
        )

    except Exception:

        logger.exception(
            "Indexing failed document=%s",
            document_id,
        )

        try:

            cleanup_document_vectors(
                document_id
            )

        except Exception:

            logger.exception(
                "Vector cleanup failed document=%s",
                document_id,
            )

        raise

    logger.info(
        "STEP 6 COMPLETE document=%s nodes=%d",
        document_id,
        len(all_nodes),
    )

    # Invalidate cached retrieval after successful vector indexing.
    from app.retrieval.rag_retriever import refresh_rag_retriever

    refresh_rag_retriever()

    return {
        "status": "indexed",
        "document_id": document_id,
        "filename": original_filename,
        "total_chunks": len(all_nodes),
        "text_chunks": counts["text"],
        "tables": counts["table"],
        "images": counts["image"],
    }