import json
import sys
from types import SimpleNamespace

import pytest
from llama_index.core import Document

from app.ingestion import document_parser, image_parser, ingestion_service, section_chunking, table_parser


def test_heading_hierarchy_catalog_icons_and_sections():
    stack = []
    assert section_chunking.update_heading_stack(stack, "# Policy")
    section_chunking.update_heading_stack(stack, "## 1. Retention")
    section_chunking.update_heading_stack(stack, "### 1.1 Legal hold")
    meta = section_chunking.get_section_metadata(stack)
    assert meta["section_path"] == "Policy/1. Retention/1.1 Legal hold"
    docs = [Document(text="# Policy\nicon: decorative\nText\n## 1. Retention\nKeep records", metadata={"page_number": 1})]
    catalog = section_chunking.heading_catalog(docs)
    sections = section_chunking.build_section_documents(docs)
    assert any(entry["section_title"] == "1. Retention" for entry in catalog)
    assert len(sections) == 2 and "icon:" not in "\n".join(d.text for d in sections)


def test_heading_and_chunk_validation_boundaries():
    assert section_chunking.get_section_number("2.3 Retention") == (2, 3)
    assert section_chunking.get_section_number("Appendix B") is None
    assert section_chunking.remove_decorative_icons("icon: remove\nKeep\n```md\nicon: code\n```") == "Keep\n```md\nicon: code\n```"
    nodes = section_chunking.chunk_documents([Document(text="# Policy\nA short policy section.", metadata={"filename": "p.pdf"})])
    assert nodes and nodes[0].metadata["section_title"] == "Policy"
    with pytest.raises(ValueError): section_chunking.chunk_documents([], max_tokens=0)
    with pytest.raises(ValueError): section_chunking.chunk_documents([], max_tokens=5, overlap=5)


def test_markdown_table_parse_and_clean():
    table = table_parser.parse_markdown_table(["| Name | Status |", "| --- | :---: |", "| Vendor | Approved |"])
    assert table == {"headers": ["Name", "Status"], "rows": [["Vendor", "Approved"]]}
    assert table_parser.parse_markdown_table(["| Name |", "| --- |"] ) is None
    assert table_parser.split_table_row(r"| A\|B | C | ") == ["A|B", "C"]
    docs = [Document(text="# Vendors\nOverview\n| Name | Status |\n| --- | --- |\n| V1 | Approved |\nAfter", metadata={"page_number": 1})]
    tables, clean = table_parser.extract_tables_and_clean_text(docs)
    assert len(tables) == 1 and "Status: Approved" in tables[0]["search_text"]
    assert "| Name |" not in clean[0].text and "After" in clean[0].text


def test_table_continuation_and_code_fence_handling():
    docs = [
        Document(text="# Vendors\n| Name | Status |\n| --- | --- |\n| V1 | Open |", metadata={"page_number": 1}),
        Document(text="| V2 | Closed |\n```md\n| code | rows |\n| --- | --- |\n```", metadata={"page_number": 2}),
    ]
    tables, _ = table_parser.extract_tables_and_clean_text(docs)
    assert len(tables) == 1 and tables[0]["metadata"]["page_end"] == 2
    header_only, _ = table_parser.extract_tables_and_clean_text([Document(text="| A | B |\n| --- | --- |", metadata={"page_number": 1})])
    assert header_only[0]["metadata"]["validation_status"] == "review_required"


def test_document_parser_validation_and_success(monkeypatch, tmp_path):
    with pytest.raises(FileNotFoundError): document_parser.parse_document(str(tmp_path / "missing.pdf"))
    txt = tmp_path / "file.txt"; txt.write_text("x")
    with pytest.raises(ValueError): document_parser.parse_document(str(txt))
    pdf = tmp_path / "file.pdf"; pdf.write_bytes(b"%PDF-test")
    monkeypatch.delenv("LLAMA_CLOUD_API_KEY", raising=False)
    with pytest.raises(ValueError, match="API_KEY"): document_parser.parse_document(str(pdf))
    class LlamaParse:
        def __init__(self, **_): pass
        def load_data(self, _): return [SimpleNamespace(metadata={}, text="Page")]
    monkeypatch.setitem(sys.modules, "llama_parse", SimpleNamespace(LlamaParse=LlamaParse))
    monkeypatch.setenv("LLAMA_CLOUD_API_KEY", "unit-test-placeholder")
    result = document_parser.parse_document(str(pdf))
    assert result[0].metadata["page_number"] == 1 and result[0].metadata["filename"] == "file.pdf"


def test_vision_description_validates_json_and_items(monkeypatch):
    class Client:
        class chat:
            class completions:
                @staticmethod
                def create(**_):
                    return SimpleNamespace(choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content='```json\n{"visuals":[{"visual_type":"chart","description":"Values"}]}\n```'))])
    monkeypatch.setenv("AZURE_OPENAI_LLM_DEPLOYMENT", "test")
    visuals = image_parser.generate_image_descriptions(b"image", "image/png", Client())
    assert visuals[0]["visual_type"] == "chart" and visuals[0]["title"] == ""
    class Bad(Client):
        class chat:
            class completions:
                @staticmethod
                def create(**_): return SimpleNamespace(choices=[])
    with pytest.raises(ValueError, match="Incomplete"): image_parser.generate_image_descriptions(b"", "image/png", Bad())


def test_ingestion_service_node_builders_validate_and_section_match(monkeypatch, pii_safe, sample_document):
    common = {"policy_document_id": "d1", "filename": "policy.pdf"}
    table_nodes = ingestion_service.build_table_nodes([{"table_id": "t", "search_text": "A: B", "headers": ["A"], "rows": [["B"]], "metadata": {"page_number": 1}}], common)
    image_nodes = ingestion_service.build_image_nodes([{"image_id": "i", "page_number": 1, "section_heading": "Due diligence", "description": "A chart", "visual_type": "chart"}, {"image_id": "x", "description": "NO_DIAGRAM"}], common, [sample_document["metadata"] | {"page_number": 1, "section_path": "Supplier/Due diligence", "section_title": "Due diligence", "section_titles": ["Supplier", "Due diligence"]}])
    assert table_nodes[0].metadata["content_type"] == "table"
    assert image_nodes[0].metadata["section_title"] == "Due diligence"
    assert len(ingestion_service.validate_nodes(table_nodes + image_nodes)) == 2
    assert ingestion_service.validate_nodes([ingestion_service.TextNode(text=" ", metadata={})]) == []
    monkeypatch.setattr(ingestion_service, "get_settings", lambda: SimpleNamespace(vector_physical_table="vector_table"))
    assert ingestion_service.get_validated_table_name() == "vector_table"
    monkeypatch.setattr(ingestion_service, "get_settings", lambda: SimpleNamespace(vector_physical_table="bad;drop"))
    with pytest.raises(ValueError): ingestion_service.get_validated_table_name()


def test_ingestion_hash_and_image_section_no_match(tmp_path):
    path = tmp_path / "source.pdf"; path.write_bytes(b"pdf")
    assert ingestion_service.file_sha256(str(path))
    assert ingestion_service.resolve_image_section({"page_number": 9, "description": "unrelated"}, []) == {"section_title": "", "section_path": "", "section_titles": []}
