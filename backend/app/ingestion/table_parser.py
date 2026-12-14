"""Conservative cross-page Markdown table reconstruction."""
import re
import logging
from uuid import uuid4
from llama_index.core import Document
from app.ingestion.section_chunking import update_heading_stack, get_section_metadata, _FENCE

logger = logging.getLogger(__name__)


def split_table_row(line):
    line = line.strip()
    if line.startswith('|'): line = line[1:]
    if line.endswith('|') and not line.endswith(r'\|'): line = line[:-1]
    return [x.strip().replace(r'\|', '|') for x in re.split(r'(?<!\\)\|', line)]


def is_separator_row(line):
    cells = split_table_row(line)
    return len(cells) >= 2 and all(re.fullmatch(r':?-{3,}:?', c) for c in cells)


def is_row(line):
    return line.strip().startswith('|') and len(split_table_row(line)) >= 2


def parse_markdown_table(lines):
    if len(lines) < 2 or not is_separator_row(lines[1]): return None
    headers = split_table_row(lines[0])
    rows = [split_table_row(x) for x in lines[2:]]
    if len(headers) < 2 or len(split_table_row(lines[1])) != len(headers) or any(len(r) != len(headers) for r in rows): return None
    return dict(headers=headers, rows=rows)


def create_table_search_text(table, section_titles=None):
    rows = ['; '.join(f'{h}: {v}' for h,v in zip(table['headers'], row)) for row in table['rows']]
    return '\n\n'.join(filter(None, ['\n'.join(section_titles or []), '\n'.join(rows)]))


def extract_tables_and_clean_text(documents):
    tables, clean_docs, stack = [], [], []
    active = None
    fence = None
    for doc in documents:
        page = doc.metadata['page_number']
        lines = doc.text.splitlines()
        clean = []
        i = 0
        at_start = True
        while i < len(lines):
            line = lines[i]
            if not line.strip():
                clean.append(line); i += 1; continue
            m = _FENCE.match(line)
            if m:
                marker = m[1][0]
                fence = marker if fence is None else (None if fence == marker else fence)
                active = None
                clean.append(line); i += 1; at_start = False; continue
            if fence is not None:
                clean.append(line); i += 1; at_start = False; continue
            if update_heading_stack(stack, line):
                active = None
                clean.append(line); i += 1; at_start = False; continue
            section = get_section_metadata(stack)
            has_header = i+1 < len(lines) and '|' in line and is_separator_row(lines[i+1])
            if has_header or is_row(line):
                end = i+2 if has_header else i+1
                while end < len(lines) and is_row(lines[end]) and not is_separator_row(lines[end]):
                    if end+1 < len(lines) and is_separator_row(lines[end+1]): break
                    end += 1
                block = lines[i:end]
                parsed = parse_markdown_table(block) if has_header else None
                cells = parsed['rows'] if parsed else [split_table_row(x) for x in block]
                continuation = active is not None and at_start and active['metadata']['page_end'] == page-1 and active['metadata']['section_path'] == section['section_path']
                if continuation:
                    headers = active['headers']
                    # Explicit repeated header or headerless rows only. A different
                    # nonempty header is ambiguous: preserve it rather than guess.
                    if parsed:
                        continuation = parsed['headers'] == headers or not any(parsed['headers'])
                    continuation = continuation and bool(cells) and all(len(r)==len(headers) for r in cells)
                if continuation:
                    active['rows'].extend(cells)
                    active['row_pages'].extend([page]*len(cells))
                    active['metadata']['page_end'] = page
                    active['original_markdown'] += '\n\n'+'\n'.join(block)
                    i=end; at_start=False; continue
                if parsed and any(parsed['headers']):
                    status = 'review_required' if active is not None and at_start else 'valid_structure'
                    active = dict(table_id=str(uuid4()), **parsed, row_pages=[page]*len(parsed['rows']), original_markdown='\n'.join(block), metadata={**doc.metadata, **section, 'page_start':page,'page_end':page,'extraction_method':'markdown','validation_status':status})
                    tables.append(active)
                    i=end; at_start=False; continue
                # Uncertain fragments remain searchable as original text.
                logger.warning('Unresolved table fragment page=%s', page)
                clean.extend(block); i=end; active=None; at_start=False; continue
            active = None
            clean.append(line); i+=1; at_start=False
        clean_docs.append(Document(text='\n'.join(clean).strip(), metadata=doc.metadata.copy()))
    valid = []
    for table in tables:
        if not table['rows']:
            logger.warning('Header-only table page=%s', table['metadata']['page_start'])
            table['metadata']['validation_status']='review_required'
            table['search_text']=table['original_markdown']
        else:
            table['search_text']=create_table_search_text(table, table['metadata']['section_titles'])
        valid.append(table)
    return valid, clean_docs


def extract_tables(documents):
    return extract_tables_and_clean_text(documents)[0]
