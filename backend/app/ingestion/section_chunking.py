"""Shared heading hierarchy and structure-aware chunking."""
import re
from llama_index.core import Document
from llama_index.core.node_parser import MarkdownNodeParser, SentenceSplitter
from llama_index.core.schema import BaseNode
from llama_index.core.utils import get_tokenizer

MAX_CHUNK_TOKENS = 500
CHUNK_OVERLAP = 60
_HEADING = re.compile(r'^\s{0,3}(#{1,6})\s+(.+?)\s*#*\s*$')
_NUMBER = re.compile(r'^(\d+(?:\.\d+)*)(?:[.)])?\s+\S')
_CONTAINER = re.compile(r'^(part|chapter|article|appendix|annex)\s+[\w.-]+\b', re.I)
_FENCE = re.compile(r'^\s*(`{3,}|~{3,})')


def clean_heading(title):
    return title.replace('**', '').replace('__', '').strip()


def get_section_number(title):
    m = _NUMBER.match(title)
    return tuple(map(int, m[1].split('.'))) if m else None


def update_heading_stack(stack, line):
    m = _HEADING.match(line)
    if not m:
        return False
    level, title = len(m[1]), clean_heading(m[2])
    number = get_section_number(title)
    container = _CONTAINER.match(title)
    if not stack and level == 1 and not number and not container:
        stack.append((0, title))
        return True
    if stack and stack[0][0] == 0 and stack[0][1].casefold() == title.casefold():
        return True
    if container:
        # Named structural units use semantic rank, not inconsistent Markdown levels.
        rank = {'part': 1, 'chapter': 2, 'article': 3, 'appendix': 1, 'annex': 1}[container[1].lower()]
        while stack and stack[-1][0] >= rank:
            stack.pop()
        stack.append((rank, title))
    elif number:
        # Keep the nearest named container; numbering restarts inside it.
        anchor = max((i for i, (l, t) in enumerate(stack) if l == 0 or _CONTAINER.match(t)), default=-1)
        base = stack[:anchor+1]
        parents = [(l,t) for l,t in stack[anchor+1:] if (n := get_section_number(t)) and len(n) < len(number) and number[:len(n)] == n]
        stack[:] = base + parents
        stack.append(((base[-1][0] if base else 0) + len(number), title))
    else:
        while stack and stack[-1][0] != 0 and stack[-1][0] >= level:
            stack.pop()
        stack.append((level, title))
    return True


def get_section_metadata(stack):
    titles = [t for _,t in stack]
    return dict(section_title=titles[-1] if titles else '', section_path='/'.join(titles), section_titles=titles)


def remove_decorative_icons(text):
    # Remove parser-generated icon annotations, not arbitrary policy labels.
    out, fence = [], None
    for line in text.splitlines():
        m = _FENCE.match(line)
        if m:
            marker = m[1][0]
            fence = marker if fence is None else (None if fence == marker else fence)
        if fence is None and re.match(r'^\s*icon\s*:', line, re.I):
            continue
        out.append(line)
    return '\n'.join(out).strip()


def heading_catalog(documents):
    stack, result, fence = [], [], None
    for doc in documents:
        def record():
            if stack:
                result.append({**doc.metadata, **get_section_metadata(stack)})
        record()
        for line in doc.text.splitlines():
            m = _FENCE.match(line)
            if m:
                marker = m[1][0]
                fence = marker if fence is None else (None if fence == marker else fence)
            elif fence is None and update_heading_stack(stack, line):
                record()
    return result


def build_section_documents(documents):
    sections, stack = [], []
    fence = None
    for doc in documents:
        body = []
        def flush():
            content = '\n'.join(body).strip()
            body.clear()
            if content:
                sections.append(Document(text=content, metadata={**doc.metadata, **get_section_metadata(stack)}))
        for line in remove_decorative_icons(doc.text).splitlines():
            m = _FENCE.match(line)
            if m:
                marker = m[1][0]
                fence = marker if fence is None else (None if fence == marker else fence)
                body.append(line)
            elif fence is None and _HEADING.match(line):
                flush()
                update_heading_stack(stack, line)
            else:
                body.append(line)
        flush()
    return sections


def chunk_documents(documents, max_tokens=MAX_CHUNK_TOKENS, overlap=CHUNK_OVERLAP) -> list[BaseNode]:
    if max_tokens <= 0 or not 0 <= overlap < max_tokens:
        raise ValueError('Invalid chunk configuration')
    sections = MarkdownNodeParser(include_metadata=True).get_nodes_from_documents(build_section_documents(documents))
    tokenizer, result = get_tokenizer(), []
    for section in sections:
        body = section.get_content(metadata_mode='none').strip()
        if not body:
            continue
        prefix = '\n'.join(section.metadata.get('section_titles', []))
        budget = max_tokens - len(tokenizer(prefix)) - 8
        if budget <= 0:
            raise ValueError('Section context exceeds chunk budget')
        section.metadata.pop('header_path', None)
        section.set_content(body)
        section.excluded_embed_metadata_keys = list(section.metadata)
        section.excluded_llm_metadata_keys = list(section.metadata)
        chunks = [section] if len(tokenizer(body)) <= budget else SentenceSplitter(chunk_size=budget, chunk_overlap=min(overlap,budget//4), include_metadata=False)([section])
        for node in chunks:
            node.metadata.update(section.metadata)
            node.set_content((prefix+'\n\n'+node.get_content(metadata_mode='none')).strip())
            result.append(node)
    return result
