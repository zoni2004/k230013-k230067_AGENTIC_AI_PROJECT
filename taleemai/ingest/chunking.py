"""Structure-aware chunking with stable source offsets."""

from __future__ import annotations

import hashlib
import re
from typing import Any

_EXAMPLE_START = re.compile(
    r"^(?:worked\s+example|example\s*\d*|مثال|حل شدہ مثال)\b", re.IGNORECASE
)
_NUMBERED_STEP = re.compile(r"^\s*(?:\d+[.)]|step\s+\d+|مرحلہ\s+\d+)", re.IGNORECASE)
_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?؟۔])\s+")


# Single words that start sentences; OCR often leaves them alone on a line.
_NOT_HEADINGS = {
    "the", "if", "when", "it", "be", "he", "she", "see", "yes", "no", "so", "then",
    "this", "that", "these", "there", "for", "and", "but", "we", "in", "on", "as",
}


def _is_heading(text: str) -> bool:
    value = text.strip()
    words = value.split()
    if not value or len(words) > 10 or len(value) > 100:
        return False
    if re.search(r"[.!?؟۔:]\s*$", value):  # sentences and labels such as "Solution:"
        return False
    # OCR fragments ("A", "Gi)", "SS") are not headings: need 4+ letters.
    if len(re.findall(r"[A-Za-z؀-ۿ]", value)) < 4:
        return False
    if len(words) == 1 and value.casefold() in _NOT_HEADINGS:
        return False
    if _NUMBERED_STEP.match(value) or _EXAMPLE_START.match(value):
        return False
    if re.match(r"^\d+(?:\.\d+)*[.)]?\s+\S", value):
        return True
    latin_words = [word for word in words if re.search(r"[A-Za-z]", word)]
    if not latin_words and re.search(r"[\u0600-\u06ff]", value):
        return len(words) <= 7
    return bool(latin_words) and all(
        word[:1].isupper() or word.isupper() for word in latin_words
    )


def _page_blocks(pages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    blocks = []
    page_offset = 0
    for page in pages:
        text = page["text"]
        lines = text.splitlines(keepends=True)
        current = []
        local_offset = 0
        block_start = 0

        def flush() -> None:
            nonlocal current
            if current:
                body = "".join(current).strip()
                if body:
                    leading = len("".join(current)) - len("".join(current).lstrip())
                    start = page_offset + block_start + leading
                    blocks.append({
                        "text": body,
                        "start": start,
                        "end": start + len(body),
                        "page": page["page"],
                        "heading": False,
                    })
                current = []

        for line in lines:
            value = line.strip()
            if not value:
                flush()
                local_offset += len(line)
                block_start = local_offset
                continue
            if _is_heading(value):
                flush()
                body = value
                line_start = local_offset + len(line) - len(line.lstrip())
                blocks.append({
                    "text": body,
                    "start": page_offset + line_start,
                    "end": page_offset + line_start + len(body),
                    "page": page["page"],
                    "heading": True,
                })
                local_offset += len(line)
                block_start = local_offset
                continue
            if not current:
                block_start = local_offset
            current.append(line)
            local_offset += len(line)
        flush()
        page_offset += len(text) + 2
    return blocks


def _split_long_block(block: dict[str, Any], max_words: int) -> list[dict[str, Any]]:
    """Split ordinary long prose at sentences; keep examples and step lists intact."""
    text = block["text"]
    if block["heading"] or _EXAMPLE_START.match(text) or _NUMBERED_STEP.match(text):
        return [block]
    if len(text.split()) <= max_words:
        return [block]

    sentences = _SENTENCE_BOUNDARY.split(text)
    if len(sentences) == 1:
        return [block]
    result = []
    cursor = 0
    for sentence in sentences:
        start = text.find(sentence, cursor)
        end = start + len(sentence)
        result.append({
            **block,
            "text": sentence,
            "start": block["start"] + start,
            "end": block["start"] + end,
        })
        cursor = end
    return result


def chunk_pages(
    pages: list[dict[str, Any]],
    source_key: str,
    *,
    target_words: int = 220,
    overlap_ratio: float = 0.15,
) -> list[dict[str, Any]]:
    """Chunk extracted pages around headings/paragraphs and preserve page offsets."""
    if target_words < 1:
        raise ValueError("target_words must be positive")
    if not 0 <= overlap_ratio < 1:
        raise ValueError("overlap_ratio must be in [0, 1)")

    raw_sections: list[dict[str, Any]] = []
    section = {"heading": "", "heading_block": None, "blocks": []}
    for block in _page_blocks(pages):
        if block["heading"]:
            if section["blocks"]:
                raw_sections.append(section)
            section = {"heading": block["text"], "heading_block": block, "blocks": []}
        else:
            section["blocks"].append(block)
    if section["blocks"]:
        raw_sections.append(section)

    # Fold short sections into the next one (their heading is kept as text), so
    # scanned books with many small headings don't yield tiny, unhelpful chunks.
    min_section_words = max(1, target_words // 4)
    sections: list[dict[str, Any]] = []
    for section in raw_sections:
        previous = sections[-1] if sections else None
        if previous and sum(
            len(block["text"].split()) for block in previous["blocks"]
        ) < min_section_words:
            if section["heading_block"]:
                previous["blocks"].append({**section["heading_block"], "heading": False})
            previous["blocks"].extend(section["blocks"])
        else:
            sections.append(section)

    chunks = []
    for section in sections:
        blocks = section["blocks"]
        expanded = []
        index = 0
        while index < len(blocks):
            block = blocks[index]
            if _EXAMPLE_START.match(block["text"]):
                atomic = [block]
                index += 1
                while index < len(blocks) and _NUMBERED_STEP.match(blocks[index]["text"]):
                    atomic.append(blocks[index])
                    index += 1
                expanded.append(atomic)
                continue
            if _NUMBERED_STEP.match(block["text"]):
                atomic = [block]
                index += 1
                while index < len(blocks) and _NUMBERED_STEP.match(blocks[index]["text"]):
                    atomic.append(blocks[index])
                    index += 1
                expanded.append(atomic)
                continue
            expanded.extend([[part] for part in _split_long_block(block, target_words)])
            index += 1

        units = expanded
        current: list[list[dict[str, Any]]] = []
        current_words = 0
        overlap_words = max(0, round(target_words * overlap_ratio))

        def emit(
            item_groups: list[list[dict[str, Any]]],
            primary_groups: list[dict[str, Any]],
        ) -> None:
            if not primary_groups:
                return
            items = [item for group in item_groups for item in group]
            content_blocks = ([{"text": section["heading"]}] if section["heading"] else [])
            content_blocks.extend(items)
            text = "\n\n".join(item["text"] for item in content_blocks if item["text"])
            start_block = primary_groups[0]
            selected = items
            chunk_id = hashlib.sha256(
                f"{source_key}\0{start_block['page']}\0{start_block['start']}".encode("utf-8")
            ).hexdigest()[:20]
            chunks.append({
                "chunk_id": chunk_id,
                "text": text,
                "heading": section["heading"],
                "page_start": min(block["page"] for block in selected),
                "page_end": max(block["page"] for block in selected),
                "offset": start_block["start"],
            })

        next_primary: list[dict[str, Any]] = []
        for group in units:
            word_count = sum(len(unit["text"].split()) for unit in group)
            if current and current_words + word_count > target_words:
                emit(current, next_primary or [item for group_items in current for item in group_items])
                next_primary = []
                tail = []
                count = 0
                for previous in reversed(current):
                    previous_words = sum(len(item["text"].split()) for item in previous)
                    if tail and count + previous_words > overlap_words:
                        break
                    if overlap_words and count + previous_words <= overlap_words:
                        tail.insert(0, previous)
                        count += previous_words
                    elif not tail and overlap_words and len(previous) == 1:
                        item = previous[0]
                        if not _EXAMPLE_START.match(item["text"]) and not _NUMBERED_STEP.match(item["text"]):
                            matches = list(re.finditer(r"\S+", item["text"]))
                            remaining = overlap_words - count
                            if remaining > 0 and len(matches) > remaining:
                                start = matches[-remaining].start()
                                tail.insert(0, [{
                                    **item,
                                    "text": item["text"][start:],
                                    "start": item["start"] + start,
                                }])
                                count += remaining
                        break
                current = tail
                current_words = count
                next_primary = group
            elif not current:
                next_primary = group
            current.append(group)
            current_words += word_count
        if current:
            emit(current, next_primary or [item for group_items in current for item in group_items])

    return chunks
