
import os

CHUNK_SIZE = int(os.environ.get("CHUNK_SIZE", "2000"))
CHUNK_OVERLAP = int(os.environ.get("CHUNK_OVERLAP", "200"))
SEPARATORS = ["\n\n", "\n", " ", ""]


class RecursiveSplitter:
    def __init__(self, chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP, separators=None):
        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be 0 or more, and smaller than chunk_size")
        self.size, self.overlap = chunk_size, chunk_overlap
        self.body = chunk_size - chunk_overlap            # room for new text; the overlap is added in front of it
        self.separators = separators or SEPARATORS

    # ------------------------------------------------------------ step 1: cut into bodies (recursive)
    def _split(self, text, separators):
        separator, rest = separators[-1], []
        for i, s in enumerate(separators):                 # biggest separator that really appears in this text
            if s == "":
                separator = s
                break
            if s in text:
                separator, rest = s, separators[i + 1:]
                break
        pieces = text.split(separator) if separator else list(text)

        out, small = [], []
        for p in pieces:
            if len(p) < self.body:
                small.append(p)
                continue
            if small:
                out += self._merge(small, separator)
                small = []
            out += self._split(p, rest) if rest else [p]  # piece too big: cut it at a smaller break
        if small:
            out += self._merge(small, separator)
        return out

    def _merge(self, pieces, separator):
        """Glue small pieces together until the next one would not fit in `body` characters."""
        sep = len(separator)
        out, current, total = [], [], 0
        for p in pieces:
            if current and total + sep + len(p) > self.body:
                chunk = separator.join(current).strip()
                if chunk:
                    out.append(chunk)
                current, total = [], 0
            total += len(p) + (sep if current else 0)
            current.append(p)
        chunk = separator.join(current).strip()
        if chunk:
            out.append(chunk)
        return out

    # ------------------------------------------------------------ step 2: add the overlap in front
    def spans(self, text):
        """[(begin, end), ...] positions of the chunks inside `text`."""
        if len(text) <= self.size:
            return [(0, len(text))]
        bodies, cursor, places = self._split(text, self.separators), 0, []
        for b in bodies:                                   # every body is an exact slice of the text, in order
            start = text.find(b, cursor)
            places.append((start, start + len(b)))
            cursor = start + len(b)
        spans = []
        for i, (start, end) in enumerate(places):
            begin = start
            if i > 0 and self.overlap:
                begin = max(start - self.overlap, places[i - 1][0])
                if begin > 0 and not text[begin - 1].isspace() and not text[begin].isspace():
                    for j in range(begin, start):          # we landed inside a word: move to the next word start
                        if text[j].isspace():
                            begin = j + 1
                            break
            spans.append((begin, end))
        return spans

    def split_text(self, text):
        return [text[b:e].strip() for b, e in self.spans(text) if text[b:e].strip()]


def _page_at(starts, pos):
    page = starts[0][1]
    for offset, number in starts:
        if offset <= pos:
            page = number
        else:
            break
    return page


def _pages_label(starts, begin, end):
    first, last = _page_at(starts, begin), _page_at(starts, max(begin, end - 1))
    return str(first) if first == last else f"{first}-{last}"


def chunk_documents(docs, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """docs: list of {"id", "text", ...}. Long documents are replaced by chunks with ids like
    'kb-methodology#1', 'kb-methodology#2' and extra fields parent, chunk, chunks.
    A document from a PDF can carry "page_starts" [(offset, page number), ...]; each chunk then gets "pages" ("3" or "3-4")."""
    splitter = RecursiveSplitter(size, overlap)
    out = []
    for d in docs:
        base = {k: v for k, v in d.items() if k != "page_starts"}
        starts = d.get("page_starts")
        text = d["text"]
        if len(text) <= size:
            if starts:
                base["pages"] = _pages_label(starts, 0, len(text))
            out.append(base)
            continue
        spans = [(b, e) for b, e in splitter.spans(text) if text[b:e].strip()]
        for n, (b, e) in enumerate(spans, 1):
            item = {**base, "id": f"{d['id']}#{n}", "text": text[b:e].strip(), "parent": d["id"],
                    "chunk": n, "chunks": len(spans)}
            if starts:
                item["pages"] = _pages_label(starts, b, e)
            out.append(item)
    return out
