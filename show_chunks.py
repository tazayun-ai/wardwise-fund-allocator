"""Shows how your knowledge files (PDF, .md, .txt) are cut into chunks.   Run:  python show_chunks.py
Useful to check the chunk size (2000) and overlap (200), the page numbers, and to show judges."""
import explain
from chunking import CHUNK_OVERLAP, CHUNK_SIZE

kb = explain.kb_load()
print(f"chunk size {CHUNK_SIZE}, overlap {CHUNK_OVERLAP}, folder '{explain.KNOWLEDGE_DIR}'\n")


def shared(a, b):
    return next((k for k in range(min(len(a), len(b)), 0, -1) if a.endswith(b[:k])), 0)


for name, info in kb["files"].items():
    note = kb["notes"].get(name)
    if not info["readable"]:
        print(f"{name}: NOT USED - {note}\n")
        continue
    mine = [c for c in kb["chunks"] if c.get("source") == name]
    print(f"{name}: {info['size'] // 1024} KB -> {len(mine)} chunk(s)" + (f"   NOTE: {note}" if note else ""))
    for i, c in enumerate(mine):
        rep = shared(mine[i - 1]["text"], c["text"]) if i else 0
        pg = f" pages {c['pages']}" if c.get("pages") else ""
        print(f"   {c['id']}: {len(c['text']):4d} characters, repeats {rep:3d} from the previous{pg} | starts: {c['text'][:45]!r}")
    print()
