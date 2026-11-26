"""Reads every PDF / .md / .txt in the knowledge folder and builds the meaning-search index NOW,
so the first question in your demo is fast.   Run:  python index_knowledge.py
Needs Ollama running with:  ollama pull nomic-embed-text"""
import time

import explain

kb = explain.kb_load()
for name, info in kb["files"].items():
    pages = f", {info['pages']} pages" if info["pages"] else ""
    print(f"{name}: {info['chunks']} chunks{pages}" + (f"   NOTE: {kb['notes'][name]}" if name in kb["notes"] else ""))
print(f"\n{len(kb['chunks'])} chunks in total. Embedding with {explain.EMBED_MODEL} ...")
t = time.time()
if explain.embed_knowledge():
    st = explain.index_status()
    print(f"Done in {time.time() - t:.0f} s. {st['embedded']} of {st['chunks']} chunks are ready for meaning search.")
else:
    print("Could not reach the embedding model. Is Ollama running, and did you run: ollama pull nomic-embed-text ?")
