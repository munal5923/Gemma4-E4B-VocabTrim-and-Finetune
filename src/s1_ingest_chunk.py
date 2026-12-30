"""Stage 1: PDF ingest, $0 pre-filter, overlap audit, structure-aware chunking, quota sampling.

Usage:
  .venv/bin/python src/s1_ingest_chunk.py               # full run
  .venv/bin/python src/s1_ingest_chunk.py --inspect     # just print first-page metadata per PDF

Outputs (data/):
  01_pages/pages.jsonl              every page with text, filter verdict, reason
  01_pages/pdf_audit.csv            per-PDF stats + cross-PDF overlap
  02_chunks/chunks.jsonl            all chunks (selected flag, tier, bucket, density)
  02_chunks/chunk_audit_summary.csv per-book / bucket / tier counts
  02_chunks/dropped_log.csv         dropped pages with reasons
  02_chunks/spotcheck_20.md         20 random selected chunks for manual review
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import random
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path

import pymupdf as fitz
from datasketch import MinHash, MinHashLSH

from common import DATA, pipeline_config, write_jsonl

RAW = DATA / "raw_pdfs"
OUT_PAGES = DATA / "01_pages"
OUT_CHUNKS = DATA / "02_chunks"

# ---------------------------------------------------------------- book metadata
BUCKET_RULES = [
    ("malaria", "malaria"),
    ("imci", "mnch_imci"),
    ("integrated management", "mnch_imci"),
    ("maternal", "mnch_imci"),
    ("children", "mnch_imci"),
    ("hospital care", "mnch_imci"),
    ("child", "mnch_imci"),
    ("standing order", "standing_orders"),
    ("chew", "standing_orders"),
    ("noncommunicable", "ncd_pen"),
    ("non-communicable", "ncd_pen"),
    ("pen", "ncd_pen"),
    ("primary health care", "ncd_pen"),
]


def bucket_for(name: str) -> str:
    n = name.lower()
    for key, b in BUCKET_RULES:
        if key in n:
            return b
    return "other"


def slug(name: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "_", Path(name).stem.lower()).strip("_")
    return s[:40]


# ---------------------------------------------------------------- page filters
RE_TOC_LINE = re.compile(r"(\.{4,}|…{2,}|\s{3,})\s*\d{1,3}\s*$")
RE_REF_HINT = re.compile(r"(doi[:\s]|et al\.|https?://|\(\d{4}\)|;\s*\d{4}[;:]|\bvol\.|\bpp\.)", re.I)
GRADE_TERMS = [
    "certainty of the evidence", "certainty of evidence", "risk of bias", "imprecision",
    "inconsistency", "indirectness", "publication bias", "relative effect", "anticipated absolute",
    "95% ci", "grade", "evidence profile", "rr ", "or ", "studies", "participants",
]
FRONT_TERMS = [
    "isbn", "all rights reserved", "suggested citation", "cataloguing-in-publication",
    "creative commons", "licence: cc", "printed in", "©",
]
CONTRIB_TERMS = [
    "acknowledgements", "guideline development group", "contributors", "steering group",
    "external review group", "declarations of interest", "affiliation", "university of",
]
INPATIENT_TERMS = [
    "intubat", "ventilat", "laparotomy", "anaesthe", "anesthe", "thoracotomy", "chest drain",
    "central venous", "lumbar puncture", "exchange transfusion", "surgical", "theatre", "cpap",
    "nasogastric tube insertion", "intraosseous",
]
CLINICAL_TERMS = [
    "danger sign", "refer", "referral", "assess", "classify", "treat", "counsel", "advise",
    "mother", "child", "infant", "newborn", "pregnan", "fever", "malaria", "diarrhoea", "diarrhea",
    "dehydration", "ors", "zinc", "cough", "breathing", "pneumonia", "convuls", "bleeding",
    "blood pressure", "hypertension", "diabetes", "dose", "tablet", "follow-up", "follow up",
    "return immediately", "breastfeed", "vaccin", "immuni", "anaemia", "anemia", "rdt", "act",
    "artesunate", "iptp", "antenatal", "postpartum", "eclampsia", "sepsis", "nutrition", "weight",
]
TIER1_TERMS = [
    "danger sign", "severe", "emergency", "urgent", "refer urgently", "immediately", "convuls",
    "eclampsia", "pre-eclampsia", "haemorrhage", "hemorrhage", "unconscious", "lethargic",
    "newborn", "neonat", "young infant", "severe malaria", "shock", "sepsis", "obstructed",
    "not able to drink", "chest indrawing", "stridor", "severe dehydration", "pre-referral",
]


def count_terms(text_l: str, terms: list[str]) -> int:
    return sum(text_l.count(t) for t in terms)


def classify_page(text: str, page_no: int, n_pages: int) -> tuple[bool, str]:
    """Return (keep, reason). Conservative: only drop pages that are clearly non-clinical."""
    t = text.strip()
    tl = t.lower()
    words = len(t.split())
    if words < 40:
        return False, "near_empty"
    lines = [ln for ln in t.splitlines() if ln.strip()]
    toc_lines = sum(1 for ln in lines if RE_TOC_LINE.search(ln))
    if lines and toc_lines / len(lines) > 0.35 and ("contents" in tl or toc_lines > 8):
        return False, "table_of_contents"
    if page_no < max(6, int(0.04 * n_pages)) and count_terms(tl, FRONT_TERMS) >= 2:
        return False, "front_matter"
    ref_hits = len(RE_REF_HINT.findall(t))
    if ref_hits >= 12 or (("references" in tl[:200] or "bibliography" in tl[:200]) and ref_hits >= 5):
        return False, "references"
    clinical = count_terms(tl, CLINICAL_TERMS)
    grade = count_terms(tl, GRADE_TERMS)
    if grade >= 12 and grade > 1.5 * clinical:
        return False, "grade_evidence_table"
    if count_terms(tl, CONTRIB_TERMS) >= 4 and clinical < 6:
        return False, "contributors_admin"
    inp = count_terms(tl, INPATIENT_TERMS)
    if inp >= 4 and clinical < 2 * inp:
        return False, "inpatient_surgical"
    if clinical < 2:
        return False, "low_clinical_signal"
    return True, "kept"


# ---------------------------------------------------------------- extraction
def extract_pdf(path: Path) -> list[dict]:
    """Extract lines with font-size so we can detect headings."""
    doc = fitz.open(path)
    pages = []
    for pno in range(doc.page_count):
        page = doc[pno]
        d = page.get_text("dict")
        lines = []
        for b in d.get("blocks", []):
            if b.get("type") != 0:
                continue
            for ln in b.get("lines", []):
                spans = [s for s in ln.get("spans", []) if s.get("text", "").strip()]
                if not spans:
                    continue
                txt = " ".join(s["text"].strip() for s in spans)
                size = max(s.get("size", 0) for s in spans)
                bold = any("bold" in s.get("font", "").lower() or (s.get("flags", 0) & 16) for s in spans)
                lines.append({"text": txt, "size": round(size, 1), "bold": bool(bold)})
        text = "\n".join(l["text"] for l in lines)
        pages.append({"page": pno + 1, "lines": lines, "text": text})
    meta = doc.metadata or {}
    doc.close()
    return pages, meta


def body_font_size(pages: list[dict]) -> float:
    sizes = [l["size"] for p in pages for l in p["lines"] if len(l["text"]) > 30]
    return statistics.median(sizes) if sizes else 10.0


def is_heading(line: dict, body: float) -> bool:
    t = line["text"].strip()
    if len(t) < 3 or len(t) > 110 or t.endswith((".", ",", ";")):
        return False
    if re.fullmatch(r"[\d\s.\-–]+", t):
        return False
    if line["size"] >= body * 1.18:
        return True
    return line["bold"] and line["size"] >= body * 0.98 and len(t.split()) <= 12 and t[0].isupper()


# ---------------------------------------------------------------- overlap audit
def minhash_of(text: str, num_perm: int = 64) -> MinHash:
    m = MinHash(num_perm=num_perm)
    toks = re.findall(r"\w+", text.lower())
    for i in range(max(0, len(toks) - 4)):
        m.update(" ".join(toks[i : i + 5]).encode())
    return m


# ---------------------------------------------------------------- chunking
def est_tokens(text: str) -> int:
    return int(len(text) / pipeline_config()["chunking"]["chars_per_token_estimate"]) + 1


def chunk_book(book: dict, pages: list[dict], kept_pages: set[int]) -> list[dict]:
    cfg = pipeline_config()["chunking"]
    lo, hi, ov = cfg["target_min_tokens"], cfg["target_max_tokens"], cfg["overlap_tokens"]
    body = body_font_size(pages)

    # Build a stream of (section_title, paragraph_text, page)
    sections: list[dict] = []
    cur = {"title": book["title"], "paras": []}
    for p in pages:
        if p["page"] not in kept_pages:
            # page boundary breaks continuity
            if cur["paras"]:
                sections.append(cur)
                cur = {"title": cur["title"], "paras": []}
            continue
        buf = []
        for ln in p["lines"]:
            if is_heading(ln, body):
                if buf:
                    cur["paras"].append((" ".join(buf), p["page"]))
                    buf = []
                if cur["paras"]:
                    sections.append(cur)
                cur = {"title": ln["text"].strip(), "paras": []}
            else:
                buf.append(ln["text"])
                if ln["text"].rstrip().endswith((".", ":", "?")) and len(" ".join(buf)) > 300:
                    cur["paras"].append((" ".join(buf), p["page"]))
                    buf = []
        if buf:
            cur["paras"].append((" ".join(buf), p["page"]))
    if cur["paras"]:
        sections.append(cur)

    # Merge tiny sections forward so chunks reach the min size, then split big ones.
    chunks: list[dict] = []
    sec_idx = 0
    pending: list[tuple[str, int]] = []
    pending_titles: list[str] = []

    def flush(paras, titles, force=False):
        nonlocal sec_idx
        if not paras:
            return
        text = "\n".join(t for t, _ in paras)
        if est_tokens(text) < lo * 0.5 and not force:
            return
        sec_idx += 1
        section_id = f"{book['slug']}__s{sec_idx:04d}"
        # split into windows of <= hi tokens with overlap
        window: list[tuple[str, int]] = []
        for para, pg in paras:
            # hard-split paragraphs that are too long
            pieces = [para]
            if est_tokens(para) > hi:
                sents = re.split(r"(?<=[.!?])\s+", para)
                pieces, acc = [], ""
                for s in sents:
                    if est_tokens(acc + " " + s) > hi * 0.9 and acc:
                        pieces.append(acc.strip())
                        acc = s
                    else:
                        acc += " " + s
                if acc.strip():
                    pieces.append(acc.strip())
            for pc in pieces:
                if window and est_tokens("\n".join(t for t, _ in window) + "\n" + pc) > hi:
                    chunks.append(make_chunk(book, section_id, titles, window))
                    # overlap: carry trailing paragraphs worth ~ov tokens
                    carry, tok = [], 0
                    for t, g in reversed(window):
                        if tok >= ov:
                            break
                        carry.insert(0, (t[-ov * 4 :] if est_tokens(t) > ov else t, g))
                        tok += est_tokens(t)
                    window = carry
                window.append((pc, pg))
        if window and est_tokens("\n".join(t for t, _ in window)) >= lo * 0.5:
            chunks.append(make_chunk(book, section_id, titles, window))

    for sec in sections:
        pending.extend(sec["paras"])
        pending_titles.append(sec["title"])
        if est_tokens("\n".join(t for t, _ in pending)) >= lo:
            flush(pending, pending_titles)
            pending, pending_titles = [], []
    flush(pending, pending_titles, force=True)
    return chunks


def make_chunk(book: dict, section_id: str, titles: list[str], window: list[tuple[str, int]]) -> dict:
    text = "\n".join(t for t, _ in window).strip()
    pages = [g for _, g in window]
    tl = text.lower()
    clinical = count_terms(tl, CLINICAL_TERMS)
    tier1 = count_terms(tl, TIER1_TERMS)
    bullets = len(re.findall(r"(^|\n)\s*([•\-–▪●]|\d+[.)])\s", text))
    numbers = len(re.findall(r"\b\d+(\.\d+)?\s?(mg|ml|kg|days?|hours?|weeks?|months?|%|/min|breaths)", tl))
    k = max(1, len(text) / 1000)
    density = round((clinical + 2 * tier1 + bullets + numbers) / k, 2)
    title = " / ".join(dict.fromkeys(t for t in titles if t))[:200]
    cid = hashlib.sha1(f"{section_id}|{text[:200]}".encode()).hexdigest()[:12]
    return {
        "chunk_id": f"{book['slug']}__{cid}",
        "section_id": section_id,
        "book": book["title"],
        "book_slug": book["slug"],
        "bucket": book["bucket"],
        "section_title": title,
        "page_range": f"{min(pages)}-{max(pages)}" if min(pages) != max(pages) else str(min(pages)),
        "tokens_est": est_tokens(text),
        "tier": "tier1" if tier1 >= 3 else "tier2",
        "tier1_hits": tier1,
        "density": density,
        "text": text,
    }


# ---------------------------------------------------------------- quota sampling
def select_chunks(chunks: list[dict], total_target: int, has_so: bool) -> None:
    q = pipeline_config()["quotas"]["with_standing_orders" if has_so else "without_standing_orders"]
    by_bucket = defaultdict(list)
    for c in chunks:
        by_bucket[c["bucket"]].append(c)
    for c in chunks:
        c["selected"] = False
    leftover = 0
    targets = {b: int(round(total_target * share)) for b, share in q.items()}
    for b, tgt in targets.items():
        pool = sorted(by_bucket.get(b, []), key=lambda c: -c["density"])
        for c in pool[:tgt]:
            c["selected"] = True
        leftover += max(0, tgt - len(pool))
    # redistribute leftover quota to any remaining chunks by density
    if leftover:
        rest = sorted((c for c in chunks if not c["selected"]), key=lambda c: -c["density"])
        for c in rest[:leftover]:
            c["selected"] = True


# ---------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inspect", action="store_true")
    ap.add_argument("--target", type=int, default=1400, help="primary chunks to select")
    ap.add_argument("--overlap-threshold", type=float, default=0.6)
    args = ap.parse_args()

    pdfs = sorted(RAW.glob("*.pdf"))
    if not pdfs:
        raise SystemExit(f"No PDFs in {RAW}")
    OUT_PAGES.mkdir(parents=True, exist_ok=True)
    OUT_CHUNKS.mkdir(parents=True, exist_ok=True)

    books = []
    for p in pdfs:
        pages, meta = extract_pdf(p)
        books.append(
            {"path": p, "title": p.stem, "slug": slug(p.name), "bucket": bucket_for(p.name),
             "pages": pages, "meta": meta}
        )
        print(f"{p.name}: {len(pages)} pages | bucket={bucket_for(p.name)} | title={meta.get('title')!r}")
        if args.inspect:
            first = " ".join(pg["text"] for pg in pages[:3])[:600].replace("\n", " ")
            print(f"   first pages: {first}\n")
    if args.inspect:
        return

    # 1) page filtering
    page_rows, dropped = [], []
    ranges_cfg = pipeline_config().get("page_ranges") or {}
    for b in books:
        n = len(b["pages"])
        b["kept"] = set()
        ranges = next((r for k, r in ranges_cfg.items() if k.lower() in b["path"].name.lower()), None)
        for pg in b["pages"]:
            if ranges and not any(lo <= pg["page"] <= hi for lo, hi in ranges):
                keep, reason = False, "outside_page_range"
            else:
                keep, reason = classify_page(pg["text"], pg["page"], n)
            page_rows.append({"book": b["title"], "page": pg["page"], "keep": keep, "reason": reason,
                              "chars": len(pg["text"]), "text": pg["text"]})
            if keep:
                b["kept"].add(pg["page"])
            else:
                dropped.append({"book": b["title"], "page": pg["page"], "reason": reason,
                                "preview": pg["text"][:160].replace("\n", " ")})

    # 2) cross-book overlap audit (near-duplicate pages): drop dup pages from the later/smaller book
    lsh = MinHashLSH(threshold=args.overlap_threshold, num_perm=64)
    overlap = Counter()
    order = sorted(books, key=lambda b: -len(b["kept"]))  # keep pages from the bigger book
    for b in order:
        for pg in b["pages"]:
            if pg["page"] not in b["kept"]:
                continue
            mh = minhash_of(pg["text"])
            hits = [h for h in lsh.query(mh) if not h.startswith(b["slug"] + "|")]
            if hits:
                other = hits[0].split("|")[0]
                overlap[(b["slug"], other)] += 1
                b["kept"].discard(pg["page"])
                dropped.append({"book": b["title"], "page": pg["page"], "reason": f"duplicate_of:{other}",
                                "preview": pg["text"][:160].replace("\n", " ")})
                continue
            lsh.insert(f"{b['slug']}|{pg['page']}", mh)

    write_jsonl(OUT_PAGES / "pages.jsonl", page_rows)
    with open(OUT_PAGES / "pdf_audit.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["book", "bucket", "pages", "kept_pages", "pdf_title_meta"])
        for b in books:
            w.writerow([b["title"], b["bucket"], len(b["pages"]), len(b["kept"]), b["meta"].get("title")])
        w.writerow([])
        w.writerow(["overlap_book", "duplicate_of", "pages_dropped"])
        for (a, o), n in overlap.most_common():
            w.writerow([a, o, n])

    # 3) chunking
    chunks = []
    for b in books:
        chunks.extend(chunk_book(b, b["pages"], b["kept"]))
    # de-dup chunk ids
    seen = set()
    chunks = [c for c in chunks if not (c["chunk_id"] in seen or seen.add(c["chunk_id"]))]

    has_so = any(b["bucket"] == "standing_orders" for b in books)
    select_chunks(chunks, args.target, has_so)
    write_jsonl(OUT_CHUNKS / "chunks.jsonl", chunks)

    with open(OUT_CHUNKS / "dropped_log.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["book", "page", "reason", "preview"])
        w.writeheader()
        w.writerows(dropped)

    # 4) summary
    rows = defaultdict(lambda: Counter())
    for c in chunks:
        key = (c["book"], c["bucket"])
        rows[key]["chunks"] += 1
        rows[key]["selected"] += c["selected"]
        rows[key]["tier1_selected"] += c["selected"] and c["tier"] == "tier1"
        rows[key]["tokens_selected"] += c["tokens_est"] if c["selected"] else 0
    with open(OUT_CHUNKS / "chunk_audit_summary.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["book", "bucket", "chunks", "selected", "tier1_selected", "tokens_selected"])
        for (bk, bu), c in sorted(rows.items()):
            w.writerow([bk, bu, c["chunks"], c["selected"], c["tier1_selected"], c["tokens_selected"]])

    sel = [c for c in chunks if c["selected"]]
    random.seed(7)
    sample = random.sample(sel, min(20, len(sel)))
    with open(OUT_CHUNKS / "spotcheck_20.md", "w", encoding="utf-8") as f:
        for c in sample:
            f.write(f"## {c['chunk_id']} | {c['book']} p{c['page_range']} | {c['tier']} | density {c['density']}\n")
            f.write(f"**Section:** {c['section_title']}\n\n```\n{c['text'][:2500]}\n```\n\n")

    reasons = Counter(d["reason"].split(":")[0] for d in dropped)
    print("\nDropped pages:", dict(reasons))
    print(f"Chunks total={len(chunks)} selected={len(sel)} "
          f"tier1_selected={sum(c['tier']=='tier1' for c in sel)}")
    print(f"Selected by bucket: {dict(Counter(c['bucket'] for c in sel))}")
    print(f"Outputs in {OUT_CHUNKS}")


if __name__ == "__main__":
    main()
