"""Screen the current article and optional PDFs. A successful check is not author approval."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import unicodedata

if __package__:
    from .package import AUTHOR, tex_files
else:
    from package import AUTHOR, tex_files


RESPONSIBILITY = "The authors assume responsibility for all content."
PLACEHOLDERS = r"\b(?:tbd|todo|placeholder|insert name|author names?|research manuscript|anonymous)\b"


def compact(text):
    return " ".join(unicodedata.normalize("NFKC", text).split())


def tex_arg(text, command):
    start = re.search(r"\\"+command+r"\s*\{", text)
    if not start:
        return ""
    level = 1
    for i in range(start.end(), len(text)):
        if text[i-1] != "\\":
            level += int(text[i] == "{")-int(text[i] == "}")
            if not level:
                return text[start.end():i]
    raise ValueError(f"Unclosed argument for {command}")


def source_report(files):
    problems = []
    clean = {k: re.sub(r"(?<!\\)%[^\n]*", "", v.decode("utf-8")) for k, v in files.items()}
    text = clean["article.tex"]
    combined = compact(" ".join(clean.values()))
    title = tex_arg(text, "title")
    plain_title = compact(title.partition(r"\thanks")[0])
    author = tex_arg(text, "author")
    header = re.search(r"\\headers\s*\{([^{}]*)\}\s*\{([^{}]*)\}", text)
    if not plain_title:
        problems.append("Missing title")
    if not re.search(r"[^\W\d_]", re.sub(r"\\[a-zA-Z]+", "", author)) or re.search(PLACEHOLDERS, author, re.I):
        problems.append("Missing human author names")
    elif AUTHOR not in compact(author):
        problems.append("Check spelling and order of the confirmed author name")
    if "@" not in author:
        problems.append("Check corresponding author contact details")
    note = tex_arg(author, "thanks") or tex_arg(author, "footnote")
    # A contact-only note should not satisfy the separate address check.
    address = re.sub(r"\\href\{mailto:[^}]*\}\{(?:[^{}]|\{[^{}]*\})*\}", "", note)
    address = re.sub(r"[^\s{}]+@[^\s{}]+|\\[A-Za-z]+", "", address)
    address = re.sub(r"\b(?:correspondence|corresponding author|contact|e-?mail)\b", "", address, flags=re.I)
    if not re.search(r"[^\W\d_]{3,}", address):
        problems.append("Affiliation or independent status and complete address need human confirmation")
    if not header or not header[1].strip() or len(header[1]) > 50:
        problems.append("Check the abbreviated title (up to 50 characters)")
    if not header or not header[2].strip() or re.search(PLACEHOLDERS, header[2], re.I):
        problems.append("Supply the running author header")
    if not re.search(r"\\thanks\b", title) or not re.search("technical report|prior work|earlier|previous",
                                                          compact(title), re.I):
        problems.append("Check first-page disclosure of the related public versions")
    abstract = ""
    for env in ("abstract", "keywords", "MSCcodes"):
        m = re.search(r"\\begin\{"+env+r"\}(.+?)\\end\{"+env+r"\}", text, flags=re.S)
        if not m or not m[1].strip():
            problems.append("Missing "+env)
        elif env == "abstract":
            abstract = m[1].strip()
    if len(abstract.split()) > 250 or re.search(r"\n\s*\n|\\par\b", abstract):
        problems.append("Check the abstract (one paragraph, up to 250 words)")
    if "Disclosure on AI Use" not in combined or "Codex" not in combined:
        problems.append("Check disclosure of actual AI assistance")
    if RESPONSIBILITY not in combined:
        problems.append("Human responsibility confirmation is absent")
    if not re.search(r"\\begin\{thebibliography\}", combined):
        problems.append("Missing bibliography")
    return dict(title=plain_title, abstract_words=len(abstract.split()),
                short_title_characters=len(header[1]) if header else None,
                tex_inputs=len(files), blockers=problems)


def lengths(total_pages, body_pages, body_lines):
    problems = []
    if total_pages >= 30:
        problems.append("Total length reaches 30 pages")
    if body_pages is None or body_lines is None:
        problems.append("Check SIAM line numbering and the beginning of references")
    elif body_pages > 20 and body_lines >= 700:
        problems.append("Initial submission exceeds both body length alternatives")
    return problems


def pdf_report(path, title, *, letter=False, table=None):
    import pymupdf
    problems = []
    with pymupdf.open(path) as pdf:
        require_text = []
        line_numbers = []
        refs = False
        for number, page in enumerate(pdf, 1):
            words = page.get_text("words")
            if not words:
                problems.append(f"Blank or image-only page {number}")
            # In the official review class line numbers end near 62 bp.
            require_text.append(compact(" ".join(w[4] for w in words
                                                if letter or w[2] >= 67 or not w[4].isdecimal())))
            if letter or refs:
                continue
            reference = next((w[1] for w in words if w[4] == "REFERENCES"), None)
            for w in words:
                if w[2] < 67 and w[4].isdecimal() and (reference is None or w[1] < reference-2):
                    line_numbers.append((int(w[4]), number))
            refs = reference is not None
        first = require_text[0] if require_text else ""
        text = compact(" ".join(require_text))
        info = dict(pages=len(pdf), sha256=sha256(path.read_bytes()).hexdigest())
    # Normalize hyphenation and whitespace only for text comparisons.
    normalize = lambda s: re.sub(r"[\s\-–]", "", s.casefold())
    if not title or normalize(title) not in normalize(first):
        problems.append("Check article title in "+path.name)
    if normalize(AUTHOR) not in normalize(text if letter else first):
        problems.append("Check confirmed author name in "+path.name)
    if not re.search(r"technical report|preprint|previous|earlier", first if not letter else text, re.I):
        problems.append("Check public-version disclosure in "+path.name)
    if letter:
        if re.search(r"\bdraft for\b|editorial preparation|"
                     r"author confirmation required|for author review|\[name\b", text, re.I):
            problems.append("Letter appears to contain preparation notes or placeholder text")
        if "@" not in text:
            info["advisory"] = "Confirm the contact route for editorial correspondence"
    else:
        body_pages = line_numbers[-1][1] if refs and line_numbers else None
        body_lines = line_numbers[-1][0] if refs and line_numbers else None
        info.update(body_pages=body_pages, last_body_line=body_lines)
        problems.extend(lengths(info["pages"], body_pages, body_lines))
        if line_numbers and [n for n, _ in line_numbers] != list(range(1, line_numbers[-1][0]+1)):
            problems.append("Manually inspect discontinuous review line numbering")
        if "RESEARCH MANUSCRIPT" in text:
            problems.append("Running author placeholder in PDF")
        if normalize(RESPONSIBILITY) not in normalize(text):
            problems.append("Responsibility confirmation absent from PDF")
        if normalize("Disclosure on AI Use") not in normalize(text):
            problems.append("AI disclosure missing from PDF")
        if "??" in text:
            problems.append("Possible unresolved cross-reference in PDF")
        if table is not None:
            rows = [compact(row.replace("&", "").replace("\\", ""))
                    for row in table.decode().splitlines() if re.match(r"\d+\.\d+ &", row)]
            if len(rows) != 3 or not all(row in text for row in rows):
                problems.append("PDF decision table differs from the checked TeX table")
    return info, problems


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", type=Path, help="Final manuscript in the official review class")
    parser.add_argument("--letter", type=Path, help="Cover letter PDF")
    parser.add_argument("--strict", action="store_true", help="Exit 1 on missing PDFs or detected issues")
    args = parser.parse_args()
    files = tex_files()
    report = source_report(files)
    for name, path in (("manuscript", args.pdf), ("letter", args.letter)):
        if path is None or not path.is_file():
            report["blockers"].append("No "+name+" PDF inspected")
            continue
        report[name], issues = pdf_report(path, report["title"], letter=name == "letter",
                                         table=files["verified_full_table.tex"])
        report["blockers"].extend(issues)
    report["manual_review"] = [
        "Human verification of proofs, results, figures, references and all AI-assisted work",
        "Confirm all contributors, contact details, overlap and permissions",
        "Confirm funding sources and any required acknowledgments with the author",
        "Confirm conflicts of interest and any disclosures to the editorial office",
        "Inspect the final PDFs and the current journal and supplementary material instructions",
    ]
    print(json.dumps(report, indent=2))
    if args.strict and report["blockers"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
