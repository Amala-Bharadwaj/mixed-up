"""Parse OpenStax Algebra and Trigonometry 2e section exercises into JSON.

Usage: python parse_openstax.py <path to osbooks-college-algebra-bundle> <out.json>
"""
import json
import re
import sys
from pathlib import Path

from lxml import etree

CNX = "http://cnx.rice.edu/cnxml"
MML = "http://www.w3.org/1998/Math/MathML"
COL = "http://cnx.rice.edu/collxml"
MD = "http://cnx.rice.edu/mdml"
NS = {"c": CNX, "m": MML, "col": COL, "md": MD}

HTML_TAGS = {"emphasis": "em", "term": "strong", "sub": "sub", "sup": "sup",
             "newline": "br", "list": "ul", "item": "li", "para": "p"}
SKIP_TAGS = {"figure", "media", "image", "table", "note", "footnote", "link"}


def local(el):
    return etree.QName(el).localname


def to_html(el):
    """Serialize a CNXML fragment to HTML with plain MathML."""
    out = []
    if el.text:
        out.append(escape(el.text))
    for child in el:
        name = local(child)
        if etree.QName(child).namespace == MML:
            out.append(mathml(child))
        elif name == "newline":
            out.append("<br>")
        else:
            tag = HTML_TAGS.get(name, "span")
            out.append(f"<{tag}>{to_html(child)}</{tag}>")
        if child.tail:
            out.append(escape(child.tail))
    return "".join(out)


def mathml(el):
    name = local(el)
    if name == "annotation" or name == "annotation-xml":
        return ""
    attrs = ""
    for k in ("mathvariant", "stretchy", "linethickness", "notation", "open", "close", "separators", "columnalign"):
        if el.get(k) is not None:
            attrs += f' {k}="{escape(el.get(k))}"'
    if name == "math":
        attrs += ' display="inline"'
    inner = escape(el.text or "") + "".join(mathml(c) + escape(c.tail or "") for c in el)
    return f"<{name}{attrs}>{inner}</{name}>"


def escape(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")


def linear(el):
    """Linear text for a fragment, with math written the way a student would type it."""
    name = local(el)
    if etree.QName(el).namespace == MML:
        kids = [linear(c) for c in el if local(c) not in ("annotation", "annotation-xml")]
        if name in ("mi", "mn", "mo", "mtext"):
            return " " + (el.text or "").strip() + " "
        if name == "msup":
            return f"{kids[0]} ^ ( {kids[1]} )" if len(kids) == 2 else " ".join(kids)
        if name == "msub":
            return f"{kids[0]} _ {kids[1]}" if len(kids) == 2 else " ".join(kids)
        if name == "mfrac":
            return f"( {kids[0]} ) / ( {kids[1]} )" if len(kids) == 2 else " ".join(kids)
        if name == "msqrt":
            return f" sqrt ( {' '.join(kids)} ) "
        if name == "mroot":
            return f" root ( {kids[0]} ) " if kids else ""
        if name == "mtable":
            return " matrix " + " ".join(kids)
        return " ".join(kids)
    parts = [el.text or ""]
    for c in el:
        parts.append(linear(c))
        parts.append(c.tail or "")
    return " ".join(parts)


def clean(s):
    s = s.replace("\u2212", "-").replace("\u00a0", " ")
    return re.sub(r"\s+", " ", s).strip()


def walk_collection(col_path):
    tree = etree.parse(str(col_path))
    sections = []

    def visit(node, chapter):
        for child in node:
            name = local(child)
            if name == "subcollection":
                title = child.find("md:title", NS).text
                visit(child.find("col:content", NS), title)
            elif name == "module":
                sections.append((chapter, child.get("document")))
            elif name == "content":
                visit(child, chapter)

    visit(tree.getroot().find("col:content", NS), None)
    return sections


def parse_module(path):
    doc = etree.parse(str(path)).getroot()
    title = clean("".join(doc.find("c:title", NS).itertext()))
    blocks = doc.xpath(".//c:section[@class='section-exercises']", namespaces=NS)
    items = []
    for block in blocks:
        for sub in block.xpath("./c:section", namespaces=NS):
            t = sub.find("c:title", NS)
            kind = clean("".join(t.itertext())) if t is not None else ""
            instruction = None
            for child in sub:
                name = local(child)
                if name == "para":
                    instruction = child
                elif name == "exercise":
                    items.append((kind, instruction, child))
    out = []
    for kind, instruction, ex in items:
        problem = ex.find("c:problem", NS)
        if problem is None:
            continue
        if any(local(e) in SKIP_TAGS for e in problem.iter() if isinstance(e.tag, str)):
            continue
        solution = ex.find("c:solution", NS)
        if solution is not None and any(local(e) in SKIP_TAGS for e in solution.iter() if isinstance(e.tag, str)):
            solution = None
        text = clean(linear(problem))
        if len(text) < 2:
            continue
        out.append({
            "id": ex.get("id"),
            "kind": kind,
            "instruction_html": to_html(instruction) if instruction is not None else "",
            "instruction_text": clean(linear(instruction)) if instruction is not None else "",
            "html": to_html(problem),
            "text": text,
            "answer_html": to_html(solution) if solution is not None else None,
        })
    return title, out


def main(root, out_path):
    root = Path(root)
    order = walk_collection(root / "collections" / "algebra-and-trigonometry-2e.collection.xml")
    sections, exercises = [], []
    chapter_no, last_chapter, sec_no = 0, None, 0
    for chapter, module in order:
        if chapter is None:
            continue
        if chapter != last_chapter:
            chapter_no += 1
            sec_no = 0
            last_chapter = chapter
        sec_no += 1
        title, exs = parse_module(root / "modules" / module / "index.cnxml")
        if not exs:
            continue
        sid = len(sections)
        sections.append({"id": sid, "module": module, "chapter": chapter, "chapter_no": chapter_no,
                         "number": f"{chapter_no}.{sec_no - 1}", "title": title})
        for e in exs:
            e["section"] = sid
            exercises.append(e)
    Path(out_path).write_text(json.dumps({"sections": sections, "exercises": exercises}), encoding="utf-8")
    print(len(sections), "sections,", len(exercises), "exercises,",
          sum(e["answer_html"] is not None for e in exercises), "with answers")


if __name__ == "__main__":
    main(*sys.argv[1:])
