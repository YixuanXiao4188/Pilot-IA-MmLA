#!/usr/bin/env python3
"""Compose the final paper in ACM's official, single-column Word template.

The source DOCX is immutable. This builder replaces the authorized example body
and metadata in its OOXML package while preserving native styles (apart from
documented O-to-G font compatibility aliases), numbering, theme, section
geometry, and page-number footers. No font-size or margin
compression is applied to meet a page target; edit manuscript.json instead.

Usage:
  python compose_final_paper.py --template /path/acm_submission_template.docx

JSON format: title, optional authors/affiliation, abstract, sections, references.
Each section accepts heading, level (1 or 2), and paragraphs or blocks. Blocks
accept type=paragraph/heading/table/page_break. Table blocks accept caption,
columns (strings), rows (lists), and optional relative column widths.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
from zipfile import ZipFile, ZIP_DEFLATED

from lxml import etree as ET


W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
R = "http://schemas.openxmlformats.org/package/2006/relationships"
NS = {"w": W}
XML_SPACE = "{http://www.w3.org/XML/1998/namespace}space"
SOURCE_SHA256 = "05e757a3c93f9cbf9dbca257009d48d141f311b1132f8396b8cdb2fbac9ef0e9"
ROLE_STYLES = {
    "title": "Titledocument", "authors": "Authors", "affiliation": "Affiliation",
    "abstract": "Abstract", "heading1": "Head1", "heading2": "Head2",
    "paragraph": "Para", "post_heading": "PostHeadPara",
    "table_caption": "TableCaption", "table_cell": "TableCell",
    "reference_heading": "ReferenceHead", "reference": "Bibentry",
    "keywords": "KeyWords",
}
PRESERVE_PARTS = (
    "word/numbering.xml", "word/theme/theme1.xml",
    "word/footer1.xml", "word/footer2.xml",
)
FONT_ALIASES = {"Linux Libertine O": "Linux Libertine G", "Linux Biolinum O": "Linux Biolinum G"}


def w(name: str) -> str:
    return f"{{{W}}}{name}"


def serialize(node) -> bytes:
    return ET.tostring(node, xml_declaration=True, encoding="UTF-8", standalone=True)


def plain_text(value) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        return str(value.get("text", value.get("name", "")))
    if isinstance(value, list):
        return "".join(plain_text(v) for v in value)
    return str(value)


class Composer:
    def __init__(self, template: Path):
        self.template = template
        digest = hashlib.sha256(template.read_bytes()).hexdigest()
        if digest != SOURCE_SHA256:
            raise ValueError("Unexpected ACM template bytes; obtain the verified official source.")
        with ZipFile(template) as z:
            self.original = {name: z.read(name) for name in z.namelist()}
        self.document = ET.fromstring(self.original["word/document.xml"])
        self.body = self.document.find("w:body", NS)
        self.section = deepcopy(self.body.find("w:sectPr", NS))
        self.prototypes = {}
        for role, style in ROLE_STYLES.items():
            candidates = self.document.xpath(
                f'.//w:p[w:pPr/w:pStyle[@w:val="{style}"]]', namespaces=NS
            )
            if not candidates:
                raise ValueError(f"Template lacks native role {role} / {style}")
            # Choose the example with the fewest local formatting exceptions.
            self.prototypes[role] = min(
                candidates, key=lambda p: len(p.find("w:pPr", NS))
            )
        self.table_prototype = self.document.find(".//w:tbl", NS)
        self.cell_prototype = self.table_prototype.find("w:tr", NS).findall("w:tc", NS)[1]
        for child in list(self.body):
            self.body.remove(child)
        self.paragraph_count = 0
        self.table_count = 0

    def paragraph(self, value, role="paragraph", *, bold=False):
        source = self.prototypes[role]
        p = deepcopy(source)
        for key in list(p.attrib):
            del p.attrib[key]
        ppr = p.find("w:pPr", NS)
        if role == "reference":
            ET.SubElement(ppr, w("keepLines"))
        # Remove example content, fields, bookmarks and author footnote markers.
        for child in list(p):
            if child is not ppr:
                p.remove(child)
        source_run = next(
            (r for r in source.findall("w:r", NS)
             if r.find("w:t", NS) is not None), None
        )
        base_rpr = source_run.find("w:rPr", NS) if source_run is not None else None
        if role == "keywords":
            base_rpr = None  # The source label is bold; keyword values are regular.
        pieces = value if isinstance(value, list) else [value]
        for piece in pieces:
            r = ET.SubElement(p, w("r"))
            attrs = piece if isinstance(piece, dict) else {}
            rpr = deepcopy(base_rpr) if base_rpr is not None else ET.Element(w("rPr"))
            for prop in ("bold", "italic"):
                if attrs.get(prop) or (prop == "bold" and bold):
                    ET.SubElement(rpr, w("b" if prop == "bold" else "i"))
            if len(rpr):
                r.append(rpr)
            text = plain_text(piece)
            for j, line in enumerate(text.split("\n")):
                if j:
                    ET.SubElement(r, w("br"))
                t = ET.SubElement(r, w("t"))
                t.set(XML_SPACE, "preserve")
                t.text = line
        self.paragraph_count += 1
        return p

    def add_paragraph(self, value, role="paragraph"):
        self.body.append(self.paragraph(value, role))

    def table(self, block):
        columns = block.get("columns", block.get("headers", []))
        rows = block.get("rows", [])
        if not columns or any(len(row) != len(columns) for row in rows):
            raise ValueError("A table needs columns and consistent row lengths")
        if block.get("caption"):
            self.add_paragraph(block["caption"], "table_caption")
        tbl = ET.Element(w("tbl"))
        tblpr = deepcopy(self.table_prototype.find("w:tblPr", NS))
        tbl.append(tblpr)
        layout = tblpr.find("w:tblLayout", NS)
        if layout is None:
            layout = ET.SubElement(tblpr, w("tblLayout"))
        layout.set(w("type"), "fixed")
        weights = block.get("widths", [2.5] + [1] * (len(columns) - 1))
        if len(weights) != len(columns) or min(weights) <= 0:
            raise ValueError("Table widths must contain one positive weight per column")
        widths = [round(8640 * x / sum(weights)) for x in weights]
        widths[-1] = 8640 - sum(widths[:-1])
        grid = ET.SubElement(tbl, w("tblGrid"))
        for width in widths:
            ET.SubElement(grid, w("gridCol")).set(w("w"), str(width))
        for row_i, row in enumerate([columns] + rows):
            tr = ET.SubElement(tbl, w("tr"))
            trpr = ET.SubElement(tr, w("trPr"))
            ET.SubElement(trpr, w("cantSplit"))
            if row_i == 0:
                ET.SubElement(trpr, w("tblHeader"))
            for col_i, value in enumerate(row):
                tc = ET.SubElement(tr, w("tc"))
                tcpr = deepcopy(self.cell_prototype.find("w:tcPr", NS))
                tcpr.find("w:tcW", NS).set(w("w"), str(widths[col_i]))
                borders = tcpr.find("w:tcBorders", NS)
                if row_i != 0 and borders is not None:
                    tcpr.remove(borders)
                if row_i == len(rows):
                    if borders is None or row_i != 0:
                        borders = ET.SubElement(tcpr, w("tcBorders"))
                    bottom = ET.SubElement(borders, w("bottom"))
                    for key, val in {"val": "single", "sz": "4", "color": "auto"}.items():
                        bottom.set(w(key), val)
                tc.append(tcpr)
                p = self.paragraph(value, "table_cell", bold=row_i == 0)
                ppr = p.find("w:pPr", NS)
                ind = ppr.find("w:ind", NS)
                if ind is None:
                    ind = ET.SubElement(ppr, w("ind"))
                ind.set(w("firstLine"), "0")
                # Native template first column is indented; data cells are flush.
                jc = ppr.find("w:jc", NS)
                if jc is None:
                    jc = ET.SubElement(ppr, w("jc"))
                jc.set(w("val"), "left")
                tc.append(p)
        self.body.append(tbl)
        self.table_count += 1

    def block(self, block, *, first=False):
        if isinstance(block, str) or isinstance(block, list):
            self.add_paragraph(block, "post_heading" if first else "paragraph")
            return
        kind = block.get("type", "paragraph")
        if kind in ("paragraph", "p"):
            self.add_paragraph(block.get("runs", block.get("text", "")),
                               "post_heading" if first else "paragraph")
        elif kind in ("heading", "h1", "h2"):
            level = block.get("level", 2 if kind == "h2" else 1)
            text = re.sub(r"^\d+(?:\.\d+)*\s+", "", block["text"])
            self.add_paragraph(text, "heading2" if level == 2 else "heading1")
        elif kind == "table":
            self.table(block)
        elif kind == "page_break":
            p = self.paragraph("", "paragraph")
            ET.SubElement(p.find("w:pPr", NS), w("pageBreakBefore"))
            self.body.append(p)
        else:
            raise ValueError(f"Unsupported manuscript block: {kind}")

    def compose(self, data, destination: Path, manifest: Path | None = None):
        self.add_paragraph(data["title"], "title")
        authors = data.get("authors", [])
        if isinstance(authors, str):
            authors = [authors]
        if authors:
            self.add_paragraph(", ".join(plain_text(a) for a in authors), "authors")
        affiliations = data.get("affiliations", data.get("affiliation", []))
        if isinstance(affiliations, str):
            affiliations = [affiliations]
        for affiliation in affiliations:
            if plain_text(affiliation).strip():
                self.add_paragraph(affiliation, "affiliation")
        if data.get("abstract"):
            self.add_paragraph(data["abstract"], "abstract")
        if data.get("keywords"):
            keys = data["keywords"]
            self.add_paragraph([{"text": "Keywords: ", "bold": True},
                                {"text": ", ".join(keys) if isinstance(keys, list) else keys}], "keywords")
        for section in data.get("sections", []):
            if section.get("heading"):
                heading = re.sub(r"^\d+(?:\.\d+)*\s+", "", section["heading"])
                self.add_paragraph(heading, "heading2" if section.get("level") == 2 else "heading1")
            for i, block in enumerate(section.get("blocks", section.get("paragraphs", []))):
                self.block(block, first=i == 0)
        if data.get("references"):
            self.add_paragraph("REFERENCES", "reference_heading")
            for reference in data["references"]:
                text = plain_text(reference)
                if re.match(r"^\s*\[\d+\]", text):
                    raise ValueError("Reference indices are provided by ACM native numbering; remove manual [n].")
                self.add_paragraph(text, "reference")
        self.body.append(self.section)
        replacements = {"word/document.xml": serialize(self.document)}
        rels = ET.fromstring(self.original["word/_rels/document.xml.rels"])
        for rel in list(rels):
            if rel.get("Type", "").endswith(("/image", "/hyperlink")):
                rels.remove(rel)
        replacements["word/_rels/document.xml.rels"] = serialize(rels)
        # The template author note is unsupported here. Keep only separator notes.
        for name, tag in (("word/footnotes.xml", "footnote"), ("word/endnotes.xml", "endnote")):
            note_root = ET.fromstring(self.original[name])
            for note in list(note_root):
                if int(note.get(w("id"), "0")) > 0:
                    note_root.remove(note)
            replacements[name] = serialize(note_root)
        core = ET.fromstring(self.original["docProps/core.xml"])
        dc = "http://purl.org/dc/elements/1.1/"
        cp = "http://schemas.openxmlformats.org/package/2006/metadata/core-properties"
        for tag, value in ((f"{{{dc}}}title", data["title"]),
                           (f"{{{dc}}}creator", ", ".join(plain_text(a) for a in authors)),
                           (f"{{{dc}}}subject", "Final course project paper"),
                           (f"{{{dc}}}description", "InterviewPilot pilot study; content from manuscript.json."),
                           (f"{{{cp}}}keywords", "InterviewPilot; MMLA; interaction analysis"),
                           (f"{{{cp}}}lastModifiedBy", "InterviewPilot project")):
            node = core.find(tag)
            if node is None:
                node = ET.SubElement(core, tag)
            node.text = value
        replacements["docProps/core.xml"] = serialize(core)
        # The bundled renderer ships Graphite G variants, not O. Use that same
        # family design in this task-local copy rather than unrelated fallbacks.
        for name in ("word/styles.xml", "word/fontTable.xml", "word/document.xml"):
            tree = ET.fromstring(replacements.get(name, self.original[name]))
            for node in tree.iter():
                for key, value in list(node.attrib.items()):
                    if value in FONT_ALIASES:
                        node.set(key, FONT_ALIASES[value])
            replacements[name] = serialize(tree)
        app = ET.fromstring(self.original["docProps/app.xml"])
        stale = {"Pages", "Words", "Characters", "Lines", "Paragraphs",
                 "CharactersWithSpaces", "HeadingPairs", "TitlesOfParts", "TotalTime"}
        for node in list(app):
            if ET.QName(node).localname in stale:
                app.remove(node)
        replacements["docProps/app.xml"] = serialize(app)
        remove = {n for n in self.original if n.startswith("word/media/")}
        types = ET.fromstring(self.original["[Content_Types].xml"])
        for child in list(types):
            if child.get("PartName", "").lstrip("/") in remove:
                types.remove(child)
        replacements["[Content_Types].xml"] = serialize(types)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with ZipFile(destination, "w", ZIP_DEFLATED) as out:
            for name, value in self.original.items():
                if name not in remove:
                    out.writestr(name, replacements.get(name, value))
        with ZipFile(destination) as out:
            for name in PRESERVE_PARTS:
                assert out.read(name) == self.original[name], f"Preserve-only part changed: {name}"
            final_document = ET.fromstring(out.read("word/document.xml"))
            assert ET.tostring(final_document.find("w:body/w:sectPr", NS)) == ET.tostring(self.section)
            for name in ("word/styles.xml", "word/fontTable.xml"):
                restored = ET.fromstring(out.read(name))
                for node in restored.iter():
                    for key, value in list(node.attrib.items()):
                        if value in FONT_ALIASES.values():
                            node.set(key, next(k for k, v in FONT_ALIASES.items() if v == value))
                original = ET.fromstring(self.original[name])
                assert ET.tostring(restored, method="c14n") == ET.tostring(original, method="c14n"), name
        record = {
            "template_sha256": SOURCE_SHA256,
            "output_sha256": hashlib.sha256(destination.read_bytes()).hexdigest(),
            "generated_utc": datetime.now(timezone.utc).isoformat(),
            "paragraph_count": self.paragraph_count,
            "table_count": self.table_count,
            "preserved_parts": list(PRESERVE_PARTS),
            "modified_parts": sorted(replacements),
            "removed_template_media": sorted(remove),
            "role_styles": ROLE_STYLES,
            "font_compatibility_exception": FONT_ALIASES,
            "visible_word_count": len(re.findall(r"\S+", " ".join(
                node.text or "" for node in final_document.iter(w("t"))))),
            "note": "No font, spacing or section margin compression; page target requires editorial changes.",
        }
        if manifest:
            manifest.parent.mkdir(parents=True, exist_ok=True)
            manifest.write_text(json.dumps(record, indent=2) + "\n")
        return record


def main():
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manuscript", type=Path, default=Path(__file__).with_name("manuscript.json"))
    parser.add_argument("--template", type=Path, default=root / ".local-data/final-submission-2026-12-08/acm_submission_template.docx")
    parser.add_argument("--output", type=Path, default=root / "final-submission/FINAL-PAPER.docx")
    parser.add_argument("--manifest", type=Path, default=root / ".local-data/final-submission-2026-12-08/template-build-manifest.json")
    args = parser.parse_args()
    data = json.loads(args.manuscript.read_text())
    result = Composer(args.template).compose(data, args.output, args.manifest)
    result["manuscript_sha256"] = hashlib.sha256(args.manuscript.read_bytes()).hexdigest()
    args.manifest.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"output": str(args.output), "tables": result["table_count"],
                      "preserved_parts": len(result["preserved_parts"])}))


if __name__ == "__main__":
    main()
