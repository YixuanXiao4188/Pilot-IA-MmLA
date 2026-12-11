#!/usr/bin/env python3
"""Compose an illustrated, editable paper from the supplied SIGCHI template.

Only the authorized sample body and document metadata are replaced. Native
styles, typography, numbering, theme and section geometry remain unchanged.
Full-width exhibits clone the reference's continuous section patterns.
The PDF must subsequently be rendered from this exact DOCX and visually checked.

Required Python packages: lxml, Pillow.
"""

from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
from zipfile import ZipFile, ZIP_DEFLATED

from lxml import etree as E
from PIL import Image


N = {
    "w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main",
    "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
    "pr": "http://schemas.openxmlformats.org/package/2006/relationships",
    "wp": "http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing",
    "a": "http://schemas.openxmlformats.org/drawingml/2006/main",
    "pic": "http://schemas.openxmlformats.org/drawingml/2006/picture",
}
SOURCE_SHA256 = "b6b9c475cf130cb3973547e0d6c72fb1967c9ed171b9ead5fc9087c04fcb4217"
ROLES = {
    "title": "Title", "authors": "AuthorName", "affiliation": "AuthorAffiliation",
    "heading1": "Heading1", "heading2": "Heading2", "heading3": "Heading3",
    "caption": "Caption", "table": "TableText", "reference": "References",
}
EMU_PER_INCH = 914400
PAGE_MARGIN = {"top": "1224", "bottom": "1440", "left": "1080", "right": "1080"}


def q(prefix, name):
    return f"{{{N[prefix]}}}{name}"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def xml(node):
    return E.tostring(node, encoding="UTF-8", xml_declaration=True, standalone=True)


def text_value(value):
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        return str(value.get("text", value.get("name", "")))
    if isinstance(value, list):
        return "".join(text_value(x) for x in value)
    return str(value)


def set_prop(parent, name, **attrs):
    node = parent.find(f"w:{name}", N)
    if node is None:
        node = E.SubElement(parent, q("w", name))
    for key, value in attrs.items():
        node.set(q("w", key), str(value))
    return node


class IllustratedPaper:
    def __init__(self, template: Path, manuscript_path: Path):
        self.template = template
        self.manuscript_path = manuscript_path.resolve()
        if sha(template.read_bytes()) != SOURCE_SHA256:
            raise ValueError("The supplied SIGCHI reference does not match the verified template hash.")
        with ZipFile(template) as z:
            self.original = {name: z.read(name) for name in z.namelist()}
        self.document = E.fromstring(self.original["word/document.xml"])
        self.body = self.document.find("w:body", N)
        self.rels = E.fromstring(self.original["word/_rels/document.xml.rels"])
        for rel in list(self.rels):
            if rel.get("Type", "").endswith(("/image", "/hyperlink")):
                self.rels.remove(rel)
        self.next_rel = 100
        self.prototypes = {}
        for role, style in ROLES.items():
            candidates = self.document.xpath(
                f'.//w:p[w:pPr/w:pStyle[@w:val="{style}"]]', namespaces=N
            )
            if not candidates:
                raise ValueError(f"Missing native role: {style}")
            # The first reference has instructional red text. The second has
            # the native bracketed numbering and ordinary bibliography runs.
            self.prototypes[role] = candidates[1] if role == "reference" else candidates[0]
        body_candidates = [p for p in self.body.findall("w:p", N)
                           if "Please use 10-point" in "".join(p.itertext())]
        self.prototypes["body"] = body_candidates[0]
        self.data_table = self.document.findall(".//w:tbl", N)[1]
        self.prototypes["table"] = self.data_table.findall("w:tr", N)[1].find("w:tc/w:p", N)
        self.inline = self.document.find(".//wp:inline", N)
        self.image_paragraph = self.inline
        while self.image_paragraph.tag != q("w", "p"):
            self.image_paragraph = self.image_paragraph.getparent()
        sections = self.document.findall(".//w:sectPr", N)
        self.section_patterns = {
            "title": deepcopy(sections[0]), "column": deepcopy(sections[1]),
            "full": deepcopy(sections[2]), "final": deepcopy(sections[3]),
        }
        for section in self.section_patterns.values():
            for tag in ("headerReference", "footerReference"):
                for item in section.findall(f"w:{tag}", N):
                    section.remove(item)
        self.break_patterns = {}
        for name, section in zip(("title", "column", "full"), sections[:3]):
            self.break_patterns[name] = deepcopy(section.getparent().getparent())
        for item in list(self.body):
            self.body.remove(item)
        self.added_parts = {}
        self.assets = []
        self.figure_count = 0
        self.table_count = 0
        self.current_span = "column"
        self.section_count = 1

    def relationship(self, target, kind, external=False):
        rel_id = f"rId{self.next_rel}"
        self.next_rel += 1
        rel = E.SubElement(self.rels, q("pr", "Relationship"))
        rel.set("Id", rel_id)
        rel.set("Type", N["r"] + "/" + kind)
        rel.set("Target", target)
        if external:
            rel.set("TargetMode", "External")
        return rel_id

    def paragraph(self, value, role="body", *, bold=False, keep_next=False):
        source = self.prototypes[role]
        p = deepcopy(source)
        p.attrib.clear()
        ppr = p.find("w:pPr", N)
        if ppr is None:
            ppr = E.Element(q("w", "pPr"))
            p.insert(0, ppr)
        for part in list(p):
            if part is not ppr:
                p.remove(part)
        for section in ppr.findall("w:sectPr", N):
            ppr.remove(section)
        if keep_next:
            set_prop(ppr, "keepNext")
        if role in ("caption", "reference"):
            set_prop(ppr, "keepLines")
        # Reuse directly applied ordinary run properties from the native role.
        run_source = next((r for r in source.findall("w:r", N)
                           if r.find("w:t", N) is not None), None)
        base_rpr = run_source.find("w:rPr", N) if run_source is not None else None
        pieces = value if isinstance(value, list) else [value]
        for piece in pieces:
            attrs = piece if isinstance(piece, dict) else {}
            parent = p
            if attrs.get("url"):
                parent = E.SubElement(p, q("w", "hyperlink"))
                parent.set(q("r", "id"), self.relationship(attrs["url"], "hyperlink", True))
            r = E.SubElement(parent, q("w", "r"))
            rpr = deepcopy(base_rpr) if base_rpr is not None else E.Element(q("w", "rPr"))
            if attrs.get("bold") or bold:
                set_prop(rpr, "b")
            if attrs.get("italic"):
                set_prop(rpr, "i")
            if attrs.get("url"):
                set_prop(rpr, "rStyle", val="Hyperlink")
                if role == "reference":
                    set_prop(rpr, "color", val="000000")
            if len(rpr):
                r.append(rpr)
            for i, line in enumerate(text_value(piece).split("\n")):
                if i:
                    E.SubElement(r, q("w", "br"))
                t = E.SubElement(r, q("w", "t"))
                t.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
                t.text = line
        return p

    def add_paragraph(self, value, role="body", **kwargs):
        self.body.append(self.paragraph(value, role, **kwargs))

    def section_break(self, pattern):
        p = deepcopy(self.break_patterns[pattern])
        p.attrib.clear()
        ppr = p.find("w:pPr", N)
        for node in list(p):
            if node is not ppr:
                p.remove(node)
        old = ppr.find("w:sectPr", N)
        ppr.remove(old)
        ppr.append(deepcopy(self.section_patterns[pattern]))
        self.body.append(p)
        self.section_count += 1

    def exhibit_span(self, span, before):
        if span not in ("column", "full"):
            raise ValueError("Exhibit span must be 'column' or 'full'")
        if span == "full":
            self.section_break("column" if before else "full")

    def figure(self, block):
        span = block.get("span", "column")
        path = Path(block["path"])
        if not path.is_absolute():
            path = self.manuscript_path.parent / path
        path = path.resolve()
        image_bytes = path.read_bytes()
        with Image.open(path) as im:
            width_px, height_px = im.size
            image_format = im.format
        if image_format not in ("PNG", "JPEG"):
            raise ValueError("Use supplied PNG/JPEG scientific figures, not unsupported picture formats")
        max_width = 7.0 if span == "full" else 3.35
        width_in = float(block.get("width_inches", max_width))
        if width_in <= 0 or width_in > max_width + 0.001:
            raise ValueError(f"Figure exceeds the {span} width: {width_in}")
        height_in = width_in * height_px / width_px
        if height_in > 7.8:
            raise ValueError("Figure is too tall for a page at readable scale; redesign it rather than crop")
        # A paragraph immediately before a wide exhibit must not leave only its
        # final sentence above the image after the continuous section switch.
        if span == "full" and len(self.body):
            prior = self.body[-1]
            if prior.tag == q("w", "p") and prior.findall(".//w:t", N):
                ppr = prior.find("w:pPr", N)
                if ppr is None:
                    ppr = E.Element(q("w", "pPr")); prior.insert(0, ppr)
                set_prop(ppr, "keepLines")
        self.exhibit_span(span, True)
        self.figure_count += 1
        extension = "png" if image_format == "PNG" else "jpg"
        media = f"word/media/study-figure-{self.figure_count}.{extension}"
        self.added_parts[media] = image_bytes
        rel_id = self.relationship(media.removeprefix("word/"), "image")
        p = deepcopy(self.image_paragraph)
        p.attrib.clear()
        ppr = p.find("w:pPr", N)
        if ppr is None:
            ppr = E.Element(q("w", "pPr"))
            p.insert(0, ppr)
        for node in list(p):
            if node is not ppr:
                p.remove(node)
        for sec in ppr.findall("w:sectPr", N):
            ppr.remove(sec)
        set_prop(ppr, "jc", val="center")
        set_prop(ppr, "keepNext")
        inline = deepcopy(self.inline)
        cx, cy = round(width_in * EMU_PER_INCH), round(height_in * EMU_PER_INCH)
        for extent in (inline.find("wp:extent", N), inline.find(".//pic:spPr/a:xfrm/a:ext", N)):
            extent.set("cx", str(cx)); extent.set("cy", str(cy))
        effect = inline.find("wp:effectExtent", N)
        if effect is not None:
            for key in list(effect.attrib):
                effect.set(key, "0")
        docpr = inline.find("wp:docPr", N)
        docpr.set("id", str(self.figure_count))
        docpr.set("name", f"Study figure {self.figure_count}")
        docpr.set("descr", block.get("alt", block.get("caption", "")))
        docpr.set("title", block.get("title", f"Figure {self.figure_count}"))
        nv = inline.find(".//pic:cNvPr", N)
        nv.set("id", str(self.figure_count))
        nv.set("name", path.name)
        inline.find(".//a:blip", N).set(q("r", "embed"), rel_id)
        r = E.SubElement(p, q("w", "r"))
        drawing = E.SubElement(r, q("w", "drawing"))
        drawing.append(inline)
        self.body.append(p)
        self.add_paragraph(block["caption"], "caption")
        self.exhibit_span(span, False)
        self.assets.append({"path": str(path), "sha256": sha(image_bytes),
                            "span": span, "display_inches": [width_in, height_in],
                            "pixels": [width_px, height_px], "part": media})

    def table(self, block):
        columns, rows = block["columns"], block["rows"]
        if not columns or any(len(row) != len(columns) for row in rows):
            raise ValueError("Inconsistent table dimensions")
        span = block.get("span", "column")
        self.exhibit_span(span, True)
        width_twips = 10080 if span == "full" else 4824
        weights = block.get("widths", [2] + [1] * (len(columns) - 1))
        if len(weights) != len(columns) or min(weights) <= 0:
            raise ValueError("One positive table width weight is needed per column")
        widths = [round(width_twips * value / sum(weights)) for value in weights]
        widths[-1] = width_twips - sum(widths[:-1])
        tbl = E.Element(q("w", "tbl"))
        props = deepcopy(self.data_table.find("w:tblPr", N))
        props.find("w:tblW", N).set(q("w", "w"), str(width_twips))
        props.find("w:tblW", N).set(q("w", "type"), "dxa")
        # Keep the native light rules; remove only irrelevant sample descriptions.
        for label in ("tblCaption", "tblDescription"):
            item = props.find(f"w:{label}", N)
            if item is not None:
                item.set(q("w", "val"), block.get("caption", ""))
        tbl.append(props)
        grid = E.SubElement(tbl, q("w", "tblGrid"))
        for width in widths:
            E.SubElement(grid, q("w", "gridCol")).set(q("w", "w"), str(width))
        native_rows = self.data_table.findall("w:tr", N)
        for row_i, values in enumerate([columns] + rows):
            tr = E.SubElement(tbl, q("w", "tr"))
            trpr = deepcopy(native_rows[0 if row_i == 0 else 1].find("w:trPr", N))
            if trpr is None:
                trpr = E.Element(q("w", "trPr"))
            set_prop(trpr, "cantSplit")
            if row_i == 0:
                set_prop(trpr, "tblHeader")
            else:
                for h in trpr.findall("w:tblHeader", N):
                    trpr.remove(h)
            for height in trpr.findall("w:trHeight", N):
                trpr.remove(height)  # New text expands naturally, never clips.
            tr.append(trpr)
            native_cells = native_rows[0 if row_i == 0 else 1].findall("w:tc", N)
            for col_i, value in enumerate(values):
                tc = E.SubElement(tr, q("w", "tc"))
                tcpr = deepcopy(native_cells[min(col_i, len(native_cells)-1)].find("w:tcPr", N))
                tcpr.find("w:tcW", N).set(q("w", "w"), str(widths[col_i]))
                tc.append(tcpr)
                p = self.paragraph(value, "table", bold=row_i == 0)
                # Keep descriptor prose readable; retain centered numeric cells.
                if col_i == 0:
                    set_prop(p.find("w:pPr", N), "jc", val="left")
                tc.append(p)
            for p in tr.findall("w:tc/w:p", N):
                set_prop(p.find("w:pPr", N), "keepNext")
        self.body.append(tbl)
        self.add_paragraph(block["caption"], "caption")
        self.table_count += 1
        self.exhibit_span(span, False)

    def block(self, block):
        if isinstance(block, str) or isinstance(block, list):
            self.add_paragraph(block)
            return
        kind = block.get("type", "paragraph")
        if kind == "paragraph":
            self.add_paragraph(block.get("runs", block.get("text", "")))
        elif kind == "heading":
            self.add_paragraph(block["text"], "heading" + str(block.get("level", 2)))
        elif kind == "figure":
            self.figure(block)
        elif kind == "table":
            self.table(block)
        else:
            raise ValueError(f"Unknown block type: {kind}")

    def compose(self, data, destination, manifest_path):
        self.add_paragraph(data["title"], "title")
        authors = data.get("authors", [])
        if isinstance(authors, str):
            authors = [authors]
        if authors:
            self.add_paragraph(", ".join(text_value(a) for a in authors), "authors")
        affiliations = data.get("affiliation", data.get("affiliations", []))
        if isinstance(affiliations, str):
            affiliations = [affiliations]
        for affiliation in affiliations:
            if text_value(affiliation).strip():
                self.add_paragraph(affiliation, "affiliation")
        self.section_break("title")
        self.add_paragraph("Abstract", "heading1")
        self.add_paragraph(data["abstract"])
        if data.get("keywords"):
            self.add_paragraph("Author Keywords", "heading2")
            keys = data["keywords"]
            self.add_paragraph("; ".join(keys) if isinstance(keys, list) else keys)
        if data.get("ccs"):
            self.add_paragraph("CCS Concepts", "heading1")
            self.add_paragraph(data["ccs"])
        for section in data["sections"]:
            heading = re.sub(r"^\d+(?:\.\d+)*[.)]?\s+", "", section["heading"])
            self.add_paragraph(heading, "heading" + str(section.get("level", 1)))
            for block in section.get("blocks", section.get("paragraphs", [])):
                self.block(block)
        if data.get("references"):
            self.add_paragraph("References", "heading1")
            for ref in data["references"]:
                value = text_value(ref)
                if re.match(r"^\s*\[\d+\]", value):
                    raise ValueError("Native reference numbering supplies [n]; remove manual indices")
                url = ref.get("url") if isinstance(ref, dict) else None
                if url and url in value:
                    before, after = value.rsplit(url, 1)
                    value = [{"text": before}, {"text": url, "url": url}, {"text": after}]
                self.add_paragraph(value, "reference")
        self.body.append(deepcopy(self.section_patterns["final"]))
        replacements = {"word/document.xml": xml(self.document),
                        "word/_rels/document.xml.rels": xml(self.rels)}
        core = E.fromstring(self.original["docProps/core.xml"])
        dc = "http://purl.org/dc/elements/1.1/"
        cp = "http://schemas.openxmlformats.org/package/2006/metadata/core-properties"
        dt = "http://purl.org/dc/terms/"
        created = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        for tag, value in ((f"{{{dc}}}title", data["title"]),
                           (f"{{{dc}}}creator", ", ".join(text_value(a) for a in authors)),
                           (f"{{{dc}}}subject", "Illustrated final course project paper"),
                           (f"{{{dc}}}description", "InterviewPilot multimodal pilot study"),
                           (f"{{{cp}}}lastModifiedBy", "InterviewPilot project"),
                           (f"{{{cp}}}keywords", "; ".join(data.get("keywords", []))),
                           (f"{{{cp}}}revision", "1"),
                           (f"{{{dt}}}created", created),
                           (f"{{{dt}}}modified", created)):
            node = core.find(tag)
            if node is None:
                node = E.SubElement(core, tag)
            node.text = value
        for node in core.findall(f"{{{cp}}}lastPrinted"):
            core.remove(node)
        replacements["docProps/core.xml"] = xml(core)
        app = E.fromstring(self.original["docProps/app.xml"])
        stale = {"Pages", "Words", "Characters", "Lines", "Paragraphs", "CharactersWithSpaces",
                 "HeadingPairs", "TitlesOfParts", "TotalTime", "Company", "Manager"}
        for node in list(app):
            if E.QName(node).localname in stale:
                app.remove(node)
        replacements["docProps/app.xml"] = xml(app)
        custom = E.fromstring(self.original["docProps/custom.xml"])
        for prop in list(custom):
            if prop.get("name") in ("ReviewHeaderText", "PublishHeaderText"):
                custom.remove(prop)
        replacements["docProps/custom.xml"] = xml(custom)
        removed = {name for name in self.original if name.startswith("word/media/")}
        types = E.fromstring(self.original["[Content_Types].xml"])
        ct_ns = E.QName(types).namespace
        for part in list(types):
            if part.get("PartName", "").removeprefix("/") in removed:
                types.remove(part)
        for extension, mime in (("png", "image/png"), ("jpg", "image/jpeg")):
            if not any(x.get("Extension") == extension for x in types):
                entry = E.SubElement(types, f"{{{ct_ns}}}Default")
                entry.set("Extension", extension); entry.set("ContentType", mime)
        replacements["[Content_Types].xml"] = xml(types)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with ZipFile(destination, "w", ZIP_DEFLATED) as z:
            for name, value in self.original.items():
                if name not in removed:
                    z.writestr(name, replacements.get(name, value))
            for name, value in self.added_parts.items():
                z.writestr(name, value)
        preserve = [name for name in self.original if name not in removed and name not in replacements]
        with ZipFile(destination) as z:
            for name in preserve:
                assert z.read(name) == self.original[name], f"Preserve-only part changed: {name}"
            out = E.fromstring(z.read("word/document.xml"))
            for section in out.findall(".//w:sectPr", N):
                assert section.find("w:pgSz", N).get(q("w", "w")) == "12240"
                assert section.find("w:pgSz", N).get(q("w", "h")) == "15840"
                for key, value in PAGE_MARGIN.items():
                    assert section.find("w:pgMar", N).get(q("w", key)) == value
                assert not section.findall("w:headerReference", N)
                assert not section.findall("w:footerReference", N)
            assert not out.findall(".//w:instrText", N), "A source sample field survived"
            assert not out.findall(".//wp:anchor", N), "A sample floating text box survived"
            visible = " ".join(node.text or "" for node in out.findall(".//w:t", N))
            for sample in ("CHI 2020", "978-1-4503", "Leave Authors Anonymous", "XXXXXXXX",
                           "SIGCHI Conference Proceedings Format", "Error! Reference"):
                assert sample not in visible, f"Sample placeholder remains: {sample}"
        assert sha(self.template.read_bytes()) == SOURCE_SHA256
        result = {
            "template": str(self.template.resolve()), "template_sha256": SOURCE_SHA256,
            "manuscript": str(self.manuscript_path),
            "manuscript_sha256": sha(self.manuscript_path.read_bytes()),
            "docx": str(destination.resolve()), "docx_sha256": sha(destination.read_bytes()),
            "generated_utc": datetime.now(timezone.utc).isoformat(),
            "figure_count": self.figure_count, "table_count": self.table_count,
            "section_count": len(out.findall(".//w:sectPr", N)),
            "visible_word_count": len(visible.split()), "assets": self.assets,
            "modified_parts": sorted(replacements), "removed_sample_parts": sorted(removed),
            "added_parts": sorted(self.added_parts), "preserve_only_parts": sorted(preserve),
            "roles": ROLES, "size_or_margin_compression": False,
            "body_size_points": 10, "caption_size_points": 9,
            "pdf_requires_exact_docx_render_and_all_page_review": True,
        }
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps(result, indent=2) + "\n")
        return result


def main():
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--template", type=Path, required=True,
                        help="Path to the supplied course SIGCHI template (verified by SHA-256)")
    parser.add_argument("--manuscript", type=Path, default=Path(__file__).with_name("manuscript.json"))
    parser.add_argument("--output", type=Path, default=root / "deliverables/final-paper-illustrated-2026-12-10/FINAL-PAPER.docx")
    parser.add_argument("--manifest", type=Path, default=root / ".local-data/illustrated-paper-2026-12-10/build-manifest.json")
    args = parser.parse_args()
    data = json.loads(args.manuscript.read_text())
    result = IllustratedPaper(args.template, args.manuscript).compose(data, args.output, args.manifest)
    print(json.dumps({k: result[k] for k in ("docx", "figure_count", "table_count", "section_count", "visible_word_count")}))


if __name__ == "__main__":
    main()
