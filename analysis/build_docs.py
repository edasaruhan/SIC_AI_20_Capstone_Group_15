"""Build the three Word reports from src_md/*.md with pandoc, then tidy tables with python-docx."""
import os
import subprocess

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt, RGBColor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "src_md")
REF = os.path.join(ROOT, "src_md", "reference.docx")
DOCS = {
    "01_Literature_Review.md": "ErkenDestek_1_Literature_Review.docx",
    "02_Data_Research.md": "ErkenDestek_2_Data_Research.docx",
    "03_Technology_Review.md": "ErkenDestek_3_Technology_Review.docx",
}
INK = RGBColor(0x19, 0x19, 0x19)
ACCENT = RGBColor(0x1B, 0x4F, 0x9C)


def build_reference():
    subprocess.run(["pandoc", "-o", REF, "--print-default-data-file", "reference.docx"], check=True)
    d = Document(REF)
    st = d.styles
    for name in ("Normal", "Body Text", "First Paragraph", "Compact"):
        if name in [s.name for s in st]:
            s = st[name]
            s.font.name = "Calibri"
            s.font.size = Pt(11)
            s.font.color.rgb = INK
            rpr = s.element.get_or_add_rPr()
            rfonts = rpr.find(qn("w:rFonts"))
            if rfonts is None:
                rfonts = OxmlElement("w:rFonts")
                rpr.append(rfonts)
            for a in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
                rfonts.set(qn(a), "Calibri")
    for name, size in (("Title", 22), ("Subtitle", 13), ("Heading 1", 15), ("Heading 2", 12.5),
                       ("Heading 3", 11.5)):
        s = st[name]
        s.font.name = "Calibri"
        s.font.size = Pt(size)
        s.font.bold = name != "Subtitle"
        s.font.color.rgb = ACCENT if name != "Subtitle" else RGBColor(0x55, 0x55, 0x55)
        rpr = s.element.get_or_add_rPr()
        rfonts = rpr.find(qn("w:rFonts"))
        if rfonts is None:
            rfonts = OxmlElement("w:rFonts")
            rpr.append(rfonts)
        for a in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
            rfonts.set(qn(a), "Calibri")
        for t in ("w:asciiTheme", "w:hAnsiTheme", "w:cstheme", "w:eastAsiaTheme"):
            if rfonts.get(qn(t)) is not None:
                del rfonts.attrib[qn(t)]
    for name in ("Author", "Date"):
        if name in [s.name for s in st]:
            st[name].font.size = Pt(10)
            st[name].font.color.rgb = RGBColor(0x55, 0x55, 0x55)
    if "Image Caption" in [s.name for s in st]:
        st["Image Caption"].font.size = Pt(9.5)
        st["Image Caption"].font.italic = True
    # open in normal (not "Compatibility") mode in current Word versions
    settings = d.settings.element
    compat = settings.find(qn("w:compat"))
    if compat is None:
        compat = OxmlElement("w:compat")
        settings.append(compat)
    for cs in compat.findall(qn("w:compatSetting")):
        if cs.get(qn("w:name")) == "compatibilityMode":
            compat.remove(cs)
    cs = OxmlElement("w:compatSetting")
    cs.set(qn("w:name"), "compatibilityMode")
    cs.set(qn("w:uri"), "http://schemas.microsoft.com/office/word")
    cs.set(qn("w:val"), "15")
    compat.append(cs)
    d.save(REF)


def set_cell_shading(cell, hex_fill):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_fill)
    tcPr.append(shd)


def tidy_tables(path):
    d = Document(path)
    for t in d.tables:
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        tblPr = t._tbl.tblPr
        borders = OxmlElement("w:tblBorders")
        for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
            el = OxmlElement(f"w:{edge}")
            el.set(qn("w:val"), "single")
            el.set(qn("w:sz"), "4")
            el.set(qn("w:space"), "0")
            el.set(qn("w:color"), "BFBFBF")
            borders.append(el)
        tblPr.append(borders)
        for i, row in enumerate(t.rows):
            for cell in row.cells:
                if i == 0:
                    set_cell_shading(cell, "E8EEF7")
                for p in cell.paragraphs:
                    p.paragraph_format.space_before = Pt(1)
                    p.paragraph_format.space_after = Pt(1)
                    for r in p.runs:
                        r.font.size = Pt(9)
                        if i == 0:
                            r.font.bold = True
    # breathing room above figures (they often follow a table directly)
    for p in d.paragraphs:
        if p._p.xpath(".//w:drawing"):
            p.paragraph_format.space_before = Pt(10)
    d.save(path)


if __name__ == "__main__":
    build_reference()
    for src, out in DOCS.items():
        os.makedirs(os.path.join(ROOT, "reports"), exist_ok=True)
        out_path = os.path.join(ROOT, "reports", out)
        subprocess.run(["pandoc", os.path.join(SRC, src), "-o", out_path, "--reference-doc", REF,
                        "--resource-path", SRC, "-f", "markdown+pipe_tables+yaml_metadata_block"],
                       check=True, cwd=ROOT)
        tidy_tables(out_path)
        print("wrote", out_path)
