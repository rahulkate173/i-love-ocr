"""Multi-format document export & searchable PDF generation for iLoveOCR."""

from __future__ import annotations

import csv
import html
import io
import json
import re
import uuid
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pymupdf
from docx import Document as DocxDocument
from docx.shared import Pt, RGBColor
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from PIL import Image
from pptx import Presentation
from pptx.util import Inches, Pt as PptxPt

from ocr_service import decode_data_url

SUPPORTED_EXPORT_FORMATS = {
    "txt",
    "json",
    "csv",
    "md",
    "html",
    "docx",
    "xlsx",
    "pptx",
    "pdf",
    "epub",
}

EXPORT_MIME_TYPES = {
    "txt": "text/plain; charset=utf-8",
    "json": "application/json; charset=utf-8",
    "csv": "text/csv; charset=utf-8",
    "md": "text/markdown; charset=utf-8",
    "html": "text/html; charset=utf-8",
    "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    "pptx": "application/vnd.openxmlformats-officedocument.presentationml.presentation",
    "pdf": "application/pdf",
    "epub": "application/epub+zip",
}


def _file_stem(name: str) -> str:
    stem = Path(name or "document").stem.strip()
    return re.sub(r"[^\w\-. ]+", "_", stem) or "document"


def parse_page_blocks(text: str) -> List[Dict[str, Any]]:
    """Parse extracted page text into structured blocks (tables, headings, paragraphs).

    Consecutive lines containing ` | ` column separators are grouped into table blocks.
    """
    if not text or not text.strip():
        return []

    blocks: List[Dict[str, Any]] = []
    cur_table: List[List[str]] = []
    cur_para: List[str] = []

    def flush_table() -> None:
        nonlocal cur_table
        if cur_table:
            max_cols = max(len(r) for r in cur_table)
            norm_rows = [r + [""] * (max_cols - len(r)) for r in cur_table]
            blocks.append({"type": "table", "rows": norm_rows})
            cur_table = []

    def flush_para() -> None:
        nonlocal cur_para
        if cur_para:
            blocks.append({"type": "paragraph", "lines": cur_para})
            cur_para = []

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            flush_table()
            flush_para()
            continue

        if " | " in line:
            flush_para()
            cells = [c.strip() for c in line.split(" | ")]
            cur_table.append(cells)
        elif len(line) <= 72 and not cur_para and not cur_table and (
            line.isupper() or re.match(r"^(?:#{1,3}\s+|\d+\.\s+[A-Z])", line)
        ):
            blocks.append({"type": "heading", "text": line.lstrip("# ").strip()})
        else:
            flush_table()
            cur_para.append(line)

    flush_table()
    flush_para()
    return blocks


def build_full_text(pages: List[Dict[str, Any]]) -> str:
    """Build canonical multi-page plain text from page dictionaries."""
    parts = []
    for p in pages:
        page_no = p.get("page", 1)
        method = p.get("method", "ocr")
        src = p.get("source_file")
        header = (
            f"===== PAGE {page_no} [{method}] ({src}) ====="
            if src
            else f"===== PAGE {page_no} [{method}] ====="
        )
        parts.append(f"{header}\n{p.get('text', '')}")
    return "\n\n".join(parts)


def _export_txt(doc_data: Dict[str, Any]) -> bytes:
    text = doc_data.get("full_text") or build_full_text(doc_data.get("pages", []))
    return text.encode("utf-8")


def _export_json(doc_data: Dict[str, Any]) -> bytes:
    pages = doc_data.get("pages", [])
    payload = {
        "source": doc_data.get("file_name", "document"),
        "engine": doc_data.get("engine", "obliq-ocr"),
        "device": doc_data.get("device", "CPU"),
        "summary": doc_data.get("summary", {}),
        "pages": [
            {
                "page": p.get("page"),
                "source_file": p.get("source_file"),
                "method": p.get("method"),
                "reason": p.get("reason"),
                "text": p.get("text", ""),
                "n_chars": p.get("n_chars", len(p.get("text", ""))),
                "confidence": p.get("confidence"),
                "seconds": p.get("seconds"),
                "layout": parse_page_blocks(p.get("text", "")),
                "elements": p.get("elements", []),
            }
            for p in pages
        ],
    }
    return json.dumps(payload, indent=2, ensure_ascii=False).encode("utf-8")


def _export_csv(doc_data: Dict[str, Any]) -> bytes:
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["page", "source_file", "method", "block_type", "col_1", "col_2", "col_3", "col_4", "extra_cols"])
    for p in doc_data.get("pages", []):
        page_no = p.get("page", 1)
        src = p.get("source_file") or doc_data.get("file_name", "")
        method = p.get("method", "")
        for block in parse_page_blocks(p.get("text", "")):
            if block["type"] == "table":
                for row in block["rows"]:
                    first4 = (row + ["", "", "", ""])[:4]
                    extra = " | ".join(row[4:]) if len(row) > 4 else ""
                    writer.writerow([page_no, src, method, "table", *first4, extra])
            elif block["type"] == "heading":
                writer.writerow([page_no, src, method, "heading", block["text"], "", "", "", ""])
            else:
                for line in block["lines"]:
                    writer.writerow([page_no, src, method, "text", line, "", "", "", ""])
    return buf.getvalue().encode("utf-8")


def _export_markdown(doc_data: Dict[str, Any]) -> bytes:
    pages = doc_data.get("pages", [])
    title = doc_data.get("file_name", "Document")
    out: List[str] = [f"# {title}", ""]

    for p in pages:
        if len(pages) > 1:
            src = f" — {p['source_file']}" if p.get("source_file") else ""
            out.append(f"## Page {p.get('page', 1)}{src}")
            out.append("")

        blocks = parse_page_blocks(p.get("text", ""))
        if not blocks:
            out.append("*(Blank page or no text detected)*")
            out.append("")
            continue

        for block in blocks:
            if block["type"] == "heading":
                out.append(f"### {block['text']}")
                out.append("")
            elif block["type"] == "table":
                rows = block["rows"]
                header = rows[0]
                out.append("| " + " | ".join(c.replace("|", "\\|") for c in header) + " |")
                out.append("| " + " | ".join("---" for _ in header) + " |")
                for row in rows[1:]:
                    out.append("| " + " | ".join(c.replace("|", "\\|") for c in row) + " |")
                out.append("")
            else:
                out.append("\n".join(block["lines"]))
                out.append("")

    return "\n".join(out).rstrip() .encode("utf-8") + b"\n"


def _render_blocks_html(blocks: List[Dict[str, Any]]) -> str:
    parts: List[str] = []
    if not blocks:
        return '<p class="empty-page"><em>(Blank page or no text detected)</em></p>'

    for block in blocks:
        if block["type"] == "heading":
            parts.append(f"<h3>{html.escape(block['text'])}</h3>")
        elif block["type"] == "table":
            rows = block["rows"]
            parts.append("<table>")
            parts.append("<thead><tr>" + "".join(f"<th>{html.escape(c)}</th>" for c in rows[0]) + "</tr></thead>")
            if len(rows) > 1:
                parts.append("<tbody>")
                for row in rows[1:]:
                    parts.append("<tr>" + "".join(f"<td>{html.escape(c)}</td>" for c in row) + "</tr>")
                parts.append("</tbody>")
            parts.append("</table>")
        else:
            joined = "<br />\n".join(html.escape(ln) for ln in block["lines"])
            parts.append(f"<p>{joined}</p>")
    return "\n".join(parts)


def _export_html(doc_data: Dict[str, Any]) -> bytes:
    pages = doc_data.get("pages", [])
    title = html.escape(doc_data.get("file_name", "Document"))
    sections: List[str] = []
    for p in pages:
        page_no = p.get("page", 1)
        src = f" — {html.escape(p['source_file'])}" if p.get("source_file") else ""
        body = _render_blocks_html(parse_page_blocks(p.get("text", "")))
        sections.append(
            f'<section class="page" data-page="{page_no}">\n'
            f'  <h2>Page {page_no}{src} <span class="badge">{html.escape(str(p.get("method", "")))}</span></h2>\n'
            f"  {body}\n"
            f"</section>"
        )

    doc_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>{title} — iLoveOCR Export</title>
  <style>
    body {{ font-family: system-ui, -apple-system, sans-serif; max-width: 960px; margin: 2rem auto; padding: 0 1.25rem; color: #16161d; line-height: 1.6; }}
    h1 {{ border-bottom: 2px solid #e5322d; padding-bottom: 0.4rem; }}
    section.page {{ margin: 1.75rem 0; padding: 1.25rem; border: 1px solid #e2e4ec; border-radius: 8px; background: #fff; }}
    .badge {{ font-size: 0.72rem; background: #f0f1f6; color: #4e4f5e; padding: 0.15rem 0.5rem; border-radius: 999px; vertical-align: middle; }}
    table {{ width: 100%; border-collapse: collapse; margin: 0.85rem 0; font-size: 0.92rem; }}
    th, td {{ border: 1px solid #cdd1df; padding: 0.45rem 0.65rem; text-align: left; vertical-align: top; }}
    th {{ background: #f5f5fa; font-weight: 600; }}
    .empty-page {{ color: #76788a; }}
  </style>
</head>
<body>
  <h1>{title}</h1>
  {"".join(sections)}
</body>
</html>
"""
    return doc_html.encode("utf-8")


def _export_docx(doc_data: Dict[str, Any]) -> bytes:
    doc = DocxDocument()
    title = doc_data.get("file_name", "Document")
    heading = doc.add_heading(title, level=0)
    if heading.runs:
        heading.runs[0].font.color.rgb = RGBColor(0x16, 0x16, 0x1D)

    meta = doc.add_paragraph(
        f"Extracted with {doc_data.get('engine', 'obliq-ocr')} (Free High-Fidelity Layout Export)"
    )
    if meta.runs:
        meta.runs[0].font.size = Pt(9)
        meta.runs[0].font.color.rgb = RGBColor(0x76, 0x78, 0x8A)

    pages = doc_data.get("pages", [])
    for idx, p in enumerate(pages):
        if idx > 0:
            doc.add_page_break()
        if len(pages) > 1 or p.get("source_file"):
            src = f" ({p['source_file']})" if p.get("source_file") else ""
            doc.add_heading(f"Page {p.get('page', idx + 1)}{src}", level=1)

        blocks = parse_page_blocks(p.get("text", ""))
        if not blocks:
            doc.add_paragraph("(Blank page or no text detected)")
            continue

        for block in blocks:
            if block["type"] == "heading":
                doc.add_heading(block["text"], level=2)
            elif block["type"] == "table":
                rows = block["rows"]
                tbl = doc.add_table(rows=len(rows), cols=len(rows[0]))
                tbl.style = "Table Grid"
                for r_idx, row in enumerate(rows):
                    for c_idx, val in enumerate(row):
                        cell = tbl.cell(r_idx, c_idx)
                        cell.text = val
                        if r_idx == 0 and cell.paragraphs and cell.paragraphs[0].runs:
                            cell.paragraphs[0].runs[0].bold = True
            else:
                para = doc.add_paragraph("\n".join(block["lines"]))
                para.paragraph_format.space_after = Pt(6)

    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def _export_xlsx(doc_data: Dict[str, Any]) -> bytes:
    wb = Workbook()
    header_fill = PatternFill(start_color="F5F5FA", end_color="F5F5FA", fill_type="solid")
    header_font = Font(bold=True, color="16161D")

    pages = doc_data.get("pages", [])
    combined_ws = wb.active
    combined_ws.title = "Combined"
    combined_ws.append(["Page", "Source", "Type", "Col 1", "Col 2", "Col 3", "Col 4", "Col 5+"])
    for cell in combined_ws[1]:
        cell.font = header_font
        cell.fill = header_fill

    for idx, p in enumerate(pages):
        page_no = p.get("page", idx + 1)
        src = p.get("source_file") or doc_data.get("file_name", "")
        ws = wb.create_sheet(title=f"Page {page_no}"[:31])
        blocks = parse_page_blocks(p.get("text", ""))

        if not blocks:
            ws.append(["(Blank page or no text detected)"])
            combined_ws.append([page_no, src, "blank", "", "", "", "", ""])
            continue

        for block in blocks:
            if block["type"] == "heading":
                ws.append([block["text"]])
                row_idx = ws.max_row
                ws.cell(row=row_idx, column=1).font = header_font
                combined_ws.append([page_no, src, "heading", block["text"], "", "", "", ""])
            elif block["type"] == "table":
                for r_i, row in enumerate(block["rows"]):
                    ws.append(row)
                    if r_i == 0:
                        for c_i in range(1, len(row) + 1):
                            c = ws.cell(row=ws.max_row, column=c_i)
                            c.font = header_font
                            c.fill = header_fill
                    first4 = (row + ["", "", "", ""])[:4]
                    extra = " | ".join(row[4:]) if len(row) > 4 else ""
                    combined_ws.append([page_no, src, "table", *first4, extra])
                ws.append([])
            else:
                for ln in block["lines"]:
                    ws.append([ln])
                    combined_ws.append([page_no, src, "text", ln, "", "", "", ""])

        for col in ws.columns:
            max_len = max((len(str(c.value or "")) for c in col), default=10)
            ws.column_dimensions[col[0].column_letter].width = min(max(max_len + 3, 12), 55)
            for c in col:
                c.alignment = Alignment(vertical="top", wrap_text=True)

    for col in combined_ws.columns:
        max_len = max((len(str(c.value or "")) for c in col), default=10)
        combined_ws.column_dimensions[col[0].column_letter].width = min(max(max_len + 3, 12), 48)

    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


def _group_elements_into_lines(elements: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Group normalized [nx0, ny0, nx1, ny1] OCR elements into visual lines for slide layout."""
    valid = [
        el
        for el in elements
        if isinstance(el, dict)
        and isinstance(el.get("bbox"), (list, tuple))
        and len(el["bbox"]) == 4
        and str(el.get("text") or "").strip()
    ]
    if not valid:
        return []

    valid.sort(key=lambda el: ((el["bbox"][1] + el["bbox"][3]) / 2.0, el["bbox"][0]))
    lines: List[List[Dict[str, Any]]] = []
    cur: List[Dict[str, Any]] = []
    cur_y = 0.0
    cur_h = 0.0

    for el in valid:
        x0, y0, x1, y1 = el["bbox"]
        yc = (y0 + y1) / 2.0
        h = max(y1 - y0, 0.008)
        if cur and abs(yc - cur_y) <= 0.65 * cur_h:
            cur.append(el)
            cur_y = cur_y + (yc - cur_y) / len(cur)
        else:
            if cur:
                lines.append(cur)
            cur = [el]
            cur_y = yc
            cur_h = h
    if cur:
        lines.append(cur)

    grouped: List[Dict[str, Any]] = []
    for ln in lines:
        ln.sort(key=lambda el: el["bbox"][0])
        nx0 = min(el["bbox"][0] for el in ln)
        ny0 = min(el["bbox"][1] for el in ln)
        nx1 = max(el["bbox"][2] for el in ln)
        ny1 = max(el["bbox"][3] for el in ln)
        text = " ".join(str(el["text"]).strip() for el in ln)
        grouped.append({"bbox": [nx0, ny0, nx1, ny1], "text": text})
    return grouped


def _export_pptx(doc_data: Dict[str, Any]) -> bytes:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank_layout = prs.slide_layouts[6]

    pages = doc_data.get("pages", [])
    for idx, p in enumerate(pages):
        slide = prs.slides.add_slide(blank_layout)
        page_no = p.get("page", idx + 1)

        # Subtle slide header
        hdr = slide.shapes.add_textbox(Inches(0.45), Inches(0.2), Inches(12.4), Inches(0.4))
        hdr_tf = hdr.text_frame
        hdr_tf.text = f"{doc_data.get('file_name', 'Document')} — Page {page_no}"
        if hdr_tf.paragraphs and hdr_tf.paragraphs[0].runs:
            hdr_tf.paragraphs[0].runs[0].font.size = PptxPt(11)
            hdr_tf.paragraphs[0].runs[0].font.bold = True

        elements = p.get("elements") or []
        lines = _group_elements_into_lines(elements)

        if lines:
            content_left = 0.45
            content_top = 0.7
            content_w = 12.4
            content_h = 6.45
            for ln in lines[:85]:
                nx0, ny0, nx1, ny1 = ln["bbox"]
                left = Inches(content_left + nx0 * content_w)
                top = Inches(content_top + ny0 * content_h)
                width = Inches(max((nx1 - nx0) * content_w, 1.1))
                height = Inches(max((ny1 - ny0) * content_h, 0.28))
                tb = slide.shapes.add_textbox(left, top, width, height)
                tf = tb.text_frame
                tf.word_wrap = True
                tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
                tf.text = ln["text"]
                if tf.paragraphs and tf.paragraphs[0].runs:
                    est_pt = max(8, min(18, int((ny1 - ny0) * content_h * 56)))
                    tf.paragraphs[0].runs[0].font.size = PptxPt(est_pt)
        else:
            tb = slide.shapes.add_textbox(Inches(0.5), Inches(0.8), Inches(12.3), Inches(6.2))
            tf = tb.text_frame
            tf.word_wrap = True
            tf.text = p.get("text") or "(Blank page or no text detected)"
            for para in tf.paragraphs:
                for run in para.runs:
                    run.font.size = PptxPt(11)

    buf = io.BytesIO()
    prs.save(buf)
    return buf.getvalue()


def _export_searchable_pdf(doc_data: Dict[str, Any]) -> bytes:
    """Create a dual-layer searchable PDF: visual page image + invisible text layer."""
    out_doc = pymupdf.open()
    pages = doc_data.get("pages", [])

    try:
        for p in pages:
            preview_url = p.get("preview_url")
            img_w = float(p.get("width") or 595)
            img_h = float(p.get("height") or 842)

            # Standardize PDF page width to ~595 pt (A4 width) preserving aspect ratio
            page_w = 595.0
            page_h = page_w * (img_h / max(img_w, 1.0))
            pdf_page = out_doc.new_page(width=page_w, height=page_h)

            if preview_url:
                try:
                    img_arr = decode_data_url(preview_url)
                    pil_img = Image.fromarray(img_arr)
                    img_buf = io.BytesIO()
                    pil_img.save(img_buf, format="JPEG", quality=88)
                    pdf_page.insert_image(pymupdf.Rect(0, 0, page_w, page_h), stream=img_buf.getvalue())
                except ValueError:
                    pass

            elements = p.get("elements") or []
            if elements:
                for el in elements:
                    txt = str(el.get("text") or "").strip()
                    bbox = el.get("bbox")
                    if not txt or not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
                        continue
                    nx0, ny0, nx1, ny1 = [float(v) for v in bbox]
                    x0 = max(0.0, min(page_w, nx0 * page_w))
                    y0 = max(0.0, min(page_h, ny0 * page_h))
                    y1 = max(0.0, min(page_h, ny1 * page_h))
                    box_h = max(y1 - y0, 6.0)
                    fontsize = max(5.0, min(box_h * 0.85, 48.0))
                    # render_mode=3 writes an invisible, selectable/searchable text layer
                    pdf_page.insert_text(
                        pymupdf.Point(x0, min(page_h - 1.0, y0 + box_h * 0.82)),
                        txt,
                        fontsize=fontsize,
                        render_mode=3,
                    )
            elif p.get("text"):
                # Fallback invisible text block if no element coordinates exist
                pdf_page.insert_textbox(
                    pymupdf.Rect(24, 24, page_w - 24, page_h - 24),
                    p["text"],
                    fontsize=9,
                    render_mode=3,
                )

        return out_doc.tobytes(deflate=True, garbage=3)
    finally:
        out_doc.close()


def _export_epub(doc_data: Dict[str, Any]) -> bytes:
    """Create a valid EPUB 3 archive using standard library zipfile (zero external deps)."""
    book_id = f"urn:uuid:{uuid.uuid4()}"
    title = html.escape(doc_data.get("file_name", "Document"))
    pages = doc_data.get("pages", [])

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        # Per EPUB spec, mimetype MUST be first and stored uncompressed
        zf.writestr("mimetype", "application/epub+zip", compress_type=zipfile.ZIP_STORED)

        container_xml = (
            '<?xml version="1.0" encoding="UTF-8"?>\n'
            '<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">\n'
            "  <rootfiles>\n"
            '    <rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/>\n'
            "  </rootfiles>\n"
            "</container>\n"
        )
        zf.writestr("META-INF/container.xml", container_xml, compress_type=zipfile.ZIP_DEFLATED)

        manifest_items = ['    <item id="nav" href="nav.xhtml" media-type="application/xhtml+xml" properties="nav"/>']
        spine_items = []
        nav_links = []

        for idx, p in enumerate(pages, start=1):
            filename = f"page_{idx}.xhtml"
            item_id = f"page_{idx}"
            manifest_items.append(
                f'    <item id="{item_id}" href="{filename}" media-type="application/xhtml+xml"/>'
            )
            spine_items.append(f'    <itemref idref="{item_id}"/>')
            nav_links.append(f'      <li><a href="{filename}">Page {p.get("page", idx)}</a></li>')

            body_html = _render_blocks_html(parse_page_blocks(p.get("text", "")))
            xhtml = (
                '<?xml version="1.0" encoding="UTF-8"?>\n'
                '<!DOCTYPE html>\n'
                '<html xmlns="http://www.w3.org/1999/xhtml" lang="en">\n'
                f"<head><title>{title} - Page {p.get('page', idx)}</title></head>\n"
                "<body>\n"
                f"  <h1>Page {p.get('page', idx)}</h1>\n"
                f"  {body_html}\n"
                "</body>\n"
                "</html>\n"
            )
            zf.writestr(f"OEBPS/{filename}", xhtml.encode("utf-8"), compress_type=zipfile.ZIP_DEFLATED)

        nav_xhtml = (
            '<?xml version="1.0" encoding="UTF-8"?>\n'
            '<!DOCTYPE html>\n'
            '<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops" lang="en">\n'
            f"<head><title>{title}</title></head>\n"
            "<body>\n"
            '  <nav epub:type="toc" id="toc">\n'
            f"    <h1>{title}</h1>\n"
            "    <ol>\n"
            + "\n".join(nav_links)
            + "\n    </ol>\n"
            "  </nav>\n"
            "</body>\n"
            "</html>\n"
        )
        zf.writestr("OEBPS/nav.xhtml", nav_xhtml.encode("utf-8"), compress_type=zipfile.ZIP_DEFLATED)

        content_opf = (
            '<?xml version="1.0" encoding="UTF-8"?>\n'
            '<package xmlns="http://www.idpf.org/opf" version="3.0" unique-identifier="BookId">\n'
            '  <metadata xmlns:dc="http://purl.org/dc/elements/1.1/">\n'
            f'    <dc:identifier id="BookId">{book_id}</dc:identifier>\n'
            f"    <dc:title>{title}</dc:title>\n"
            "    <dc:language>en</dc:language>\n"
            "    <dc:creator>iLoveOCR</dc:creator>\n"
            "  </metadata>\n"
            "  <manifest>\n"
            + "\n".join(manifest_items)
            + "\n  </manifest>\n"
            "  <spine>\n"
            + "\n".join(spine_items)
            + "\n  </spine>\n"
            "</package>\n"
        )
        zf.writestr("OEBPS/content.opf", content_opf.encode("utf-8"), compress_type=zipfile.ZIP_DEFLATED)

    return buf.getvalue()


_EXPORTERS = {
    "txt": _export_txt,
    "json": _export_json,
    "csv": _export_csv,
    "md": _export_markdown,
    "html": _export_html,
    "docx": _export_docx,
    "xlsx": _export_xlsx,
    "pptx": _export_pptx,
    "pdf": _export_searchable_pdf,
    "epub": _export_epub,
}


def export_document(doc_data: Dict[str, Any], fmt: str) -> Tuple[bytes, str, str]:
    """Export an OCR document dictionary to *fmt*.

    Returns (content_bytes, download_filename, media_type).
    """
    clean_fmt = (fmt or "").strip().lower().lstrip(".")
    if clean_fmt not in _EXPORTERS:
        supported = ", ".join(sorted(SUPPORTED_EXPORT_FORMATS))
        raise ValueError(f"Unsupported export format '{fmt}'. Supported: {supported}")

    stem = _file_stem(str(doc_data.get("file_name") or "document"))
    suffix = "_searchable.pdf" if clean_fmt == "pdf" else f".{clean_fmt}"
    payload_bytes = _EXPORTERS[clean_fmt](doc_data)
    return payload_bytes, f"{stem}{suffix}", EXPORT_MIME_TYPES[clean_fmt]
