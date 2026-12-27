"""
Generates a professionally formatted academic Word document (.docx) from the Markdown report.
Includes:
- Formal academic page border on every page
- Complete table grid borders and alternating row shading
- Actual high-resolution embedded diagram and plot figures with centered captions
"""
import os
import re
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn

FIGURES_DIR = r"C:\Users\suraj\.gemini\antigravity\scratch\ChainDrift\outputs\figures"

def add_page_border(section):
    """Adds a clean formal academic border around the page."""
    sectPr = section._sectPr
    pgBorders = parse_xml(
        f'<w:pgBorders {nsdecls("w")}>\n'
        f'  <w:top w:val="single" w:sz="12" w:space="18" w:color="003366"/>\n'
        f'  <w:left w:val="single" w:sz="12" w:space="18" w:color="003366"/>\n'
        f'  <w:bottom w:val="single" w:sz="12" w:space="18" w:color="003366"/>\n'
        f'  <w:right w:val="single" w:sz="12" w:space="18" w:color="003366"/>\n'
        f'</w:pgBorders>'
    )
    sectPr.append(pgBorders)

def set_cell_background(cell, hex_color):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{hex_color}"/>')
    tcPr.append(shd)

def set_table_borders(table, color="003366", sz="4"):
    """Adds full crisp grid borders to every table."""
    tblPr = table._tbl.tblPr
    tblBorders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>\n'
        f'  <w:top w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>\n'
        f'  <w:bottom w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>\n'
        f'  <w:left w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>\n'
        f'  <w:right w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>\n'
        f'  <w:insideH w:val="single" w:sz="{sz}" w:space="0" w:color="CCCCCC"/>\n'
        f'  <w:insideV w:val="single" w:sz="{sz}" w:space="0" w:color="CCCCCC"/>\n'
        f'</w:tblBorders>'
    )
    tblPr.append(tblBorders)

def set_cell_margins(cell, top=100, bottom=100, left=150, right=150):
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement('w:tcMar')
    for m, val in [('w:top', top), ('w:bottom', bottom), ('w:left', left), ('w:right', right)]:
        node = OxmlElement(m)
        node.set(qn('w:w'), str(val))
        node.set(qn('w:type'), 'dxa')
        tcMar.append(node)
    tcPr.append(tcMar)

def add_figure_with_caption(doc, image_name, caption_text, width=Inches(5.8)):
    img_path = os.path.join(FIGURES_DIR, image_name)
    if os.path.exists(img_path):
        p_img = doc.add_paragraph()
        p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_img.paragraph_format.space_before = Pt(10)
        p_img.paragraph_format.space_after = Pt(4)
        run_img = p_img.add_run()
        run_img.add_picture(img_path, width=width)

        p_cap = doc.add_paragraph()
        p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_cap.paragraph_format.space_before = Pt(2)
        p_cap.paragraph_format.space_after = Pt(14)
        run_cap = p_cap.add_run(caption_text)
        run_cap.font.name = 'Calibri'
        run_cap.font.size = Pt(10)
        run_cap.font.bold = True
        run_cap.font.color.rgb = RGBColor(0, 51, 102)
    else:
        print(f"Warning: image {img_path} not found.")

def create_report_docx():
    md_path = r"C:\Users\suraj\.gemini\antigravity\scratch\ChainDrift\ChainDrift_MTech_Project_Report.md"
    docx_path = r"C:\Users\suraj\.gemini\antigravity\scratch\ChainDrift\ChainDrift_MTech_Project_Report.docx"
    
    with open(md_path, 'r', encoding='utf-8') as f:
        text = f.read()

    doc = Document()

    # Set standard margins (1 inch) and Page Borders
    for section in doc.sections:
        section.top_margin = Inches(1)
        section.bottom_margin = Inches(1)
        section.left_margin = Inches(1)
        section.right_margin = Inches(1)
        add_page_border(section)

    # Style definitions
    style_normal = doc.styles['Normal']
    font = style_normal.font
    font.name = 'Calibri'
    font.size = Pt(11)
    font.color.rgb = RGBColor(30, 30, 30)

    lines = text.split('\n')
    i = 0
    in_code_block = False
    code_lines = []
    
    while i < len(lines):
        line = lines[i].strip()

        # Handle code blocks (ASCII diagrams or pseudocode)
        if line.startswith('```'):
            if in_code_block:
                p = doc.add_paragraph()
                p.paragraph_format.left_indent = Inches(0.4)
                p.paragraph_format.space_before = Pt(4)
                p.paragraph_format.space_after = Pt(4)
                code_text = '\n'.join(code_lines)
                run = p.add_run(code_text)
                run.font.name = 'Consolas'
                run.font.size = Pt(9.0)
                run.font.color.rgb = RGBColor(0, 51, 102)
                code_lines = []
                in_code_block = False
            else:
                in_code_block = True
                code_lines = []
            i += 1
            continue

        if in_code_block:
            code_lines.append(lines[i])
            i += 1
            continue

        if not line:
            i += 1
            continue

        # Title
        if line.startswith('# M.Tech Final Year Project Report'):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            run = p.add_run("M.Tech Final Year Project Report\n")
            run.font.size = Pt(22)
            run.font.bold = True
            run.font.color.rgb = RGBColor(0, 51, 102)
            p.paragraph_format.space_after = Pt(6)
            i += 1
            continue

        if line.startswith('## **ChainDrift:'):
            clean = line.replace('##', '').replace('**', '').strip()
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            run = p.add_run(clean + "\n")
            run.font.size = Pt(15)
            run.font.bold = True
            run.font.color.rgb = RGBColor(30, 90, 160)
            p.paragraph_format.space_after = Pt(18)
            i += 1
            continue

        # Major Chapter Headings (# CHAPTER X)
        if line.startswith('# CHAPTER'):
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(18)
            p.paragraph_format.space_after = Pt(6)
            run = p.add_run(line.replace('#', '').strip())
            run.font.size = Pt(15)
            run.font.bold = True
            run.font.color.rgb = RGBColor(0, 51, 102)
            i += 1
            continue

        if line.startswith('# REFERENCES'):
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(18)
            p.paragraph_format.space_after = Pt(6)
            run = p.add_run("REFERENCES")
            run.font.size = Pt(15)
            run.font.bold = True
            run.font.color.rgb = RGBColor(0, 51, 102)
            i += 1
            continue

        # Section Headings (### 1.1 ...)
        if line.startswith('### '):
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(12)
            p.paragraph_format.space_after = Pt(4)
            heading_text = line.replace('###', '').strip()
            run = p.add_run(heading_text)
            run.font.size = Pt(13)
            run.font.bold = True
            run.font.color.rgb = RGBColor(30, 70, 120)

            # Insert Figures directly under corresponding subsections
            if "3.1 Architecture Diagram" in heading_text:
                add_figure_with_caption(doc, "architecture_diagram.png",
                                        "Figure 3.1: ChainDrift System Architecture Diagram", width=Inches(5.4))
            elif "3.2 System Flow Pipeline" in heading_text or "3.2 System Flow Diagram" in heading_text:
                add_figure_with_caption(doc, "system_flow_diagram.png",
                                        "Figure 3.2: ChainDrift System Flow Diagram", width=Inches(5.2))
            elif "3.3 Use Case Diagram" in heading_text:
                add_figure_with_caption(doc, "use_case_diagram.png",
                                        "Figure 3.3: ChainDrift UML Use Case Diagram", width=Inches(5.5))
            
            i += 1
            continue

        # Subsection Headings (#### 1.4.1 ...)
        if line.startswith('#### '):
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(8)
            p.paragraph_format.space_after = Pt(2)
            sub_text = line.replace('####', '').strip()
            run = p.add_run(sub_text)
            run.font.size = Pt(11.5)
            run.font.bold = True
            run.font.color.rgb = RGBColor(50, 50, 50)

            # Insert Result Figures in Chapter 5
            if "5.2.1 Temporal Drift Trajectory" in sub_text:
                add_figure_with_caption(doc, "drift_trajectory_gcn.png",
                                        "Figure 5.1: Master Drift Trajectory Monitoring Curve (Model F1 vs. ChainDrift vs. Baselines)", width=Inches(5.8))
            elif "5.2.2 Subgraph Explanation Motifs" in sub_text:
                add_figure_with_caption(doc, "subgraph_motifs.png",
                                        "Figure 5.2: Subgraph Explanation Motifs (Pre-Drift Peeling Chains vs. Post-Drift CoinJoin Mixers)", width=Inches(5.8))
            elif "5.2.3 Feature Attribution Shift" in sub_text:
                add_figure_with_caption(doc, "feature_importance_shift.png",
                                        "Figure 5.3: GNNExplainer Feature Attribution Shifts (Fee/Amount to Degree Entropy)", width=Inches(5.8))
            elif "5.2.4 Real BigQuery Bitcoin Stream Trajectory" in sub_text:
                add_figure_with_caption(doc, "bigquery_trajectory_gcn.png",
                                        "Figure 5.4: Live BigQuery Bitcoin Blockchain Stream (50,000 Transactions) Drift Monitoring", width=Inches(5.8))
                if os.path.exists(os.path.join(FIGURES_DIR, "elliptic_trajectory.png")):
                    add_figure_with_caption(doc, "elliptic_trajectory.png",
                                            "Figure 5.5: Benchmark Elliptic Bitcoin Dataset (49 Timesteps) Drift Trajectory", width=Inches(5.8))

            i += 1
            continue

        # Markdown Tables
        if line.startswith('|') and '|' in line[1:]:
            table_lines = [line]
            while i + 1 < len(lines) and lines[i+1].strip().startswith('|'):
                i += 1
                table_lines.append(lines[i].strip())
            
            # Parse table rows
            rows_data = []
            for tl in table_lines:
                if re.match(r'^\|[\s\:\-\|]+$', tl):
                    continue
                cells = [c.strip() for c in tl.strip('|').split('|')]
                rows_data.append(cells)
            
            if rows_data:
                num_cols = max(len(r) for r in rows_data)
                table = doc.add_table(rows=len(rows_data), cols=num_cols)
                table.alignment = WD_TABLE_ALIGNMENT.CENTER
                table.autofit = True
                set_table_borders(table, color="003366", sz="6")

                for r_idx, row in enumerate(rows_data):
                    for c_idx in range(num_cols):
                        val = row[c_idx] if c_idx < len(row) else ""
                        val_clean = val.replace('**', '').replace('$', '')
                        cell = table.cell(r_idx, c_idx)
                        cell.text = val_clean
                        set_cell_margins(cell, top=120, bottom=120, left=150, right=150)

                        p_cell = cell.paragraphs[0]
                        p_cell.paragraph_format.space_before = Pt(2)
                        p_cell.paragraph_format.space_after = Pt(2)
                        p_cell.runs[0].font.name = 'Calibri'
                        p_cell.runs[0].font.size = Pt(9.5)

                        if r_idx == 0:
                            set_cell_background(cell, "003366")
                            p_cell.runs[0].font.bold = True
                            p_cell.runs[0].font.color.rgb = RGBColor(255, 255, 255)
                        else:
                            if r_idx % 2 == 1:
                                set_cell_background(cell, "F2F5F9")
                            else:
                                set_cell_background(cell, "FFFFFF")

                p_after = doc.add_paragraph()
                p_after.paragraph_format.space_after = Pt(6)
            i += 1
            continue

        # Bullet points
        if line.startswith('- ') or line.startswith('* '):
            p = doc.add_paragraph(style='List Bullet')
            p.paragraph_format.space_before = Pt(1)
            p.paragraph_format.space_after = Pt(2)
            content = line[2:].strip().replace('**', '')
            p.add_run(content)
            i += 1
            continue

        # Numbered list
        match_num = re.match(r'^(\d+)\.\s+(.*)', line)
        if match_num:
            content = match_num.group(2).replace('**', '')
            p = doc.add_paragraph(style='List Number')
            p.paragraph_format.space_before = Pt(1)
            p.paragraph_format.space_after = Pt(2)
            p.add_run(content)
            i += 1
            continue

        # Normal Paragraphs
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(2)
        p.paragraph_format.space_after = Pt(4)
        p.paragraph_format.line_spacing = 1.15
        
        clean_line = line.replace('**', '').replace('$', '')
        p.add_run(clean_line)
        i += 1

    doc.save(docx_path)
    print(f"Successfully generated Word Document with Page Borders, Table Borders, and Embedded Figures at: {docx_path}")

if __name__ == '__main__':
    create_report_docx()
