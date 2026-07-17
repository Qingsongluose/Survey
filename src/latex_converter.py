import os
import re
import shutil
import subprocess

class MD2LatexConverter:
    def __init__(self, md_filepath):
        self.md_filepath = md_filepath
        self.base_dir = os.path.dirname(md_filepath)
        self.filename = os.path.basename(md_filepath)
        
        self.topic_name = self.filename.replace('.md', '')
        
        self.tex_filepath = os.path.join(self.base_dir, self.filename.replace('.md', '.tex'))
        self.fig_dir = os.path.join(self.base_dir, 'fig')
        self.mermaid_counter = 0 

    def convert_tables(self, match):
        table_text = match.group(0)
        lines = table_text.strip().split('\n')
        if len(lines) < 3: 
            return table_text
        cols = len([c for c in lines[0].split('|') if c.strip()])
        col_format = "c" * cols
        latex_tb = [
            "\\begin{table}[H]", "\\centering", f"\\begin{{tabular}}{{{col_format}}}", "\\toprule"
        ]
        for line in lines:
            if '---' in line:
                latex_tb.append("\\midrule")
                continue
            cells = [c.strip() for c in line.split('|')]
            if line.strip().startswith('|'): cells = cells[1:]
            if line.strip().endswith('|'): cells = cells[:-1]
            cells = [c.replace('%', '\\%').replace('&', '\\&').replace('_', '\\_') for c in cells]
            row_str = " & ".join(cells) + " \\\\"
            latex_tb.append(row_str)
        latex_tb.append("\\bottomrule")
        latex_tb.append("\\end{tabular}")
        latex_tb.append("\\end{table}\n")
        return "\n".join(latex_tb) + "\n"

    def compile_mermaid_to_latex(self, match):
        self.mermaid_counter += 1
        mermaid_code = match.group(1).strip()
        
        mmd_filename = f"temp_{self.topic_name}_{self.mermaid_counter}.mmd"
        mmd_path = os.path.join(self.base_dir, mmd_filename)
        pdf_name = f"{self.topic_name}_{self.mermaid_counter}_mermaid.pdf" 
        pdf_path = os.path.join(self.fig_dir, pdf_name)
        
        with open(mmd_path, 'w', encoding='utf-8') as f:
            f.write(mermaid_code)
            
        try:
            print(f"    > [Mermaid Compiler] Compiling diagram {self.mermaid_counter} to vector PDF...")
            result = subprocess.run(['mmdc', '-i', mmd_path, '-o', pdf_path, '-b', 'transparent', '-p', 'puppeteer-config.json'], 
                                    check=True, capture_output=True, text=True)
            if os.path.exists(mmd_path): os.remove(mmd_path)
            return (f"\\begin{{figure}}[H]\n\\centering\n\\includegraphics[width=0.95\\textwidth]{{fig/{pdf_name}}}\n"
                    f"\\caption{{Detailed Logical Architecture (Generated via Code)}}\n\\end{{figure}}\n")
        except subprocess.CalledProcessError as e:
            if os.path.exists(mmd_path): os.remove(mmd_path)
            return f"\\begin{{verbatim}}\n{mermaid_code}\n\\end{{verbatim}}\n"
        except Exception as e:
            if os.path.exists(mmd_path): os.remove(mmd_path)
            return f"\\begin{{verbatim}}\n{mermaid_code}\n\\end{{verbatim}}\n"

    def convert(self):
        if not os.path.exists(self.fig_dir): os.makedirs(self.fig_dir)
        with open(self.md_filepath, 'r', encoding='utf-8') as f:
            md_text = f.read()

        tex_text = re.sub(r'```mermaid\n(.*?)\n```', self.compile_mermaid_to_latex, md_text, flags=re.DOTALL | re.IGNORECASE)

        def image_repl(match):
            caption = match.group(1)
            img_rel_path = match.group(2)
            img_name = os.path.basename(img_rel_path)
            old_img_path = os.path.join(self.base_dir, img_name)
            new_img_path = os.path.join(self.fig_dir, img_name)
            if os.path.exists(old_img_path):
                shutil.move(old_img_path, new_img_path)
            return (f"\\begin{{figure}}[H]\n\\centering\n\\includegraphics[width=0.8\\textwidth]{{fig/{img_name}}}\n"
                    f"\\caption{{{caption}}}\n\\end{{figure}}\n")

        tex_text = re.sub(r'!\[(.*?)\]\((.*?)\)', image_repl, tex_text)
        tex_text = re.sub(r'(^\|.*\|\s*\n)+', self.convert_tables, tex_text, flags=re.MULTILINE)
        tex_text = re.sub(r'^# (.*?)$', r'\\title{\1}\n\\maketitle\n', tex_text, flags=re.MULTILINE)
        tex_text = re.sub(r'^## (.*?)$', r'\\section{\1}', tex_text, flags=re.MULTILINE)
        tex_text = re.sub(r'^### (.*?)$', r'\\subsection{\1}', tex_text, flags=re.MULTILINE)
        tex_text = re.sub(r'\*\*(.*?)\*\*', r'\\textbf{\1}', tex_text)

        tex_text = re.sub(r'\*\(View 1: Mechanism Diagram \(BioRender Style\)\)\*\n?', '', tex_text)
        tex_text = re.sub(r'\*\(View 2: Logical Architecture\)\*\n?', '', tex_text)

        figures = []
        def save_figure(match):
            figures.append(match.group(0))
            return f"FIGURE_PLACEHOLDER_{len(figures)-1}"
        
        tex_text = re.sub(r'\\begin\{figure\}.*?\\end\{figure\}', save_figure, tex_text, flags=re.DOTALL)
        tex_text = re.sub(r'\\begin\{table\}.*?\\end\{table\}', save_figure, tex_text, flags=re.DOTALL)
        tex_text = re.sub(r'(?<!\\)&', r'\\&', tex_text)
        tex_text = re.sub(r'(?<!\\)%', r'\\%', tex_text)
        tex_text = re.sub(r'(?<!\\)_', r'\\_', tex_text)
        tex_text = re.sub(r'(?<!\\)#', r'\\#', tex_text)

        for i, fig_str in enumerate(figures):
            tex_text = tex_text.replace(f"FIGURE_PLACEHOLDER_{i}", fig_str)

        latex_template = f"""\\documentclass[11pt]{{article}}
\\usepackage[utf8]{{inputenc}}
\\usepackage{{graphicx}}
\\usepackage{{float}}
\\usepackage{{geometry}}
\\usepackage[hidelinks]{{hyperref}}
\\usepackage{{booktabs}}
\\geometry{{a4paper, margin=1in}}

\\begin{{document}}

{tex_text}

\\end{{document}}
"""
        with open(self.tex_filepath, 'w', encoding='utf-8') as f:
            f.write(latex_template)
        
        print(f"    > [Success] LaTeX file successfully generated at: {self.tex_filepath}")
