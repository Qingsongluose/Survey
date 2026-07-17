from tqdm import trange
import re

from src.model import APIModel
from src.utils import tokenCounter
from src.prompt import ROUGH_OUTLINE_PROMPT, MERGING_OUTLINE_PROMPT, SUBSECTION_OUTLINE_PROMPT, EDIT_FINAL_OUTLINE_PROMPT

class outlineWriter():
    
    def __init__(self, model:str, api_key:str, api_url:str, database) -> None:
        self.model, self.api_key, self.api_url = model, api_key, api_url 
        self.api_model = APIModel(self.model, self.api_key, self.api_url)
        self.db = database
        self.token_counter = tokenCounter()
        self.input_token_usage, self.output_token_usage = 0, 0

    def draft_outline(self, topic, instruction="", pre_retrieved_ids=None, reference_num = 600, chunk_size = 30000, section_num = 6, evidence_selector=None, subsection_reference_num=50):
        if pre_retrieved_ids:
            print(f"    > [Outline Writer] Using {len(pre_retrieved_ids)} pre-retrieved evolutionary papers...")
            references_ids = pre_retrieved_ids
        else:
            print(f"    > [Outline Writer] Falling back to naive database retrieval...")
            references_ids = self.db.get_ids_from_query(topic, num=reference_num, shuffle=True)
            
        references_infos = self.db.get_paper_info_from_ids(references_ids)

        references_titles = [r['title'] for r in references_infos]
        references_abs = [r['abs'] for r in references_infos]
        abs_chunks, titles_chunks = self.chunking(references_abs, references_titles, chunk_size=chunk_size)

        structural_constraint = """
        [STRUCTURAL REQUIREMENTS]:
        1. The Introduction section MUST explicitly contain sub-sections or clear bullet points for "Scope of the Survey" and "Core Research Questions (Objectives)".
        2. The Discussion/Future Work section MUST avoid generic terms (like 'scalability' or 'robustness') and focus on specific mathematical, architectural, or systemic unresolved gaps.
        """
        
        if instruction:
            enhanced_prompt_topic = f"{topic}\n\n[Instruction: Structure the survey outline specifically around these research branches:\n{instruction}]\n\n{structural_constraint}"
        else:
            enhanced_prompt_topic = f"{topic}\n\n{structural_constraint}"

        outlines = self.generate_rough_outlines(topic=enhanced_prompt_topic, papers_chunks=abs_chunks, titles_chunks=titles_chunks, section_num=section_num)
        section_outline = self.merge_outlines(topic=enhanced_prompt_topic, outlines=outlines)
        subsection_outlines = self.generate_subsection_outlines(
            topic=enhanced_prompt_topic,
            section_outline=section_outline,
            rag_num=subsection_reference_num,
            candidate_pool=pre_retrieved_ids,
            evidence_selector=evidence_selector,
        )
        
        merged_outline = self.process_outlines(section_outline, subsection_outlines)
        final_outline = self.edit_final_outline(merged_outline)

        return final_outline

    def generate_rough_outlines(self, topic, papers_chunks, titles_chunks, section_num = 8):
        prompts = []
        for i in trange(len(papers_chunks)):
            titles = titles_chunks[i]
            papers = papers_chunks[i]
            paper_texts = '' 
            for i, t, p in zip(range(len(papers)), titles, papers):
                paper_texts += f'---\npaper_title: {t}\n\npaper_content:\n\n{p}\n'
            paper_texts+='---\n'

            prompt = self.__generate_prompt(ROUGH_OUTLINE_PROMPT, paras={'PAPER LIST': paper_texts, 'TOPIC': topic, 'SECTION NUM': str(section_num)})
            prompts.append(prompt)
        self.input_token_usage += self.token_counter.num_tokens_from_list_string(prompts)
        outlines = self.api_model.batch_chat(text_batch=prompts, temperature=1)
        self.output_token_usage += self.token_counter.num_tokens_from_list_string(outlines)
        return outlines
    
    def merge_outlines(self, topic, outlines):
        outline_texts = '' 
        for i, o in zip(range(len(outlines)), outlines):
            outline_texts += f'---\noutline_id: {i}\n\noutline_content:\n\n{o}\n'
        outline_texts+='---\n'
        prompt = self.__generate_prompt(MERGING_OUTLINE_PROMPT, paras={'OUTLINE LIST': outline_texts, 'TOPIC':topic})
        self.input_token_usage += self.token_counter.num_tokens_from_string(prompt)

        outline = self.api_model.chat(prompt, temperature=1)
        self.output_token_usage += self.token_counter.num_tokens_from_string(outline)
        return outline
    
    def generate_subsection_outlines(self, topic, section_outline, rag_num, candidate_pool=None, evidence_selector=None):
        survey_title, survey_sections, survey_section_descriptions = self.extract_title_sections_descriptions(section_outline)
        prompts = []
        for section_name, section_description in zip(survey_sections, survey_section_descriptions):
            if evidence_selector is not None:
                references_ids = evidence_selector.select(section_description, rag_num)
            elif candidate_pool:
                references_ids = self.db.rank_ids_by_query(section_description, candidate_pool, num=rag_num)
            else:
                references_ids = self.db.get_ids_from_query(section_description, num=rag_num, shuffle=True)
            references_infos = self.db.get_paper_info_from_ids(references_ids)

            references_titles = [r['title'] for r in references_infos]
            references_papers = [r['abs'] for r in references_infos]
            paper_texts = '' 
            for i, t, p in zip(range(len(references_papers)), references_titles, references_papers):
                paper_texts += f'---\npaper_title: {t}\n\npaper_content:\n\n{p}\n'
            paper_texts+='---\n'
            prompt = self.__generate_prompt(SUBSECTION_OUTLINE_PROMPT, paras={'OVERALL OUTLINE': section_outline,'SECTION NAME': section_name,\
                                                                          'SECTION DESCRIPTION':section_description,'TOPIC':topic,'PAPER LIST':paper_texts})
            prompts.append(prompt)
        self.input_token_usage += self.token_counter.num_tokens_from_list_string(prompts)
        sub_outlines = self.api_model.batch_chat(prompts, temperature=1)
        self.output_token_usage += self.token_counter.num_tokens_from_list_string(sub_outlines)
        return sub_outlines

    def edit_final_outline(self, outline):
        prompt = self.__generate_prompt(EDIT_FINAL_OUTLINE_PROMPT, paras={'OVERALL OUTLINE': outline})
        self.input_token_usage += self.token_counter.num_tokens_from_string(prompt)
        outline = self.api_model.chat(prompt, temperature=1)
        self.output_token_usage += self.token_counter.num_tokens_from_string(outline)
        return outline.replace('<format>\n','').replace('</format>','')
 
    def __generate_prompt(self, template, paras):
        prompt = template
        for k in paras.keys():
            prompt = prompt.replace(f'[{k}]', paras[k])
        return prompt
    
    def extract_title_sections_descriptions(self, outline):
        text = str(outline or "")
        title_match = re.search(r"(?im)^\s*(?:[#>*-]+\s*)?Title\s*:\s*(.+?)\s*$", text)
        title = title_match.group(1).strip() if title_match else "Literature Survey"
        section_matches = re.finditer(
            r"(?im)^\s*(?:[#>*-]+\s*)?Section\s*(\d+)\s*:\s*(.+?)\s*$", text
        )
        section_rows = [(int(match.group(1)), match.group(2).strip()) for match in section_matches]
        descriptions = {
            int(match.group(1)): match.group(2).strip()
            for match in re.finditer(
                r"(?im)^\s*(?:[#>*-]+\s*)?Description\s*(\d+)\s*:\s*(.+?)\s*$",
                text,
            )
        }
        sections = [section for _, section in section_rows]
        descriptions = [descriptions.get(index, "") for index, _ in section_rows]
        return title, sections, descriptions

    def extract_subsections_subdescriptions(self, outline):
        text = str(outline or "")
        subsection_rows = re.finditer(
            r"(?im)^\s*(?:[#>*-]+\s*)?Subsection\s*(\d+)\s*:\s*(.+?)\s*$",
            text,
        )
        subsection_rows = [
            (int(match.group(1)), match.group(2).strip()) for match in subsection_rows
        ]
        descriptions = {
            int(match.group(1)): match.group(2).strip()
            for match in re.finditer(
                r"(?im)^\s*(?:[#>*-]+\s*)?Description\s*(\d+)\s*:\s*(.+?)\s*$",
                text,
            )
        }
        subsections = [subsection for _, subsection in subsection_rows]
        subdescriptions = [descriptions.get(index, "") for index, _ in subsection_rows]
        return subsections, subdescriptions
    
    def chunking(self, papers, titles, chunk_size = 14000):
        paper_chunks, title_chunks = [], []
        total_length = self.token_counter.num_tokens_from_list_string(papers)
        if total_length == 0: return [papers], [titles]
        num_of_chunks = int(total_length / chunk_size) + 1
        avg_len = int(total_length / num_of_chunks) + 1
        split_points = []
        l = 0
        for j in range(len(papers)):
            l += self.token_counter.num_tokens_from_string(papers[j])
            if l > avg_len:
                l = 0
                split_points.append(j)
                continue
        start = 0
        for point in split_points:
            paper_chunks.append(papers[start:point])
            title_chunks.append(titles[start:point])
            start = point
        paper_chunks.append(papers[start:])
        title_chunks.append(titles[start:])
        return paper_chunks, title_chunks
       
    def process_outlines(self, section_outline, sub_outlines):
        res = ''
        survey_title, survey_sections, survey_section_descriptions = self.extract_title_sections_descriptions(outline=section_outline)
        res += f'# {survey_title}\n\n'
        for i in range(len(survey_sections)):
            section = survey_sections[i]
            res += f'## {i+1} {section}\nDescription: {survey_section_descriptions[i]}\n\n'
            sub_outline = sub_outlines[i] if i < len(sub_outlines) else ""
            subsections, subsection_descriptions = self.extract_subsections_subdescriptions(
                sub_outline
            )
            for j in range(len(subsections)):
                subsection = subsections[j]
                res += f'### {i+1}.{j+1} {subsection}\nDescription: {subsection_descriptions[j]}\n\n'
        return res
