import re
import threading
import copy

from src.model import APIModel
from src.utils import tokenCounter
from src.prompt import SUBSECTION_WRITING_PROMPT
from src.article_structure_tree import ArticleStructureTree

class subsectionWriter():
    
    def __init__(self, model:str, api_key:str, api_url:str, database, image_api_key:str="") -> None:
        self.model, self.api_key, self.api_url = model, api_key, api_url
        self.image_api_key = image_api_key if image_api_key else api_key
        self.api_model = APIModel(self.model, self.api_key, self.api_url)
        self.db = database
        self.token_counter = tokenCounter()
        self.input_token_usage, self.output_token_usage = 0, 0

    def write(self, topic, outline, rag_num=30, subsection_len=500, refining=True, reflection=True, saving_path="./output/", illustrator_agent=None, pre_retrieved_ids=None, evidence_selector=None, article_tree=None, target_article_node_ids=None, forced_article_evidence_ids=None, max_supporting_evidence_per_subsection=3, max_supporting_evidence_owners=4, evidence_strategy="phase_aware", **kwargs):
        if article_tree is not None and not isinstance(article_tree, ArticleStructureTree):
            raise TypeError("article_tree must be an ArticleStructureTree")
        parsed_outline = (
            article_tree.to_parsed_outline()
            if article_tree is not None
            else self.parse_outline(outline)
        )
        if article_tree is not None:
            section_content = article_tree.content_matrix()
            subsection_node_ids = article_tree.subsection_node_ids_matrix()
            target_leaf_ids = article_tree.expand_update_targets(target_article_node_ids)
            # A newly added or previously failed *dirty* leaf cannot be
            # preserved empty.  Clean empty leaves outside the requested
            # target set are left untouched so online updates remain local.
            target_leaf_ids.update(
                node_id
                for row in subsection_node_ids
                for node_id in row
                if (
                    not article_tree.nodes[node_id].content.strip()
                    and article_tree.nodes[node_id].status == "dirty"
                )
            )
            evidence_ids = article_tree.generation_evidence_matrix()
        else:
            section_content = [
                ["" for _ in row] for row in parsed_outline['subsections']
            ]
            subsection_node_ids = [
                [f"legacy_{i}_{j}" for j in range(len(row))]
                for i, row in enumerate(parsed_outline['subsections'])
            ]
            target_leaf_ids = {
                node_id for row in subsection_node_ids for node_id in row
            }
            evidence_ids = [
                [[] for _ in row] for row in parsed_outline['subsections']
            ]
        
        print("    > Gathering RAG evidence...")
        forced_article_evidence_ids = forced_article_evidence_ids or {}
        batched_rag_ids = {}
        if evidence_selector is not None and hasattr(evidence_selector, "select_many"):
            target_queries = []
            target_query_node_ids = []
            for i in range(len(parsed_outline['sections'])):
                for j, description in enumerate(
                    parsed_outline['subsection_descriptions'][i]
                ):
                    node_id = subsection_node_ids[i][j]
                    if node_id in target_leaf_ids:
                        target_query_node_ids.append(node_id)
                        target_queries.append(description)
            if target_queries:
                print(
                    f"    > Batch-routing evidence for "
                    f"{len(target_queries)} subsections..."
                )
                routed_batches = evidence_selector.select_many(
                    target_queries, rag_num
                )
                batched_rag_ids = {
                    node_id: list(ids)
                    for node_id, ids in zip(
                        target_query_node_ids, routed_batches
                    )
                }
        candidate_ids_by_node = {}
        all_ids = []
        for i in range(len(parsed_outline['sections'])):
            for j, d in enumerate(parsed_outline['subsection_descriptions'][i]):
                node_id = subsection_node_ids[i][j]
                if node_id not in target_leaf_ids:
                    all_ids += evidence_ids[i][j]
                    continue
                if node_id in batched_rag_ids:
                    ids = batched_rag_ids[node_id]
                else:
                    ids = self._select_rag_ids(
                        d,
                        rag_num,
                        pre_retrieved_ids,
                        evidence_selector,
                    )
                forced_ids = [
                    str(paper_id)
                    for paper_id in forced_article_evidence_ids.get(node_id, [])
                ]
                ids = list(dict.fromkeys(forced_ids + list(ids)))
                evidence_ids[i][j] = ids
                candidate_ids_by_node[node_id] = list(ids)
                if article_tree is not None:
                    article_tree.attach_evidence(node_id, ids, replace=True)
                all_ids += ids

        if article_tree is not None:
            strategy = str(evidence_strategy or "phase_aware").strip().lower()
            if strategy not in {"split_fields", "phase_aware", "hybrid"}:
                raise ValueError(
                    "evidence_strategy must be 'split_fields', 'phase_aware', or 'hybrid'"
                )
            article_tree.assign_primary_evidence(candidate_ids_by_node)
            owner_locations = article_tree.primary_evidence_locations()
            online_targeted = bool(target_article_node_ids)
            support_counts = {}
            for i, row in enumerate(subsection_node_ids):
                for j, node_id in enumerate(row):
                    if node_id not in candidate_ids_by_node:
                        continue
                    candidates = list(
                        dict.fromkeys(candidate_ids_by_node[node_id])
                    )
                    primary_ids = [
                        paper_id
                        for paper_id in article_tree.nodes[node_id].primary_evidence_ids
                        if paper_id in candidates
                    ]
                    supporting_ids = [
                        paper_id for paper_id in candidates
                        if paper_id not in primary_ids
                    ]

                    # ``split_fields`` always keeps the full top-k candidate
                    # list for writing and records the cross-subsection view
                    # separately. ``phase_aware`` uses the same full context
                    # for initial generation, but applies the old compact
                    # context policy only to targeted online regeneration.
                    generation_ids = list(candidates)
                    if strategy in {"phase_aware", "hybrid"} and online_targeted:
                        generation_support: list[str] = []
                        support_limit = max(
                            0, int(max_supporting_evidence_per_subsection)
                        )
                        owner_limit = max(1, int(max_supporting_evidence_owners))
                        if support_limit and not primary_ids and candidates:
                            fallback = candidates[0]
                            generation_support.append(fallback)
                            support_counts[fallback] = support_counts.get(
                                fallback, 0
                            ) + 1
                        for paper_id in candidates:
                            if (
                                paper_id in primary_ids
                                or paper_id in generation_support
                            ):
                                continue
                            if len(generation_support) >= support_limit:
                                break
                            if support_counts.get(paper_id, 0) >= owner_limit:
                                continue
                            generation_support.append(paper_id)
                            support_counts[paper_id] = support_counts.get(
                                paper_id, 0
                            ) + 1
                        generation_ids = list(
                            dict.fromkeys(primary_ids + generation_support)
                        )

                    evidence_ids[i][j] = generation_ids
                    article_tree.set_evidence_roles(
                        node_id,
                        generation_ids=generation_ids,
                        supporting_ids=supporting_ids,
                        replace=True,
                    )
            article_tree.generation_metadata[
                "evidence_assignment_policy"
            ] = {
                "strategy": strategy,
                "online_context_compaction": online_targeted,
                "primary_owner_count": len(owner_locations),
                "max_supporting_evidence_per_subsection": int(
                    max_supporting_evidence_per_subsection
                ),
                "max_supporting_evidence_owners": int(
                    max_supporting_evidence_owners
                ),
            }
        
        infos = self.db.get_paper_info_from_ids(list(dict.fromkeys(all_ids)))
        t_dic = {p['id']:p['title'] for p in infos}; a_dic = {p['id']:p['abs'] for p in infos}
        
        threads = []
        for i in range(len(parsed_outline['sections'])):
            cur_paper_texts = []
            selected_indices = []
            for j, _ in enumerate(parsed_outline['subsection_descriptions'][i]):
                ids = evidence_ids[i][j]
                cur_paper_texts.append("".join([f"Title: {t_dic[id]}\nAbs: {a_dic[id]}\n---\n" for id in ids if id in t_dic]))
                if subsection_node_ids[i][j] in target_leaf_ids:
                    selected_indices.append(j)
            if not selected_indices:
                continue
            
            t = threading.Thread(target=self.write_subsection_with_reflection, 
                                 args=(cur_paper_texts, topic, outline, parsed_outline['sections'][i], 
                                       parsed_outline['subsections'][i], parsed_outline['subsection_descriptions'][i], 
                                       section_content, i, rag_num, str(subsection_len), selected_indices))
            threads.append(t); t.start()
        for t in threads: t.join()

        if refining:
            print("    > Refining text and generating Academic Diagrams...")
            final_c = self.refine_subsections(topic, outline, section_content)
            
            if illustrator_agent:
                if article_tree is not None:
                    final_c = (
                        illustrator_agent.enrich_targeted_subsections_with_diagrams(
                            topic=topic,
                            parsed_outline=parsed_outline,
                            section_contents=final_c,
                            article_tree=article_tree,
                            target_node_ids=target_leaf_ids,
                            saving_path=saving_path,
                        )
                    )
                else:
                    final_c = illustrator_agent.enrich_sections_with_diagrams(
                        topic, parsed_outline, final_c, saving_path
                    )

            if article_tree is not None:
                updated_leaf_ids = target_leaf_ids
                for i, row in enumerate(subsection_node_ids):
                    for j, node_id in enumerate(row):
                        if node_id in updated_leaf_ids:
                            article_tree.update_content(node_id, final_c[i][j])
                article_tree.generation_metadata.update(
                    {
                        "rag_num": rag_num,
                        "subsection_len": subsection_len,
                        "last_generated_node_ids": sorted(updated_leaf_ids),
                    }
                )
            
            full_doc = self.generate_document(parsed_outline, final_c)
            return self.process_references(full_doc)
        
        if article_tree is not None:
            for i, row in enumerate(subsection_node_ids):
                for j, node_id in enumerate(row):
                    if node_id in target_leaf_ids:
                        article_tree.update_content(node_id, section_content[i][j])
        return self.process_references(self.generate_document(parsed_outline, section_content))

    def _select_rag_ids(self, query, rag_num, candidate_pool=None, evidence_selector=None):
        if evidence_selector is not None:
            return evidence_selector.select(query, rag_num)
        if not candidate_pool:
            return self.db.get_ids_from_query(query, num=rag_num)
        pool = list(dict.fromkeys(candidate_pool))
        return self.db.rank_ids_by_query(query, pool, num=rag_num)

    def write_subsection_with_reflection(self, paper_texts_l, topic, outline, section, subsections, subdescriptions, res_l, idx, rag_num=20, subsection_len=1000, selected_indices=None):
        ACADEMIC_CRITIQUE_INJECTION = """
        \n\n[CRITICAL ACADEMIC REQUIREMENT]: 
        You are writing for a rigorous academic survey. DO NOT just list or summarize methods like a catalog. 
        1. Critical Analysis: You MUST deeply analyze the ROOT CAUSES of why methods succeed or fail. Compare their fundamental mathematical assumptions or architectural bottlenecks.
        2. Clarity: If writing the introduction, you MUST explicitly define the survey's exact scope and core research objectives.
        3. Research Gaps & Future Work: NEVER use vague buzzwords like "needs more scalability" or "lacks robustness". Identify highly specific, granular unresolved flaws based on the provided papers, and propose concrete, actionable future technical directions.
        """
        
        prompts = []
        selected_indices = (
            list(range(len(subsections)))
            if selected_indices is None
            else list(selected_indices)
        )
        for j in selected_indices:
            base_prompt = self.__generate_prompt(SUBSECTION_WRITING_PROMPT, 
                       {'OVERALL OUTLINE': outline, 'SUBSECTION NAME': subsections[j], 'DESCRIPTION': subdescriptions[j], 
                        'TOPIC': topic, 'PAPER LIST': paper_texts_l[j], 'SECTION NAME': section, 'WORD NUM': str(subsection_len), 'CITATION NUM': '8'})
            
            prompts.append(base_prompt + ACADEMIC_CRITIQUE_INJECTION)
            
        generated = [
            c.replace('<format>','').replace('</format>','')
            for c in self.api_model.batch_chat(prompts)
        ]
        for subsection_index, content in zip(selected_indices, generated):
            res_l[idx][subsection_index] = content

    def parse_outline(self, outline):
        res = {"title": "", "sections": [], "section_descriptions": [], "subsections": [], "subsection_descriptions": []}
        last_item = None
        for line in outline.split('\n'):
            l = line.strip()
            if not l:
                continue
            if l.startswith('# '):
                res["title"] = l[2:]
                last_item = None
            elif l.startswith('## '):
                res["sections"].append(l[3:]); res["subsections"].append([]); res["subsection_descriptions"].append([])
                res["section_descriptions"].append("")
                last_item = ("section", len(res["sections"]) - 1)
            elif l.startswith('### '):
                if not res["sections"]:
                    continue
                res["subsections"][-1].append(l[4:]); res["subsection_descriptions"][-1].append(f"About {l[4:]}")
                last_item = ("subsection", len(res["sections"]) - 1, len(res["subsections"][-1]) - 1)
            elif l.startswith('Description:'):
                description = l.split(':', 1)[1].strip()
                if last_item and last_item[0] == "section":
                    res["section_descriptions"][last_item[1]] = description
                elif last_item and last_item[0] == "subsection":
                    res["subsection_descriptions"][last_item[1]][last_item[2]] = description
        return res

    def generate_document(self, parsed_outline, contents):
        doc = [f"# {parsed_outline['title']}\n"]
        for i, sec in enumerate(parsed_outline['sections']):
            doc.append(f"## {sec}\n")
            for j, sub in enumerate(parsed_outline['subsections'][i]):
                doc.append(f"### {sub}\n{contents[i][j]}\n")
        return "\n".join(doc)

    def process_references(self, survey):
        cits = sorted(list(set(re.findall(r'\[(.*?)\]', survey))))
        flat = []
        for c in cits: flat += [p.strip() for p in c.split(';') if p.strip()]
        
        valid_citations = list(set(flat))
        if not valid_citations:
            return "", "", {}, "", survey + "\n\n## References\n\n", {}
        
        ids = self.db.get_titles_from_citations(valid_citations)
        clean_ids = [pid for pid in ids if pid != "Unknown"]
        infos = self.db.get_paper_info_from_ids(clean_ids)
        
        id2t = {p['id']: p['title'] for p in infos}
        sorted_ts = sorted(list(set(id2t.values())))
        t2n = {t: i+1 for i, t in enumerate(sorted_ts)}
        citation_to_number = {}
        for citation, pid in zip(valid_citations, ids):
            if pid in id2t:
                title = id2t[pid]
                if title in t2n:
                    citation_to_number[citation] = t2n[title]
        
        def repl(m):
            ns = []
            for p in m.group(1).split(';'):
                citation = p.strip()
                if citation in citation_to_number:
                    ns.append(str(citation_to_number[citation]))
            return f"[{'; '.join(ns)}]" if ns else m.group(0)
        
        updated = re.sub(r'\[(.*?)\]', repl, survey)
        ref_text = "\n\n## References\n\n"
        n2t = {}
        for t, n in t2n.items():
            clean_t = t.replace('\n', '')
            n2t[str(n)] = clean_t
            ref_text += f"[{n}] {clean_t}\n\n"
            
        return "", "", {}, "", updated + ref_text, n2t
    
    def __generate_prompt(self, template, paras):
        for k, v in paras.items(): template = template.replace(f'[{k}]', str(v))
        return template

    def refine_subsections(self, topic, outline, section_content):
        return copy.deepcopy(section_content)
