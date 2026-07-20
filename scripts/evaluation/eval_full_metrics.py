import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import os
import json
import argparse
import numpy as np
import re
from tqdm import tqdm
from sklearn.cluster import DBSCAN

from src.database import database
from src.model import APIModel

def parse_args():
    parser = argparse.ArgumentParser(description='Evaluate Both LID and SDR for Ablation Studies')
    parser.add_argument('--results_dir', required=True, type=str)
    parser.add_argument('--db_path', default='./database', type=str)
    parser.add_argument('--embedding_model', default='nomic-ai/nomic-embed-text-v1', type=str)
    parser.add_argument('--model', default='deepseek-chat', type=str)
    parser.add_argument('--api_key', required=True, type=str)
    parser.add_argument('--api_url', default='https://yunwu.ai/v1/chat/completions', type=str)
    parser.add_argument('--temperature', default=0.0, type=float)
    parser.add_argument('--eps', default=0.12, type=float, help='DBSCAN eps threshold for LID')
    parser.add_argument('--topic', default='', type=str, help='Specific topic to evaluate (optional)')
    return parser.parse_args()

def extract_ideas_and_drift(api_model, papers_info, topic, temperature=0.0):
    extracted_data = []
    drift_count = 0
    prompts = []
    
    for paper in papers_info:
        title = paper.get('title', '')
        abstract = paper.get('abs', '')[:800]
        
        prompt = f"""
        Topic: "{topic}"
        Paper Title: "{title}"
        Abstract: "{abstract}"
        
        Task 1 (Idea): Extract the core technical contribution or mathematical method in EXACTLY one concise sentence.
        Task 2 (Drift): Determine if this paper is STRICTLY relevant to the core research domain of the Topic. If it is relevant, output "RELEVANT". If it is off-topic, too general, or from a wrong domain, output "DRIFT".
        
        Return STRICTLY in JSON format: {{"idea": "...", "drift_status": "RELEVANT or DRIFT"}}
        """
        prompts.append(prompt)

    responses = api_model.batch_chat(prompts, temperature=temperature)
    
    for i, res in enumerate(responses):
        try:
            res_clean = res.replace('```json', '').replace('```', '').strip()
            data = json.loads(res_clean)
            
            idea = data.get("idea", papers_info[i].get('abs', '')[:200])
            status = data.get("drift_status", "RELEVANT").upper()
            
            extracted_data.append({"idea": idea})
            if "DRIFT" in status:
                drift_count += 1
        except Exception:
            extracted_data.append({"idea": papers_info[i].get('abs', '')[:200]})
            
    drift_rate = drift_count / len(papers_info) if papers_info else 0.0
    return extracted_data, drift_rate

def calculate_lid(db, extracted_data, eps_val):
    if not extracted_data: return 0.0
        
    ideas = [item['idea'] for item in extracted_data]
    embeddings = db.get_embeddings_documents(ideas)
    
    clustering = DBSCAN(eps=eps_val, min_samples=1, metric='cosine').fit(embeddings)
    labels = clustering.labels_
    
    unique_ideas_count = len(set(labels))
    total_papers = len(extracted_data)
    
    return unique_ideas_count / total_papers

def main():
    args = parse_args()
    print(f"[*] Initializing database and probes (LID eps={args.eps}, SDR)...")
    db = database(db_path=args.db_path, embedding_model=args.embedding_model)
    api_model = APIModel(model=args.model, api_key=args.api_key, api_url=args.api_url)
    
    json_files = [f for f in os.listdir(args.results_dir) if f.endswith('.json') and 'evaluation' not in f]
    
    if args.topic:
        safe_topic = re.sub(r'[^a-zA-Z0-9\u4e00-\u9fa5]', '_', args.topic)
        json_files = [f for f in json_files if safe_topic in f]
        print(f"[*] Topic filter matched {len(json_files)} result files.")
    else:
        print(f"[*] Found {len(json_files)} result files in {args.results_dir}")
    
    all_lids = []
    all_sdrs = []
    
    for filename in tqdm(json_files, desc="Evaluating Topics"):
        filepath = os.path.join(args.results_dir, filename)
        topic = filename.replace('.json', '').replace('_no_researcher', '').replace('_no_recursive', '').replace('_no_iteration', '').replace('_none', '').replace('_', ' ')
        
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
            
        papers_info = []
        cited_titles = [k for k in data.keys() if k != 'survey']
        
        if cited_titles:
            for title in cited_titles:
                matched_ids = db.get_ids_from_query(title, num=1)
                if matched_ids:
                    info = db.get_paper_info_from_ids(matched_ids)
                    if info: papers_info.append(info[0])
        else:
            survey_text = data.get("survey", "")
            cits = sorted(list(set(re.findall(r'\[(.*?)\]', survey_text))))
            flat = [p.strip() for c in cits for p in c.split(';') if p.strip()]
            if flat:
                cited_ids = db.get_titles_from_citations(list(set(flat)))
                valid_ids = [pid for pid in cited_ids if pid != "Unknown"]
                if valid_ids: papers_info = db.get_paper_info_from_ids(valid_ids)
                    
        if not papers_info: continue
            
        extracted_data, drift_rate = extract_ideas_and_drift(
            api_model, papers_info, topic, temperature=args.temperature
        )
        
        lid = calculate_lid(db, extracted_data, args.eps)
        
        all_lids.append(lid)
        all_sdrs.append(drift_rate)
        
    if all_lids and all_sdrs:
        final_lid = np.mean(all_lids) * 100
        final_sdr = np.mean(all_sdrs) * 100
        print("\n" + "="*50)
        print(f"MESS full-model evaluation report")
        print(f"Dataset: {args.results_dir}")
        print("="*50)
        print(f"Logical Idea Density (LID): {final_lid:.1f}% (eps={args.eps})")
        print(f"Semantic Drift Rate (SDR) : {final_sdr:.1f}%")
        print("="*50)
    else:
        print("[!] Evaluation failed: no valid data extracted.")

if __name__ == "__main__":
    main()
