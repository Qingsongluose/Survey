import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import os
import json
import base64
import argparse
import requests
import numpy as np
from tqdm import tqdm
import re

def encode_image(image_path):
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode('utf-8')

def evaluate_single_image(image_path, api_url, api_key, model="gpt-4o"):
    filename = os.path.basename(image_path)
    base64_image = encode_image(image_path)
    
    match = re.search(r'^(.*?)_\d+_', filename)
    if match:
        extracted_topic = match.group(1).replace('_', ' ')
    else:
        extracted_topic = "an academic computer science topic"

    prompt = f"""
    You are an expert reviewer for a top-tier computer science conference (e.g., CVPR, NeurIPS).
    You are evaluating an AI-generated mechanism diagram for the topic: "{extracted_topic}".
    
    IMPORTANT CONTEXT:
    The baseline quality of these images is already very high. Most diagrams will look like standard academic flowcharts. 
    Your job is to differentiate between a "Good/Standard" diagram and an "Exceptional/Masterpiece" diagram using fine-grained distinctions.

    Evaluate based on these nuanced rubrics (1.0 to 5.0, decimals allowed):

    1. CSA (Context-Semantic Alignment): 
       - 4.8-5.0: Perfectly captures the deepest technical nuances of "{extracted_topic}" (e.g., specific loss functions, unique architecture components).
       - 4.0-4.7: Accurate and relevant, but relies mostly on high-level concepts rather than deep technical specifics.
    2. VPC (Visual-Prompt Consistency): 
       - 4.8-5.0: Masterful multi-panel layout (e.g., global view + zoomed-in micro-structures). Logical flow is impeccable.
       - 4.0-4.7: Clear flowchart, but standard linear or strictly block-based layout without advanced spatial organization.
    3. VHA (Visual Hallucination Resistance): 
       - 4.8-5.0: Crystal clear text, perfectly rendered mathematical symbols (like integrals, gradients), and zero spelling errors.
       - 4.0-4.7: Mostly readable, but minor blurring on small text, slightly distorted math symbols, or tiny typos.
    4. VID (Visual Information Density): 
       - 4.8-5.0: Ultra-high density. Contains formulas, specific tensor shapes, sub-graphs, and performance charts embedded within the diagram.
       - 4.0-4.7: Good density, but mostly relies on text boxes and standard icons rather than complex data/math visualizations.

    Task:
    Provide the scores EXACTLY in this JSON format:
    {{
        "CSA": 4.5,
        "VPC": 4.6,
        "VHA": 4.8,
        "VID": 4.3
    }}
    """
    
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}"
    }
    
    payload = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/jpeg;base64,{base64_image}",
                            "detail": "high"
                        }
                    }
                ]
            }
        ],
        "temperature": 0.1,
        "max_tokens": 200
    }
    
    try:
        response = requests.post(api_url, headers=headers, json=payload, timeout=60)
        response.raise_for_status()
        content = response.json()['choices'][0]['message']['content']
        
        clean_json = re.sub(r'```json|```', '', content).strip()
        scores = json.loads(clean_json)
        return scores
    except Exception as e:
        print(f"\n[!] Error evaluating {filename}: {e}\nResponse Content: {content if 'content' in locals() else 'None'}")
        return None

def main(args):
    print(f"[*] Starting Image Evaluation for directory: {args.image_dir}")
    
    if not os.path.exists(args.image_dir):
        print(f"[!] Directory not found: {args.image_dir}")
        return
        
    image_files = [f for f in os.listdir(args.image_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    print(f"[*] Found {len(image_files)} images to evaluate.")
    
    if len(image_files) == 0:
        return
        
    results_file = os.path.join(args.image_dir, 'result_serious2.json')
    all_results = {}
    if os.path.exists(results_file):
        with open(results_file, 'r', encoding='utf-8') as f:
            all_results = json.load(f)
            print(f"[*] Loaded {len(all_results)} previous evaluations from cache.")

    for filename in tqdm(image_files, desc="Evaluating Images (Reviewer 2 Mode)"):
        if filename in all_results:
            continue
            
        filepath = os.path.join(args.image_dir, filename)
        scores = evaluate_single_image(filepath, args.api_url, args.api_key, args.model)
        
        if scores:
            all_results[filename] = scores
            with open(results_file, 'w', encoding='utf-8') as f:
                json.dump(all_results, f, indent=4)
                
    if all_results:
        csa_list = [float(v.get('CSA', 0)) for v in all_results.values()]
        vpc_list = [float(v.get('VPC', 0)) for v in all_results.values()]
        vha_list = [float(v.get('VHA', 0)) for v in all_results.values()]
        vid_list = [float(v.get('VID', 0)) for v in all_results.values()]
        
        print("\n" + "="*50)
        print(f"Strict image evaluation report | Dataset: {args.image_dir}")
        print("="*50)
        print(f"Total Evaluated : {len(all_results)} images")
        print(f"CSA (semantic alignment)     : {np.mean(csa_list):.2f} / 5.0")
        print(f"VPC (visual consistency)     : {np.mean(vpc_list):.2f} / 5.0")
        print(f"VHA (hallucination resistance): {np.mean(vha_list):.2f} / 5.0")
        print(f"VID (information density)    : {np.mean(vid_list):.2f} / 5.0")
        print("="*50)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--image_dir', required=True, type=str)
    parser.add_argument('--model', default='gpt-4o', type=str)
    parser.add_argument('--api_url', default='https://yunwu.ai/v1/chat/completions', type=str)
    parser.add_argument('--api_key', required=True, type=str)
    args = parser.parse_args()
    main(args)
