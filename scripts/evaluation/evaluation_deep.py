import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import os
import json
import argparse
import base64
from tqdm import tqdm
import time
import requests
import re
import glob

# PyMuPDF is used to render Mermaid PDF diagrams for VLM evaluation.
try:
    import fitz
    HAS_FITZ = True
except ImportError:
    print("Warning: 'PyMuPDF' (fitz) is not installed. PDF evaluation for Mermaid will be skipped.")
    print("Install it via: pip install pymupdf")
    HAS_FITZ = False

# ==============================================================================
#  [Part 1] DeepSurvey-Bench textual prompts
# ==============================================================================
DEEP_SURVEY_PROMPTS = {
    "Objective Clarity": """
You are an expert academic reviewer. Evaluate the 'Objective Clarity' of the following survey.
Criteria:
1. Does the survey clearly state its research objectives or core questions?
2. Is the scope of the survey well-defined?
Score 1-5 (1: Vague/Missing, 5: Extremely Clear).
Return JSON format: {"score": int, "reason": "concise explanation"}
""",
    "Classification-Evolution Coherence": """
Evaluate 'Classification-Evolution Coherence'.
Criteria:
1. Is the taxonomy/classification of methods clear and logical?
2. Does it clearly present the evolutionary trajectory of the technology?
Score 1-5 (1: Chaotic, 5: Excellent Taxonomy & History).
Return JSON format: {"score": int, "reason": "concise explanation"}
""",
    "Dataset & Metric Coverage": """
Evaluate 'Dataset & Metric Coverage'.
Criteria:
1. Does the survey cover relevant datasets comprehensively?
2. Are the evaluation metrics used in the field correctly identified?
Score 1-5 (1: None, 5: Comprehensive).
Return JSON format: {"score": int, "reason": "concise explanation"}
""",
    "In-depth Comparison": """
Evaluate 'In-depth Comparison'.
Criteria:
1. Does it provide systematic comparisons (e.g., tables, consistent criteria)?
2. Does it describe pros/cons of different approaches?
Score 1-5 (1: Just listing, 5: Insightful multi-dimensional comparison).
Return JSON format: {"score": int, "reason": "concise explanation"}
""",
    "Critical Analysis": """
Evaluate 'Critical Analysis'.
Criteria:
1. Does it offer deep critical thinking?
2. Does it explain *why* methods perform differently (root causes)?
Score 1-5 (1: Descriptive only, 5: Profound analysis).
Return JSON format: {"score": int, "reason": "concise explanation"}
""",
    "Research Gaps": """
Evaluate 'Research Gaps'.
Criteria:
1. Does it systematically identify unresolved problems?
2. Are gaps specific and grounded in literature?
Score 1-5 (1: None, 5: Precise & Insightful).
Return JSON format: {"score": int, "reason": "concise explanation"}
""",
    "Future Work": """
Evaluate 'Future Work'.
Criteria:
1. Are proposed directions innovative and actionable?
2. Do they logically follow from the gaps?
Score 1-5 (1: Generic/Cliche, 5: Visionary & Concrete).
Return JSON format: {"score": int, "reason": "concise explanation"}
"""
}

# ==============================================================================
#  [Part 2] Multimodal visual evaluation prompt
# ==============================================================================
VISUAL_EVAL_PROMPT = """
You are an expert reviewer for a top-tier computer science journal (e.g., ACM MM, CVPR, Nature). 
You are evaluating an automatically generated academic diagram based on its corresponding textual context.

[Task]
Please examine the provided image and the context text, and score the image from 1 to 5 on the following four dimensions.
(1 = Unacceptable/Very Poor, 5 = Human Expert/Publication Quality).

1. Cross-modal Semantic Alignment (CSA): Does the diagram accurately and faithfully reflect the mechanisms, taxonomies, or data flows described in the text without logical contradictions?
2. Visual Professionalism & Clarity (VPC): Is the layout clean, grid-aligned, and strictly professional? Are the colors sophisticated and suitable for an academic paper? Are there any cluttered or overlapping elements?
3. Visual Hallucination & Typographical Accuracy (VHA): Are all visible texts, acronyms, and symbols perfectly spelled and rendered? Deduct points heavily for alien text, garbled letters, or distorted mathematical formulas.
4. Visual Information Density (VID): Is the diagram rich in structural details and scientific abstractions (e.g., data flows, tensor representations, detailed logic trees), rather than just being empty, simplistic boxes?

[Output Format]
You MUST output a valid JSON object exactly in the following format, providing a brief reason and an integer score (1-5) for each:
{
  "CSA": {"score": 0, "reason": "string"},
  "VPC": {"score": 0, "reason": "string"},
  "VHA": {"score": 0, "reason": "string"},
  "VID": {"score": 0, "reason": "string"}
}
"""

def paras_args():
    parser = argparse.ArgumentParser(description='Comprehensive Evaluation for MESS')
    parser.add_argument('--gpu', default='0', type=str, help='Specify the GPU to use')
    parser.add_argument('--saving_path', default='./new_output/', type=str, help='Directory containing the output survey')
    parser.add_argument('--model', default='gpt-4o', type=str, help='Model for evaluation') 
    parser.add_argument('--vision_model', default='gpt-4o', type=str, help='Vision model for images')
    parser.add_argument('--topic', default='', type=str, help='Topic of the survey (for single run)')
    parser.add_argument('--topic_file', default='', type=str, help='Txt file containing topics (for batch run)')
    parser.add_argument('--max_topics', default=0, type=int, help='Maximum number of topics to evaluate from topic_file or auto scan.')
    parser.add_argument('--max_visual_files', default=0, type=int, help='Maximum visual files to evaluate per topic. 0 means all.')
    parser.add_argument('--request_sleep', default=1.0, type=float, help='Seconds to sleep after each judge request.')
    parser.add_argument('--temperature', default=0.0, type=float)
    parser.add_argument('--max_tokens', default=800, type=int)
    parser.add_argument('--retry_failed', action='store_true')
    parser.add_argument('--parse_retries', default=3, type=int)
    parser.add_argument('--eval_tag', default='', type=str, help='Optional suffix inserted after the judge model in output filenames.')
    parser.add_argument(
        '--max_content_chars',
        default=10000,
        type=int,
        help='Maximum survey characters sent to each textual judge request.',
    )
    
    parser.add_argument('--api_url', default='https://api.openai.com/v1/chat/completions', type=str)
    parser.add_argument('--api_key', default='', type=str)
    args = parser.parse_args()
    if not args.api_key:
        args.api_key = os.environ.get("MESS_JUDGE_API_KEY", os.environ.get("MESS_API_KEY", ""))
    return args


def read_survey(path, topic):
    import os
    import re
    import json

    def normalize_stem(s):
        s = os.path.splitext(os.path.basename(str(s)))[0]
        s = re.sub(r'[^a-zA-Z0-9\u4e00-\u9fa5]+', '_', s)
        s = re.sub(r'_+', '_', s).strip('_')
        return s

    target_stem = normalize_stem(topic)

    possible_bases = [
        topic,
        topic.replace(" ", "_"),
        topic.replace(" ", "-"),
        target_stem,
    ]

    candidate_paths = []

    for base in possible_bases:
        for ext in [".pdf", ".json", ".md", ".txt", ""]:
            p = os.path.join(path, base + ext)
            if os.path.exists(p) and os.path.isfile(p):
                candidate_paths.append(p)

    # Robust fallback: scan directory and match normalized filename stem.
    if not candidate_paths and os.path.exists(path):
        for fn in os.listdir(path):
            full_path = os.path.join(path, fn)
            if not os.path.isfile(full_path):
                continue
            if "_evaluation" in fn or fn.endswith(".jsonl"):
                continue
            if not fn.lower().endswith((".pdf", ".json", ".md", ".txt")):
                continue

            if normalize_stem(fn) == target_stem:
                candidate_paths.append(full_path)
                break

    if not candidate_paths:
        existing = []
        if os.path.exists(path):
            existing = [
                f for f in os.listdir(path)
                if f.lower().endswith((".pdf", ".json", ".md", ".txt"))
                and "_evaluation" not in f
            ][:30]
        raise FileNotFoundError(
            f"Survey file not found for topic '{topic}' in {path}. "
            f"Normalized target: {target_stem}. Existing examples: {existing}"
        )

    temp_path = candidate_paths[0]
    name = os.path.basename(temp_path)

    if name.lower().endswith(".pdf"):
        try:
            from langchain.document_loaders import PyPDFLoader
            loader = PyPDFLoader(temp_path)
            pages = loader.load()
            content = "\n".join([page.page_content for page in pages])
            return content, []
        except Exception as e:
            raise RuntimeError(f"Failed to parse PDF: {e}. Please install pypdf.")

    elif name.lower().endswith(".json"):
        with open(temp_path, "r", encoding="utf-8") as f:
            content = f.read()
        try:
            dic = json.loads(content)
            return dic.get("survey", content), dic.get("reference", [])
        except Exception:
            return content, []

    else:
        with open(temp_path, "r", encoding="utf-8") as f:
            content = f.read()
        return content, []


def encode_image_to_base64(image_path):
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode('utf-8')

def pdf_to_base64_image(pdf_path):
    if not HAS_FITZ: return None
    try:
        doc = fitz.open(pdf_path)
        page = doc.load_page(0)
        pix = page.get_pixmap(matrix=fitz.Matrix(2, 2))
        img_bytes = pix.tobytes("png")
        return base64.b64encode(img_bytes).decode('utf-8')
    except Exception as e:
        print(f"Error converting PDF to image: {e}")
        return None

# ==============================================================================
#  [Part 3] LLM/VLM request helpers
# ==============================================================================
def call_llm_direct(prompt, content, model, api_key, api_url, max_len=10000, json_mode=True, temperature=0.0, max_tokens=800):
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"}
    truncated_content = content[:max_len] 
    full_input = f"{prompt}\n\n--- CONTENT ---\n{truncated_content}\n--- END ---"
    
    data = {
        "model": model,
        "messages": [{"role": "user", "content": full_input}],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    
    # Some OpenAI-compatible providers do not support response_format=json_object.
    if json_mode and "gpt" in model.lower():
        data["response_format"] = {"type": "json_object"}

    for attempt in range(3):
        try:
            response = requests.post(api_url, headers=headers, json=data, timeout=300)
            response.raise_for_status()
            return response.json()['choices'][0]['message']['content']
        except Exception as e:
            print(f"  [Warning] LLM API Error (Attempt {attempt+1}/3): {e}")
            if attempt < 2:
                time.sleep(5)
    return None

def call_vlm_direct(context_text, base64_img, model, api_key, api_url, temperature=0.0, max_tokens=800):
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"}
    truncated_context = context_text[:5000]

    data = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": VISUAL_EVAL_PROMPT},
                    {"type": "text", "text": f"\n[Context Text]\n{truncated_context}\n"},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{base64_img}"}}
                ]
            }
        ],
        "temperature": temperature,
        "max_tokens": max_tokens
    }
    
    if "gpt" in model.lower():
        data["response_format"] = {"type": "json_object"}

    for attempt in range(3):
        try:
            response = requests.post(api_url, headers=headers, json=data, timeout=300)
            response.raise_for_status()
            return response.json()['choices'][0]['message']['content']
        except Exception as e:
            print(f"  [Warning] VLM API Error (Attempt {attempt+1}/3): {e}")
            if attempt < 2:
                time.sleep(5)
    return None

def parse_json_response(response_text):
    if not response_text: return None
    try: return json.loads(response_text)
    except json.JSONDecodeError:
        match = re.search(r'\{.*\}', response_text, re.DOTALL)
        if match:
            try: return json.loads(match.group())
            except: pass
    return None

def safe_eval_topic(topic):
    return topic.replace(" ", "_").replace("-", "_")

def normalize_file_stem(stem):
    stem = os.path.splitext(os.path.basename(str(stem)))[0]
    stem = re.sub(r'[^a-zA-Z0-9\u4e00-\u9fa5]+', '_', stem)
    return re.sub(r'_+', '_', stem).strip('_')

def find_topic_figures(fig_dir, topic):
    target = normalize_file_stem(topic)
    generated_image_files = []
    mermaid_files = []
    for file_path in glob.glob(os.path.join(fig_dir, "*")):
        name = os.path.basename(file_path)
        stem = os.path.splitext(name)[0]

        if re.search(r'_\d+_mechanism$', stem):
            prefix = re.sub(r'_\d+_mechanism$', '', stem)
            if normalize_file_stem(prefix) == target:
                generated_image_files.append(file_path)
        elif name.lower().endswith(".pdf") and re.search(r'_\d+_mermaid$', stem):
            prefix = re.sub(r'_\d+_mermaid$', '', stem)
            if normalize_file_stem(prefix) == target:
                mermaid_files.append(file_path)

    return sorted(generated_image_files), sorted(mermaid_files)

# ==============================================================================
#  [Part 4] Evaluation orchestration
# ==============================================================================
def evaluate(args):
    if not os.path.exists(args.saving_path): 
        print(f"Error: Saving path {args.saving_path} does not exist.")
        return
        
    print(f"Reading survey for topic: {args.topic}...")
    survey, references = read_survey(args.saving_path, args.topic)

    safe_topic = safe_eval_topic(args.topic)
    tag = f"_{args.eval_tag}" if args.eval_tag else ""
    output_file = os.path.join(args.saving_path, f'{safe_topic}_{args.model}{tag}_comprehensive_evaluation.txt')
    json_output_file = os.path.join(args.saving_path, f'{safe_topic}_{args.model}{tag}_comprehensive_evaluation.json')
    existing_payload = {}
    if args.retry_failed and os.path.isfile(json_output_file):
        try:
            with open(json_output_file, "r", encoding="utf-8") as handle:
                existing_payload = json.load(handle)
        except Exception:
            existing_payload = {}

    # --- Step 1: Textual Evaluation ---
    text_results = dict(existing_payload.get("textual_evaluation", {}))
    print(f"\n[1/2] Evaluating textual dimensions with {args.model}...")
    for dimension, prompt_template in tqdm(DEEP_SURVEY_PROMPTS.items(), desc="Text Metrics"):
        current = text_results.get(dimension, {})
        try:
            current_score = int(current.get("score", 0))
        except (TypeError, ValueError):
            current_score = 0
        if (
            args.retry_failed
            and 1 <= current_score <= 5
            and current.get("reason") != "Parse/API Error"
        ):
            continue
        parsed = None
        for attempt in range(max(1, int(args.parse_retries))):
            res_text = call_llm_direct(
                prompt_template,
                survey,
                args.model,
                args.api_key,
                args.api_url,
                max_len=max(1, int(args.max_content_chars)),
                temperature=args.temperature,
                max_tokens=args.max_tokens,
            )
            candidate = parse_json_response(res_text)
            try:
                score = int(candidate.get("score", 0)) if candidate else 0
            except (TypeError, ValueError):
                score = 0
            if candidate and 1 <= score <= 5:
                parsed = candidate
                break
            if attempt + 1 < max(1, int(args.parse_retries)):
                time.sleep(args.request_sleep)
        text_results[dimension] = parsed if parsed else {"score": 0, "reason": "Parse/API Error"}
        time.sleep(args.request_sleep)

    # --- Step 2: Visual Evaluation ---
    print("\n[2/2] Evaluating multimodal visual dimensions...")
    visual_results = existing_payload.get("visual_evaluation") or {
        "Generated_Images": {"scores": {"CSA": [], "VPC": [], "VHA": [], "VID": []}, "details": []},
        "Mermaid_Diagrams": {"scores": {"CSA": [], "VPC": [], "VHA": [], "VID": []}, "details": []}
    }
    
    is_deepseek = "deepseek" in args.model.lower() or "deepseek" in args.vision_model.lower()
    
    if is_deepseek:
        print(f"   > [Notice] Judge model is DeepSeek (Text-only). Visual evaluation is disabled.")
        for img_type in ["Generated_Images", "Mermaid_Diagrams"]:
            visual_results[img_type]["average_scores"] = {m: None for m in ["CSA", "VPC", "VHA", "VID"]}
    else:
        fig_dir = os.path.join(args.saving_path, 'fig')
        if not os.path.exists(fig_dir):
            print(f"   > Warning: 'fig' directory not found. Skipping.")
            all_files = []
        else:
            generated_image_files, mermaid_files = find_topic_figures(fig_dir, args.topic)
            
            all_files = [(f, "Generated_Images") for f in generated_image_files] + [(f, "Mermaid_Diagrams") for f in mermaid_files]
            if args.max_visual_files and args.max_visual_files > 0:
                all_files = all_files[:args.max_visual_files]

        if not all_files:
            print(f"   > No specific images found for topic: {args.topic}")
        else:
            print(f"   > Found {len(all_files)} images for this topic. Starting VLM evaluation...")
            for file_path, img_type in tqdm(all_files, desc="Evaluating Images"):
                base64_img = pdf_to_base64_image(file_path) if file_path.endswith('.pdf') else encode_image_to_base64(file_path)
                if not base64_img: continue
                
                res_text = call_vlm_direct(
                    survey,
                    base64_img,
                    args.vision_model,
                    args.api_key,
                    args.api_url,
                    temperature=args.temperature,
                    max_tokens=args.max_tokens,
                )
                parsed_res = parse_json_response(res_text)
                if parsed_res:
                    visual_results[img_type]["details"].append({"file": os.path.basename(file_path), "eval": parsed_res})
                    for metric in ["CSA", "VPC", "VHA", "VID"]:
                        if metric in parsed_res and "score" in parsed_res[metric]:
                            visual_results[img_type]["scores"][metric].append(parsed_res[metric]["score"])
                time.sleep(args.request_sleep)

            for img_type in ["Generated_Images", "Mermaid_Diagrams"]:
                avg_scores = {m: (round(sum(l)/len(l), 2) if l else None) for m, l in visual_results[img_type]["scores"].items()}
                visual_results[img_type]["average_scores"] = avg_scores
                
    # --- Step 3: Save Results ---
    print(f"\nWriting results to {output_file}...")
    
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write(f"=== MESS Framework Comprehensive Evaluation Report ===\n")
        f.write(f"Topic: {args.topic}\n")
        f.write(f"Judge Model: {args.model}\n\n")
        
        f.write("--- [Part 1] Textual Academic Value ---\n")
        text_total, text_count = 0, 0
        for dim, res in text_results.items():
            score = res.get('score', 0)
            f.write(f"[{dim}]: {score}/5\n   Reason: {res.get('reason', '')}\n\n")
            text_total += score; text_count += 1
        f.write(f">> Avg Textual Academic Value: {text_total/text_count:.2f}/5.0\n\n")

        f.write("--- [Part 2] Multimodal Visual Quality ---\n")
        for img_type in ["Generated_Images", "Mermaid_Diagrams"]:
            f.write(f"\n[{img_type.replace('_', ' ')}]\n")
            avg_scores = visual_results[img_type].get("average_scores", {})
            if any(v is not None for v in avg_scores.values()):
                for metric in ["CSA", "VPC", "VHA", "VID"]:
                    f.write(f" - {metric}: {avg_scores.get(metric, 'N/A')}/5.0\n")
            else:
                f.write(" - No images evaluated.\n")

    with open(json_output_file, 'w', encoding='utf-8') as f:
        json.dump({"topic": args.topic, "judge_model": args.model, "textual_evaluation": text_results, "visual_evaluation": visual_results}, f, indent=4)
    print(f"Evaluation finished for {args.topic}")

if __name__ == '__main__':
    args = paras_args()
    topics = []
    
    if args.topic:
        topics.append(args.topic)
    elif args.topic_file and os.path.exists(args.topic_file):
        with open(args.topic_file, 'r', encoding='utf-8') as f:
            topics = [line.strip() for line in f.readlines() if line.strip()]
    else:
        print(f"[*] Auto-scanning files in: {args.saving_path}")
        if os.path.exists(args.saving_path):
            for f in os.listdir(args.saving_path):
                full_path = os.path.join(args.saving_path, f)
                if os.path.isdir(full_path): continue
                if "_evaluation" in f or f.endswith(".jsonl"): continue
                
                if f.lower().endswith((".pdf", ".md", ".json", ".txt")):
                    raw_title = os.path.splitext(f)[0]
                    topics.append(raw_title)
                    
        topics = list(set(topics))
        print(f"[*] Auto-detected {len(topics)} baseline topics to evaluate.")

    if not topics:
        print("[!] No topics found. Please check saving_path.")
    else:
        if args.max_topics and args.max_topics > 0:
            topics = topics[:args.max_topics]
        for i, topic in enumerate(topics):
            safe_topic = safe_eval_topic(topic)
            tag = f"_{args.eval_tag}" if args.eval_tag else ""
            expected_json = os.path.join(args.saving_path, f'{safe_topic}_{args.model}{tag}_comprehensive_evaluation.json')
            
            if os.path.exists(expected_json) and not args.retry_failed:
                print(f"[!] {args.model} result already exists for '{topic}'. Skipping...")
                continue
                
            print(f"\n{'='*60}")
            print(f"[*] Evaluating Topic {i+1}/{len(topics)}: {topic} (Judge: {args.model})")
            print(f"{'='*60}")
            
            args.topic = topic
            try:
                evaluate(args)
            except Exception as e:
                print(f"[ERROR] Failed to evaluate '{topic}': {e}")
                import time
                time.sleep(2)
                continue
