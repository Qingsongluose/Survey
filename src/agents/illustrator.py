import os
import re
import requests
import base64
import json
import hashlib
import time
from urllib.parse import urlparse

class IllustratorAgent:
    """Generates and checks academic diagrams for survey sections."""
    def __init__(
        self,
        api_model,
        image_api_key: str,
        image_model: str = "qwen-image-2.0-2026-03-03",
        image_api_url: str = "",
        image_provider: str = "auto",
        image_size: str = "1536x1024",
        image_quality: str = "high",
        image_timeout: int = 180,
        max_images_per_topic: int = 0,
        inspector_model: str = "gpt-4o",
        inspector_api_url: str = "",
        inspector_api_key: str = "",
    ):
        self.api_model = api_model
        self.image_api_key = image_api_key
        self.image_model = image_model
        self.api_url = api_model._APIModel__api_url
        self.image_api_url = image_api_url or self.api_url
        self.image_provider = image_provider
        self.image_size = image_size
        self.image_quality = image_quality
        self.image_timeout = image_timeout
        self.max_images_per_topic = max_images_per_topic
        self.inspector_model = inspector_model
        self.text_api_key = api_model._APIModel__api_key
        self.inspector_api_url = inspector_api_url or self.api_url
        self.inspector_api_key = inspector_api_key or self.text_api_key

    def _resolve_provider(self):
        if self.image_provider != "auto":
            return self.image_provider

        model_name = self.image_model.lower()
        if model_name.startswith("gpt-image") or model_name.startswith("qwen-image"):
            return "openai_images"
        return "chat_completions"

    def _resolve_openai_images_url(self):
        if self.image_api_url and "/images/" in self.image_api_url:
            return self.image_api_url

        source_url = self.image_api_url or self.api_url
        if source_url.endswith("/chat/completions"):
            return source_url[: -len("/chat/completions")] + "/images/generations"
        if source_url.endswith("/v1"):
            return source_url + "/images/generations"
        if source_url.endswith("/v1/"):
            return source_url + "images/generations"
        return "https://api.openai.com/v1/images/generations"

    def _save_base64_image(self, b64_text, save_path):
        clean_b64 = b64_text.strip()
        if "," in clean_b64 and clean_b64.lower().startswith("data:image"):
            clean_b64 = clean_b64.split(",", 1)[1]
        clean_b64 = re.sub(r"[^A-Za-z0-9+/=]", "", clean_b64)
        clean_b64 += "=" * ((4 - len(clean_b64) % 4) % 4)
        if len(clean_b64) < 40:
            return False
        try:
            with open(save_path, "wb") as f:
                f.write(base64.b64decode(clean_b64))
            return True
        except Exception as e:
            print(f"    > [Image Warning] Failed to decode base64 image: {e}")
            return False

    def _save_url_image(self, url, save_path):
        img_res = requests.get(url, timeout=self.image_timeout)
        img_res.raise_for_status()
        content_type = img_res.headers.get("Content-Type", "")
        if "image" not in content_type and not urlparse(url).path.lower().endswith((".png", ".jpg", ".jpeg", ".webp")):
            print(f"    > [Image Warning] URL did not look like an image: {url[:80]}")
        with open(save_path, "wb") as f:
            f.write(img_res.content)
        return True

    def _extract_message_text(self, message):
        content = message.get("content", "") if isinstance(message, dict) else message
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts = []
            for item in content:
                if not isinstance(item, dict):
                    continue
                if item.get("type") in ("text", "output_text"):
                    parts.append(item.get("text", ""))
                image_url = item.get("image_url")
                if isinstance(image_url, dict):
                    parts.append(image_url.get("url", ""))
                elif isinstance(image_url, str):
                    parts.append(image_url)
            return "\n".join([p for p in parts if p])
        return str(content)

    def _write_image_from_payload(self, payload, save_path):
        if isinstance(payload, dict):
            for key in ("b64_json", "base64", "image_base64", "result"):
                value = payload.get(key)
                if isinstance(value, str) and self._save_base64_image(value, save_path):
                    return True

            for key in ("url", "image_url", "output_url"):
                value = payload.get(key)
                if isinstance(value, str) and value.startswith("http"):
                    return self._save_url_image(value, save_path)
                if isinstance(value, dict) and isinstance(value.get("url"), str):
                    return self._save_url_image(value["url"], save_path)

            for key in ("data", "images", "output"):
                value = payload.get(key)
                if isinstance(value, list):
                    for item in value:
                        if self._write_image_from_payload(item, save_path):
                            return True
                elif isinstance(value, dict) and self._write_image_from_payload(value, save_path):
                    return True

            if "choices" in payload and isinstance(payload["choices"], list):
                for choice in payload["choices"]:
                    message = choice.get("message", {}) if isinstance(choice, dict) else {}
                    if self._write_image_from_payload(self._extract_message_text(message), save_path):
                        return True

            return False

        if not isinstance(payload, str):
            return False

        text = payload.strip()
        if not text:
            return False

        try:
            decoded = json.loads(text)
            if self._write_image_from_payload(decoded, save_path):
                return True
        except Exception:
            pass

        base64_match = re.search(r"data:image/[a-zA-Z0-9.+-]+;base64,([A-Za-z0-9+/=\s]+)", text)
        if base64_match and self._save_base64_image(base64_match.group(1), save_path):
            return True

        fenced_b64 = re.search(r"```(?:base64)?\s*([A-Za-z0-9+/=\s]{1000,})\s*```", text, re.IGNORECASE)
        if fenced_b64 and self._save_base64_image(fenced_b64.group(1), save_path):
            return True

        if len(text) > 1000 and "http" not in text and self._save_base64_image(text, save_path):
            return True

        url_match = re.search(r"(https?://[^\s\)\"'>]+)", text)
        if url_match:
            return self._save_url_image(url_match.group(1), save_path)

        return False

    def _call_openai_images_api(self, prompt, save_path):
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.image_api_key}"
        }
        payload = {
            "model": self.image_model,
            "prompt": prompt,
            "n": 1,
            "size": self.image_size,
            "quality": self.image_quality,
        }
        return self._post_image_payload(self._resolve_openai_images_url(), headers, payload, save_path)

    def _call_chat_image_api(self, prompt, save_path):
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.image_api_key}"
        }
        payload = {
            "model": self.image_model,
            "messages": [{"role": "user", "content": prompt}]
        }
        return self._post_image_payload(self.image_api_url, headers, payload, save_path)

    def _post_image_payload(self, url, headers, payload, save_path, max_try=4):
        for attempt in range(max_try):
            response = requests.post(url, headers=headers, json=payload, timeout=self.image_timeout)
            if response.status_code == 429:
                wait_time = 30 * (attempt + 1)
                print(f"    > [Image Warning] 429 Too Many Requests. Waiting {wait_time}s ({attempt + 1}/{max_try})...")
                time.sleep(wait_time)
                continue
            response.raise_for_status()
            return self._write_image_from_payload(response.json(), save_path)
        return False

    def call_image_api(self, prompt, save_path):
        provider = self._resolve_provider()
        print(f"    > [High-Density Diagram Gen] Requesting {self.image_model} via {provider}: {prompt[:60]}...")
        try:
            if provider == "openai_images":
                return self._call_openai_images_api(prompt, save_path)
            if provider == "chat_completions":
                return self._call_chat_image_api(prompt, save_path)
            print(f"    > [Error] Unsupported image_provider: {provider}")
            return False
        except Exception as e:
            print(f"    > [Error] Image API call failed: {e}")
            return False

    def inspect_image_for_errors(self, image_path, expected_words):
        if not self.inspector_model:
            return None
        print(f"    > [Vision Inspector Agent] Scanning ENTIRE image for text and formula errors...")
        try:
            with open(image_path, "rb") as image_file:
                base64_image = base64.b64encode(image_file.read()).decode('utf-8')
            
            headers = {
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.inspector_api_key}"
            }
            
            prompt = f"""
            You are an expert academic proofreader and visual QA agent. I am providing an AI-generated scientific diagram.
            Expected core words: {expected_words}. 
            
            Task:
            1. Scan ALL text and symbols in the image.
            2. Identify ANY spelling errors, garbled alien text, or distorted math symbols.
            
            If errors exist, output a repair prompt:
            [REPAIR_PROMPT]
            Correct misspelled text, repair distorted formula symbols, remove garbled text, and keep the visual style unchanged.
            [/REPAIR_PROMPT]

            If PERFECT, output:
            [REPAIR_PROMPT]
            [PERFECT]
            [/REPAIR_PROMPT]
            """
            
            payload = {
                "model": self.inspector_model,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"}}
                        ]
                    }
                ],
                "max_tokens": 300,
                "temperature": 0.1
            }
            
            response = requests.post(
                self.inspector_api_url,
                headers=headers,
                json=payload,
                timeout=60,
            )
            response.raise_for_status()
            content = response.json()['choices'][0]['message']['content']
            
            repair_match = re.search(r'\[REPAIR_PROMPT\](.*?)\[/REPAIR_PROMPT\]', content, re.DOTALL | re.IGNORECASE)
            if repair_match:
                return repair_match.group(1).strip()
            return "[PERFECT]"
        except Exception as e:
            print(f"    > [Vision Inspector Error] Failed to check image: {e}")
            return None

    @staticmethod
    def _strip_generated_figure_blocks(content):
        return re.sub(
            r"\s*<!-- MESS_FIGURE_START:.*?-->.*?<!-- MESS_FIGURE_END:.*?-->\s*",
            "\n\n",
            str(content or ""),
            flags=re.DOTALL,
        ).strip()

    @staticmethod
    def _parse_figure_plan(raw):
        text = str(raw or "")
        if "[NO_DIAGRAM]" in text.upper():
            return None

        def extract(tag, default=""):
            match = re.search(
                rf"\[{tag}\](.*?)\[/{tag}\]",
                text,
                re.DOTALL | re.IGNORECASE,
            )
            return match.group(1).strip() if match else default

        structural_code = extract("STRUCTURAL_CODE")
        image_prompt = extract("IMAGE_PROMPT")
        caption = extract("CAPTION", "Figure: Structural overview.")
        expected_words = extract("EXPECTED_WORDS")
        if not structural_code or not image_prompt:
            return None
        return {
            "structural_code": structural_code,
            "image_prompt": image_prompt,
            "caption": caption,
            "expected_words": expected_words,
        }

    def _targeted_figure_prompt(
        self,
        topic,
        section_name,
        subsection_name,
        subsection_description,
        subsection_content,
    ):
        return f"""
Topic: {topic}
Section: {section_name}
Subsection: {subsection_name}
Subsection purpose: {subsection_description}

Subsection text:
<TEXT>
{str(subsection_content or '')[:12000]}
</TEXT>

You are preparing one optional academic figure for this subsection. Return
[NO_DIAGRAM] only when the text has no defensible mechanism, taxonomy, trend,
comparison, or pipeline to visualize. Otherwise return exactly these blocks:

[STRUCTURAL_CODE]
Use one concise Mermaid mindmap/flowchart/xychart-beta, a Markdown
comparison table, or LaTeX TikZ diagram. Keep labels short and only use facts
supported by the subsection text.
[/STRUCTURAL_CODE]

[EXPECTED_WORDS]
Comma-separated short labels that should remain legible in the raster figure.
[/EXPECTED_WORDS]

[IMAGE_PROMPT]
Write a precise prompt for a professional scientific figure. Explain the
layout, relationships, labels, and visual hierarchy. Do not invent numerical
results or citations. End with: "professional academic figure, clean
typography, high information density, suitable for a CVPR/AAAI survey".
[/IMAGE_PROMPT]

[CAPTION]
One sentence caption beginning with "Figure:".
[/CAPTION]
"""

    def enrich_targeted_subsections_with_diagrams(
        self,
        topic,
        parsed_outline,
        section_contents,
        article_tree,
        target_node_ids,
        saving_path,
    ):
        """Generate at most one persistent figure for each dirty subsection.

        Unlike the legacy section-wide method, this method never touches an
        untargeted subsection. Figure metadata is stored on the corresponding
        ArticleNode so online reruns can reuse an existing raster asset.
        """

        os.makedirs(os.path.join(saving_path, "fig"), exist_ok=True)
        target_ids = set(str(node_id) for node_id in (target_node_ids or []))
        node_locations = {}
        for i, section_id in enumerate(article_tree.section_ids()):
            for j, node_id in enumerate(article_tree.subsection_ids(section_id)):
                node_locations[node_id] = (i, j, section_id)

        generated_count = 0
        events = []
        for node_id in sorted(target_ids):
            if node_id not in node_locations:
                continue
            i, j, section_id = node_locations[node_id]
            node = article_tree.nodes[node_id]
            base_content = self._strip_generated_figure_blocks(
                section_contents[i][j]
            )
            source_hash = hashlib.sha256(
                base_content.encode("utf-8")
            ).hexdigest()
            previous = next(
                (
                    figure
                    for figure in node.figure_artifacts
                    if str(figure.get("source_content_hash", "")) == source_hash
                    and str(figure.get("status", "")) == "clean"
                ),
                None,
            )
            if previous:
                previous_path = str(previous.get("path", ""))
                if previous_path and os.path.exists(
                    os.path.join(saving_path, previous_path)
                ):
                    section_contents[i][j] = self._figure_markdown(
                        previous, base_content
                    )
                    events.append(
                        {
                            "node_id": node_id,
                            "action": "reused",
                            "figure_id": previous.get("figure_id", ""),
                        }
                    )
                    continue

            # Once the raster budget is exhausted, do not spend additional
            # planning-model calls on the remaining affected leaves.
            if (
                self.max_images_per_topic > 0
                and generated_count >= self.max_images_per_topic
            ):
                artifact = {
                    "figure_id": f"fig_{node_id}_{source_hash[:12]}",
                    "node_id": node_id,
                    "status": "skipped_budget",
                    "source_content_hash": source_hash,
                    "revision": node.revision + 1,
                }
                article_tree.set_figure_artifacts(node_id, [artifact])
                section_contents[i][j] = base_content
                events.append({"node_id": node_id, "action": "skipped_budget"})
                continue

            raw_plan = self.api_model.chat(
                self._targeted_figure_prompt(
                    topic=topic,
                    section_name=article_tree.nodes[section_id].title,
                    subsection_name=node.title,
                    subsection_description=node.description,
                    subsection_content=base_content,
                ),
                temperature=0.2,
            )
            plan = self._parse_figure_plan(raw_plan)
            figure_id = f"fig_{node_id}_{source_hash[:12]}"
            if plan is None:
                artifact = {
                    "figure_id": figure_id,
                    "node_id": node_id,
                    "status": "no_diagram",
                    "source_content_hash": source_hash,
                    "revision": node.revision + 1,
                }
                article_tree.set_figure_artifacts(node_id, [artifact])
                section_contents[i][j] = base_content
                events.append({"node_id": node_id, "action": "no_diagram"})
                continue

            filename = f"{figure_id}.jpg"
            relative_path = os.path.join("fig", filename).replace("\\", "/")
            image_path = os.path.join(saving_path, relative_path)
            generated_count += 1
            success = self.call_image_api(plan["image_prompt"], image_path)
            artifact = {
                "figure_id": figure_id,
                "node_id": node_id,
                "status": "clean" if success else "failed",
                "source_content_hash": source_hash,
                "revision": node.revision + 1,
                "path": relative_path,
                "caption": plan["caption"],
                "structural_code": plan["structural_code"],
                "image_prompt": plan["image_prompt"],
                "expected_words": plan["expected_words"],
            }
            if success and plan["expected_words"]:
                vision_result = self.inspect_image_for_errors(
                    image_path, plan["expected_words"]
                )
                artifact["vision_status"] = (
                    "passed"
                    if vision_result and "[PERFECT]" in vision_result
                    else "needs_review"
                    if vision_result
                    else "not_run"
                )
                if vision_result:
                    artifact["vision_result"] = vision_result
            else:
                artifact["vision_status"] = "not_run"
            article_tree.set_figure_artifacts(node_id, [artifact])
            section_contents[i][j] = self._figure_markdown(
                artifact, base_content
            )
            events.append(
                {
                    "node_id": node_id,
                    "action": "generated" if success else "failed",
                    "figure_id": figure_id,
                    "path": relative_path,
                }
            )

        article_tree.generation_metadata["last_targeted_figure_generation"] = {
            "target_node_ids": sorted(target_ids),
            "events": events,
            "generated_count": generated_count,
        }
        return section_contents

    @staticmethod
    def _figure_markdown(artifact, base_content):
        status = str(artifact.get("status", ""))
        figure_id = str(artifact.get("figure_id", "figure"))
        lines = [
            f"<!-- MESS_FIGURE_START:{figure_id} -->",
            "",
            f"**{artifact.get('caption', 'Figure: Structural overview.')}**",
            "",
        ]
        if artifact.get("path") and status == "clean":
            lines.extend(
                [
                    f"![Academic figure](./{artifact['path']})",
                    "",
                ]
            )
        elif status == "failed":
            lines.extend(
                [
                    "*Raster figure generation failed; the structural view is retained.*",
                    "",
                ]
            )
        structural_code = str(artifact.get("structural_code", "")).strip()
        if structural_code:
            lines.extend(["*(Logical structure)*", "", structural_code, ""])
        lines.extend(
            [
                f"<!-- MESS_FIGURE_END:{figure_id} -->",
                "",
                base_content,
            ]
        )
        return "\n".join(lines).strip()

    def enrich_sections_with_diagrams(self, topic, parsed_outline, section_contents, saving_path):
        if not os.path.exists(saving_path):
            os.makedirs(saving_path)
            
        print("\n[*] [Academic Art Director] Executing Multi-format Structural Generation...")
        prompts = []
        
        for i, section_name in enumerate(parsed_outline['sections']):
            txt = "\n".join(section_contents[i])[:15000]
            
            p = f"""
            Topic: {topic}
            Section: {section_name}

            [Task: DYNAMIC ACADEMIC DIAGRAM GENERATION]
            You are a top-tier academic illustrator. Read the text and generate TWO things:
            1. A structural code representation (Tree, Line Chart, Venn, Table, or Flowchart).
            2. A highly-dense BioRender-style image prompt.

            <Text>{txt}</Text>

            
            [ROLE 1: The Structural Architect]
            WARNING: DO NOT DEFAULT TO MINDMAPS OR FLOWCHARTS. You MUST dynamically choose the MOST SUITABLE format based on the following STRICT PRIORITIES:

            - PRIORITY 1 (Venn Diagram - Template 3): If the text discusses comparisons, trade-offs, complementary strengths, overlaps, or hybrid approaches between two or three concepts (e.g., DRL vs. IL, Simulation vs. Reality), you MUST use Template 3.
            - PRIORITY 2 (Trend/Line Chart - Template 2): If the text describes performance evolution, trends, numerical metrics, success rates, or efficiency improvements over time/stages, you MUST use Template 2.
            - PRIORITY 3 (Table - Template 4): If the text contains multi-feature comparisons across several methods.
            - PRIORITY 4 (Mindmap/Flowchart - Template 1/5): ONLY use these if the text is purely hierarchical or a sequential pipeline, and absolutely does not fit Priorities 1-3.

            Analyze the text and choose EXACTLY ONE from the following 5 templates.

            Template 1 (Tree/Taxonomy): Use Mermaid `mindmap`
            ```mermaid
            mindmap
              root((Machine Learning))
                Supervised
                  CNN
                Unsupervised
            ```

            Template 2 (Trend/Line/Bar Chart): Use Mermaid `xychart-beta`
            ```mermaid
            xychart-beta
                title "Performance Evolution"
                x-axis ["2021", "2022", "2023"]
                y-axis "Accuracy" 50 --> 100
                line [75, 85, 95]
            ```

            Template 3 (Venn Diagram - Concept Overlap): Use LaTeX TikZ (Best for PDF compiling)
            ```latex
            \\begin{{tikzpicture}}
              \\draw[fill=red, opacity=0.3] (0,0) circle (2cm) node[left] {{Concept A}};
              \\draw[fill=blue, opacity=0.3] (2,0) circle (2cm) node[right] {{Concept B}};
              \\node at (1,0) {{Intersection}};
            \\end{{tikzpicture}}
            ```

            Template 4 (Multi-feature Comparison): Use Markdown Table
            | Feature | Method A | Method B |
            |---|---|---|
            | Acc | High | Low |

            Template 5 (Sequential Pipeline): Use Mermaid `flowchart TD`
            ```mermaid
            flowchart TD
              A[Input] --> B[Process] --> C[Output]
            ```

            [ROLE 2: The Infographic Designer]
            Generate an ultra-dense BioRender-style prompt.
            - MUST extract 4-6 short core acronyms to feature in the image. NO complex LaTeX math inside the image prompt.
            - Mandatory style suffix: "Masterpiece, Nature/CVPR journal figure, high-information-density BioRender style. Professional hierarchy, pastel container panels with navy borders, filled with scientific abstractions (tensor matrices, 3D projections). Zero visual noise, 4K, flawless typography."

            [OUTPUT FORMAT - STRICTLY FOLLOW]
            [REASONING]
            (1 sentence explaining why you chose this specific chart format instead of a flowchart)
            [/REASONING]

            [STRUCTURAL_CODE]
            // Put exactly ONE of the chosen templates here (with the ```mermaid, ```latex, or table format)
            [/STRUCTURAL_CODE]

            [EXPECTED_WORDS]
            ["Word1", "Word2"]
            [/EXPECTED_WORDS]

            [IMAGE_PROMPT]
            Your BioRender prompt here.
            [/IMAGE_PROMPT]

            [CAPTION]
            Figure: (Left) Core Mechanism. (Right) Logical Structure.
            [/CAPTION]

            If the text cannot support a diagram, output [NO_DIAGRAM].
            """
            prompts.append(p)
        
        codes = self.api_model.batch_chat(prompts, temperature=0.2) 
        img_counter = 1 
        generated_images = 0
        
        for i, c in enumerate(codes):
            if "[NO_DIAGRAM]" in c: continue
                
            code_match = re.search(r'\[STRUCTURAL_CODE\](.*?)\[/STRUCTURAL_CODE\]', c, re.DOTALL | re.IGNORECASE)
            words_match = re.search(r'\[EXPECTED_WORDS\](.*?)\[/EXPECTED_WORDS\]', c, re.DOTALL | re.IGNORECASE)
            image_prompt_match = re.search(r'\[IMAGE_PROMPT\](.*?)\[/IMAGE_PROMPT\]', c, re.DOTALL | re.IGNORECASE)
            caption_match = re.search(r'\[CAPTION\](.*?)\[/CAPTION\]', c, re.DOTALL | re.IGNORECASE)
            
            if code_match and image_prompt_match and caption_match:
                structural_code = code_match.group(1).strip()
                image_prompt = image_prompt_match.group(1).strip()
                caption = caption_match.group(1).strip()
                expected_words = words_match.group(1).strip() if words_match else ""
                
                safe_topic = re.sub(r'[^a-zA-Z0-9]', '_', topic)
                img_fn = f"{safe_topic}_{img_counter}_mechanism.jpg"
                img_path = os.path.join(saving_path, img_fn)
                
                should_generate_image = self.max_images_per_topic <= 0 or generated_images < self.max_images_per_topic
                success = False
                if should_generate_image:
                    success = self.call_image_api(image_prompt, img_path)
                    generated_images += 1
                
                md_injection = f"\n**{caption}**\n\n"
                if success:
                    md_injection += f"*(View 1: Core Mechanism & Experimental Pipeline)*\n![Mechanism Diagram](./{img_fn})\n\n"
                    
                    if expected_words:
                        repair_prompt = self.inspect_image_for_errors(img_path, expected_words)
                        if repair_prompt and "[PERFECT]" not in repair_prompt:
                            md_injection += f"> **Vision check**: the image may contain text or formula rendering issues. Repair prompt: `{repair_prompt}`\n\n"
                        elif repair_prompt and "[PERFECT]" in repair_prompt:
                            md_injection += f"> **Vision check**: image text and formulas passed the automated check.\n\n"
                        else:
                            md_injection += f"> **Vision check**: no automated result was returned.\n\n"
                
                md_injection += f"*(View 2: Logical Data Structure)*\n\n{structural_code}\n\n"
                
                section_contents[i][0] = md_injection + section_contents[i][0]
                img_counter += 1
                
        return section_contents
