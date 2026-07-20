import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import os
import re
import csv
import json
import time
import random
import hashlib
import argparse
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple
from concurrent.futures import ThreadPoolExecutor, as_completed

try:
    from tqdm import tqdm
except Exception:
    tqdm = None

from src.model import APIModel


# =========================
# Basic utilities
# =========================

def clean_text(x: Any) -> str:
    return re.sub(r"\s+", " ", str(x or "")).strip()


def stable_hash(s: str) -> str:
    return hashlib.md5(s.encode("utf-8")).hexdigest()


def safe_float(x: Any, default: float = 0.0) -> float:
    try:
        return float(x)
    except Exception:
        return default


def harmonic_f1(p: float, r: float) -> float:
    if p + r == 0:
        return 0.0
    return 2.0 * p * r / (p + r)


def is_candidate_json(path: str) -> bool:
    base = os.path.basename(path)
    lower = base.lower()

    if not lower.endswith(".json"):
        return False
    if lower.endswith("_tree.json"):
        return False
    if "_evaluation" in lower:
        return False
    if lower in {
        "evaluation_summary.jsonl",
        "citation_prf_summary.json",
        "citation_prf_summary.jsonl",
        "citation_prf_summary.csv",
        "citation_prf_summary_aggregate.json",
        "citation_nli_cache.json",
    }:
        return False

    return True


def collect_json_files(saving_path: str, recursive: bool = False, max_files: int = 0) -> List[str]:
    if recursive:
        files = []
        for root, _, names in os.walk(saving_path):
            for n in names:
                if n.endswith(".json"):
                    files.append(os.path.join(root, n))
    else:
        files = [
            os.path.join(saving_path, n)
            for n in os.listdir(saving_path)
            if n.endswith(".json")
        ]

    files = sorted([p for p in files if is_candidate_json(p)])

    if max_files and max_files > 0:
        files = files[:max_files]

    return files


# =========================
# Read final survey JSON
# =========================

def is_nonempty_str(x: Any) -> bool:
    return isinstance(x, str) and x.strip() != ""


def join_sections(sections: Any) -> Optional[str]:
    if isinstance(sections, dict) and "sections" in sections:
        sections = sections.get("sections")

    if not isinstance(sections, list) or not sections:
        return None

    chunks = []

    for s in sections:
        if isinstance(s, str):
            if s.strip():
                chunks.append(s.strip())
            continue

        if not isinstance(s, dict):
            continue

        heading = (
            s.get("heading")
            or s.get("title")
            or s.get("section_title")
            or s.get("name")
        )
        text = (
            s.get("text")
            or s.get("content")
            or s.get("body")
        )

        if is_nonempty_str(heading) and is_nonempty_str(text):
            chunks.append(f"{heading.strip()}\n{text.strip()}")
        elif is_nonempty_str(text):
            chunks.append(text.strip())
        elif is_nonempty_str(heading):
            chunks.append(heading.strip())

    out = "\n\n".join(chunks).strip()
    return out if out else None


def find_first_text_field(dic: Dict[str, Any]) -> Optional[str]:
    if is_nonempty_str(dic.get("survey")):
        return dic["survey"]

    survey_obj = dic.get("survey")
    if isinstance(survey_obj, dict):
        for k in ["text", "content", "body", "final", "output"]:
            if is_nonempty_str(survey_obj.get(k)):
                return survey_obj[k]

        joined = join_sections(survey_obj.get("sections") or survey_obj)
        if is_nonempty_str(joined):
            return joined

    candidate_keys = [
        "hireview",
        "hiReview",
        "review",
        "output",
        "result",
        "final",
        "final_survey",
        "survey_text",
        "survey_output",
        "answer",
        "response",
        "generation",
        "content",
        "text",
        "body",
        "markdown",
    ]

    for k in candidate_keys:
        if is_nonempty_str(dic.get(k)):
            return dic[k]

    joined = join_sections(dic.get("sections"))
    if is_nonempty_str(joined):
        return joined

    try:
        choices = dic.get("choices")
        if isinstance(choices, list) and choices:
            msg = choices[0].get("message") if isinstance(choices[0], dict) else None
            if isinstance(msg, dict) and is_nonempty_str(msg.get("content")):
                return msg["content"]
    except Exception:
        pass

    return None


def normalize_ref_key(k: Any) -> str:
    ks = str(k).strip()
    m = re.fullmatch(r"\[?\s*(\d+)\s*\]?", ks)
    if m:
        return m.group(1)
    return clean_text(ks)


def normalize_references(refs: Any) -> Dict[str, str]:
    if isinstance(refs, dict):
        out = {}
        for k, v in refs.items():
            if v is None:
                continue
            key = normalize_ref_key(k)
            val = clean_text(v)
            if key and val:
                out[key] = val
        return out

    if isinstance(refs, list):
        out = {}
        idx = 1

        for item in refs:
            if isinstance(item, str):
                val = item
            elif isinstance(item, dict):
                val = (
                    item.get("text")
                    or item.get("content")
                    or item.get("title")
                    or item.get("raw")
                    or str(item)
                )
            else:
                val = str(item)

            val = clean_text(val)
            if val:
                out[str(idx)] = val
                idx += 1

        return out

    if isinstance(refs, str) and refs.strip():
        return {"1": refs.strip()}

    return {}


def extract_mess_title_number_refs(dic: Dict[str, Any]) -> Dict[str, str]:
    """
    Current MESS output style:

        {
          "survey": "...",
          "Paper title A": 1,
          "Paper title B": 2
        }

    Convert to:

        {
          "1": "Paper title A",
          "2": "Paper title B"
        }
    """
    ignore_keys = {
        "survey",
        "hireview",
        "hiReview",
        "review",
        "output",
        "result",
        "final",
        "final_survey",
        "survey_text",
        "survey_output",
        "answer",
        "response",
        "generation",
        "content",
        "text",
        "body",
        "markdown",
        "sections",
        "reference",
        "references",
        "ref",
        "refs",
        "bib",
        "bibliography",
        "citation_map",
        "citations",
        "metadata",
        "config",
        "topic",
    }

    refs: Dict[str, str] = {}

    for k, v in dic.items():
        key = str(k).strip()

        if key in ignore_keys:
            continue

        if isinstance(v, int):
            num = str(v)
            title = clean_text(key)
            if title:
                refs[num] = title

        elif isinstance(v, str) and v.strip().isdigit():
            num = str(int(v.strip()))
            title = clean_text(key)
            if title:
                refs[num] = title

    return dict(
        sorted(
            refs.items(),
            key=lambda kv: int(kv[0]) if kv[0].isdigit() else 10**9,
        )
    )


def extract_references_from_survey_text(survey: str) -> Dict[str, str]:
    """
    Fallback parser for:

        ## References
        [1] Paper title
        [2] Paper title
    """
    if not isinstance(survey, str) or not survey.strip():
        return {}

    m = re.search(r"(?im)^\s*#{1,6}\s*references\s*$", survey)
    if not m:
        return {}

    ref_text = survey[m.end():]
    pat = re.compile(r"(?ms)^\s*\[(\d+)\]\s*(.*?)(?=^\s*\[\d+\]\s*|\Z)")

    refs: Dict[str, str] = {}

    for num, title in pat.findall(ref_text):
        clean_title = clean_text(title)
        if clean_title:
            refs[str(int(num))] = clean_title

    return refs


def read_survey_json(json_path: str) -> Tuple[str, Dict[str, str]]:
    with open(json_path, "r", encoding="utf-8") as f:
        dic = json.load(f)

    survey = find_first_text_field(dic)

    if not is_nonempty_str(survey):
        raise KeyError(
            "No survey text found. Expected keys like 'survey', 'review', "
            "'content', 'text', or a sections list."
        )

    refs_raw = None

    for k in [
        "reference",
        "references",
        "ref",
        "refs",
        "bib",
        "bibliography",
        "citation_map",
        "citations",
    ]:
        if k in dic:
            refs_raw = dic.get(k)
            break

    if refs_raw is None and isinstance(dic.get("survey"), dict):
        for k in [
            "reference",
            "references",
            "ref",
            "refs",
            "bib",
            "bibliography",
            "citation_map",
            "citations",
        ]:
            if k in dic["survey"]:
                refs_raw = dic["survey"].get(k)
                break

    references = normalize_references(refs_raw)

    if not references:
        references = extract_mess_title_number_refs(dic)

    if not references:
        references = extract_references_from_survey_text(survey)

    return survey, references


# =========================
# Lightweight local arXiv DB
# =========================

class SimpleArxivSourceDB:
    """
    Lightweight local source loader for the MESS retrieval database.

    It avoids loading sentence-transformers / FAISS / HuggingFace models.
    It only reads:
      - arxiv_paper_db.json
      - arxivid_to_index_abs.json

    Goal:
      reference title -> "Title: ...\\nAbstract: ..."
    """

    def __init__(self, db_path: str):
        self.db_path = db_path
        self.title_to_source: Dict[str, str] = {}
        self.title_to_raw_title: Dict[str, str] = {}
        self.loaded_files: List[str] = []

        self._load()

    @staticmethod
    def norm_title(title: Any) -> str:
        s = str(title or "").lower()
        s = re.sub(r"[\W_]+", " ", s)
        s = re.sub(r"\s+", " ", s).strip()
        return s

    @staticmethod
    def clean_abs(x: Any) -> str:
        if x is None:
            return ""
        if isinstance(x, str):
            return re.sub(r"\s+", " ", x).strip()
        return re.sub(r"\s+", " ", str(x)).strip()

    def _add_record(self, title: Any, abstract: Any = "", paper_id: Any = ""):
        title = clean_text(title)
        abstract = self.clean_abs(abstract)

        if not title:
            return

        source = f"Title: {title}"
        if abstract:
            source += f"\nAbstract: {abstract}"

        key = self.norm_title(title)

        if not key:
            return

        old = self.title_to_source.get(key, "")

        # Prefer entries with abstracts over title-only entries.
        if (not old) or (("Abstract:" not in old) and abstract):
            self.title_to_source[key] = source
            self.title_to_raw_title[key] = title

    def _load_abs_maps(self, abs_path: str):
        """
        Try to parse arxivid_to_index_abs.json robustly.

        Possible formats:
          {arxiv_id: abstract}
          {arxiv_id: {"abs": ..., "index": ...}}
          {arxiv_id: [index, abstract]}
          {arxiv_id: [abstract, index]}
        """
        abs_by_id: Dict[str, str] = {}
        abs_by_index: Dict[str, str] = {}

        if not os.path.exists(abs_path):
            return abs_by_id, abs_by_index

        try:
            with open(abs_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            self.loaded_files.append(abs_path)
        except Exception as e:
            print(f"[WARN] Failed to load {abs_path}: {e}")
            return abs_by_id, abs_by_index

        if not isinstance(data, dict):
            return abs_by_id, abs_by_index

        for k, v in data.items():
            kid = str(k)

            abstract = ""
            index = None

            if isinstance(v, str):
                abstract = v

            elif isinstance(v, dict):
                abstract = (
                    v.get("abs")
                    or v.get("abstract")
                    or v.get("summary")
                    or v.get("text")
                    or v.get("content")
                    or ""
                )
                index = (
                    v.get("index")
                    or v.get("idx")
                    or v.get("paper_index")
                    or v.get("i")
                )

            elif isinstance(v, list):
                str_items = [x for x in v if isinstance(x, str)]
                if str_items:
                    abstract = max(str_items, key=len)

                for x in v:
                    if isinstance(x, int):
                        index = x
                        break
                    if isinstance(x, str) and x.isdigit():
                        index = int(x)
                        break

            abstract = self.clean_abs(abstract)

            if abstract:
                abs_by_id[kid] = abstract

            if index is not None and abstract:
                abs_by_index[str(index)] = abstract

        return abs_by_id, abs_by_index

    def _load(self):
        paper_path = os.path.join(self.db_path, "arxiv_paper_db.json")
        abs_path = os.path.join(self.db_path, "arxivid_to_index_abs.json")

        abs_by_id, abs_by_index = self._load_abs_maps(abs_path)

        if not os.path.exists(paper_path):
            print(f"[WARN] arxiv_paper_db.json not found: {paper_path}")
            return

        try:
            with open(paper_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            self.loaded_files.append(paper_path)
        except Exception as e:
            print(f"[WARN] Failed to load {paper_path}: {e}")
            return

        def get_title_from_dict(d: Dict[str, Any], fallback: str = "") -> str:
            return clean_text(
                d.get("title")
                or d.get("paper_title")
                or d.get("name")
                or d.get("Title")
                or fallback
                or ""
            )

        def get_id_from_dict(d: Dict[str, Any], fallback: str = "") -> str:
            return clean_text(
                d.get("id")
                or d.get("arxiv_id")
                or d.get("arxivId")
                or d.get("paper_id")
                or d.get("uid")
                or fallback
                or ""
            )

        def get_abs_from_dict(d: Dict[str, Any], paper_id: str = "", index: Any = None) -> str:
            abstract = (
                d.get("abs")
                or d.get("abstract")
                or d.get("summary")
                or d.get("text")
                or d.get("content")
                or d.get("Abstract")
                or ""
            )

            abstract = self.clean_abs(abstract)

            if abstract:
                return abstract

            if paper_id and paper_id in abs_by_id:
                return abs_by_id[paper_id]

            if index is not None and str(index) in abs_by_index:
                return abs_by_index[str(index)]

            return ""

        # MESS local retrieval database format:
        # {
        #   "cs_paper_info": {
        #       "1": {"id": ..., "title": ..., "abs": ...},
        #       ...
        #   }
        # }
        if isinstance(data, dict) and "cs_paper_info" in data and isinstance(data["cs_paper_info"], dict):
            data = data["cs_paper_info"]

        if isinstance(data, list):
            for idx, item in enumerate(data):
                if isinstance(item, dict):
                    title = get_title_from_dict(item)
                    paper_id = get_id_from_dict(item)
                    abstract = get_abs_from_dict(item, paper_id=paper_id, index=idx)
                    self._add_record(title, abstract, paper_id)

                elif isinstance(item, str):
                    self._add_record(item, "")

        elif isinstance(data, dict):
            for k, v in data.items():
                if isinstance(v, dict):
                    title = get_title_from_dict(v, fallback=k)
                    paper_id = get_id_from_dict(v, fallback=k)

                    index = (
                        v.get("index")
                        or v.get("idx")
                        or v.get("paper_index")
                    )

                    abstract = get_abs_from_dict(v, paper_id=paper_id, index=index)
                    self._add_record(title, abstract, paper_id)

                elif isinstance(v, str):
                    key_as_title = clean_text(k)
                    value_as_text = clean_text(v)

                    if len(value_as_text) > 80:
                        self._add_record(key_as_title, value_as_text)
                    else:
                        abstract = abs_by_id.get(str(k), "")
                        self._add_record(value_as_text, abstract, paper_id=k)

                elif isinstance(v, int):
                    title = clean_text(k)
                    abstract = abs_by_index.get(str(v), "") or abs_by_id.get(str(k), "")
                    self._add_record(title, abstract, paper_id=k)

        print(
            f"[*] SimpleArxivSourceDB loaded {len(self.title_to_source)} title records "
            f"from {self.db_path}"
        )

    def get_source_by_title(self, title: str, max_source_chars: int = 2500):
        key = self.norm_title(title)

        if key in self.title_to_source:
            return self.title_to_source[key][:max_source_chars], "db_title_abstract_exact"

        key2 = re.sub(r"^(a|an|the)\s+", "", key).strip()
        if key2 in self.title_to_source:
            return self.title_to_source[key2][:max_source_chars], "db_title_abstract_exact"

        if len(key) >= 20 and len(self.title_to_source) > 0:
            try:
                import difflib
                candidates = difflib.get_close_matches(
                    key,
                    self.title_to_source.keys(),
                    n=1,
                    cutoff=0.94,
                )
                if candidates:
                    ck = candidates[0]
                    return self.title_to_source[ck][:max_source_chars], "db_title_abstract_fuzzy"
            except Exception:
                pass

        return "", "title_fallback"


def load_database(db_path: str, no_db: bool = False):
    if no_db:
        return None

    if not db_path:
        return None

    try:
        return SimpleArxivSourceDB(db_path=db_path)
    except Exception as e:
        print(f"[WARN] Failed to initialize SimpleArxivSourceDB. Use title fallback only. Error: {e}")
        return None


def try_lookup_sources_from_db(
    db,
    references: Dict[str, str],
    max_source_chars: int = 2500,
) -> Tuple[Dict[str, str], Dict[str, Any]]:
    source_map: Dict[str, str] = {}
    source_type: Dict[str, str] = {}

    for num, title in references.items():
        title = clean_text(title)
        source_map[num] = f"Title: {title}"
        source_type[num] = "title_fallback"

    if db is None:
        return source_map, {
            "db_used": False,
            "source_type_counts": {
                "title_fallback": len(source_map),
                "db_title_abstract_exact": 0,
                "db_title_abstract_fuzzy": 0,
            },
        }

    for num, title in references.items():
        try:
            src, mode = db.get_source_by_title(title, max_source_chars=max_source_chars)
            if src and "Abstract:" in src:
                source_map[num] = src
                source_type[num] = mode
        except Exception:
            pass

    counts = {
        "title_fallback": 0,
        "db_title_abstract_exact": 0,
        "db_title_abstract_fuzzy": 0,
    }

    for v in source_type.values():
        counts[v] = counts.get(v, 0) + 1

    return source_map, {
        "db_used": True,
        "source_type_counts": counts,
    }


# =========================
# Extract cited claims
# =========================

@dataclass
class ClaimItem:
    claim: str
    citation_nums: List[str]
    unresolved_tokens: List[str]
    raw_sentence: str


def strip_references_section(text: str) -> str:
    parts = re.split(r"(?im)^\s*#{1,6}\s*references\s*$", text, maxsplit=1)
    return parts[0]


def strip_code_blocks(text: str) -> str:
    return re.sub(r"```.*?```", "", text, flags=re.DOTALL)


def strip_markdown_images(text: str) -> str:
    return re.sub(r"!\[[^\]]*\]\([^)]+\)", "", text)


def strip_markdown_tables(text: str) -> str:
    lines = []

    for line in text.splitlines():
        s = line.strip()
        if s.startswith("|") and s.endswith("|"):
            continue
        if re.match(r"^\s*\|?\s*[-:]+\s*(\|\s*[-:]+\s*)+\|?\s*$", line):
            continue
        lines.append(line)

    return "\n".join(lines)


def is_numeric_citation_group(group: str) -> bool:
    g = group.strip()

    if not re.search(r"\d", g):
        return False

    pattern = r"^\s*\d+\s*(?:[-–]\s*\d+)?(?:\s*[;,，]\s*\d+\s*(?:[-–]\s*\d+)?)*\s*$"
    return re.fullmatch(pattern, g) is not None


def expand_citation_group(group: str) -> List[str]:
    group = group.replace("，", ",").replace("–", "-")
    parts = re.split(r"[;,]", group)

    out: List[str] = []

    for p in parts:
        p = p.strip()
        if not p:
            continue

        if "-" in p:
            a, b = p.split("-", 1)
            a = a.strip()
            b = b.strip()

            if a.isdigit() and b.isdigit():
                start = int(a)
                end = int(b)

                if 0 < start <= end and end - start <= 50:
                    out.extend([str(i) for i in range(start, end + 1)])
                else:
                    out.append(str(start))
            else:
                nums = re.findall(r"\d+", p)
                out.extend(nums)
        else:
            nums = re.findall(r"\d+", p)
            out.extend(nums)

    return out


def parse_citations_from_sentence(sentence: str) -> List[str]:
    nums: List[str] = []

    for group in re.findall(r"(?<!\!)\[([^\]]+)\]", sentence):
        if is_numeric_citation_group(group):
            nums.extend(expand_citation_group(group))

    return list(dict.fromkeys(nums))


def remove_citation_marks(sentence: str) -> str:
    def repl(m):
        group = m.group(1)
        if is_numeric_citation_group(group):
            return ""
        return m.group(0)

    out = re.sub(r"(?<!\!)\[([^\]]+)\]", repl, sentence)
    out = re.sub(r"\s+", " ", out).strip()
    return out


def extract_cited_claims(
    survey_text: str,
    references: Dict[str, str],
    skip_tables: bool = True,
    skip_code_blocks: bool = True,
) -> Tuple[List[ClaimItem], Dict[str, Any]]:
    main_text = strip_references_section(survey_text)
    main_text = strip_markdown_images(main_text)

    if skip_code_blocks:
        main_text = strip_code_blocks(main_text)

    if skip_tables:
        main_text = strip_markdown_tables(main_text)

    text = re.sub(r"\n+", " ", main_text)

    sent_pat = re.compile(r"[^.!?。！？]*\[[^\]]+\][^.!?。！？]*(?:[.!?。！？]|$)")
    raw_sents = sent_pat.findall(text)

    claims: List[ClaimItem] = []
    total_citation_mentions = 0
    resolved_citation_mentions = 0
    unresolved_citation_mentions = 0
    unique_cited_refs = set()

    for raw in raw_sents:
        raw = raw.strip()
        citation_nums = parse_citations_from_sentence(raw)

        if not citation_nums:
            continue

        total_citation_mentions += len(citation_nums)

        resolved = []
        unresolved = []

        for num in citation_nums:
            if num in references:
                resolved.append(num)
                resolved_citation_mentions += 1
                unique_cited_refs.add(num)
            else:
                unresolved.append(num)
                unresolved_citation_mentions += 1

        if not resolved:
            continue

        claim = remove_citation_marks(raw)

        if len(claim) < 15:
            continue

        claims.append(
            ClaimItem(
                claim=claim,
                citation_nums=resolved,
                unresolved_tokens=unresolved,
                raw_sentence=raw,
            )
        )

    resolution_rate = (
        resolved_citation_mentions / total_citation_mentions
        if total_citation_mentions > 0
        else 0.0
    )

    reference_usage_recall = (
        len(unique_cited_refs) / len(references)
        if references
        else 0.0
    )

    link_f1 = harmonic_f1(resolution_rate, reference_usage_recall)

    stats = {
        "reference_count": len(references),
        "claims_found": len(claims),
        "total_citation_mentions": total_citation_mentions,
        "resolved_citation_mentions": resolved_citation_mentions,
        "unresolved_citation_mentions": unresolved_citation_mentions,
        "unique_cited_references": len(unique_cited_refs),
        "citation_resolution_rate": resolution_rate,
        "reference_usage_recall": reference_usage_recall,
        "link_f1": link_f1,
        "skip_tables": skip_tables,
        "skip_code_blocks": skip_code_blocks,
    }

    return claims, stats


# =========================
# NLI judge
# =========================

NLI_PROMPT = """
You are evaluating citation grounding in an academic survey.

Claim:
[CLAIM]

Cited source(s):
[SOURCE]

Question:
Is the core claim supported by the cited source(s)?

Guidelines:
- Reply Yes if the cited source(s) clearly support the central factual or technical claim.
- Reply No if the source(s) are unrelated, only vaguely related, or insufficient to support the claim.
- Do not judge writing quality. Only judge whether the citation supports the claim.

Only reply with exactly one word: Yes or No.
""".strip()


class NLIJudge:
    def __init__(
        self,
        model: str,
        api_key: str,
        api_url: str,
        cache_path: str = "",
        temperature: float = 0.0,
    ) -> None:
        self.model = model
        self.api_key = api_key
        self.api_url = api_url
        self.api_model = APIModel(model, api_key, api_url)
        self.cache_path = cache_path
        self.temperature = temperature
        self.cache: Dict[str, int] = {}

        if cache_path and os.path.exists(cache_path):
            try:
                with open(cache_path, "r", encoding="utf-8") as f:
                    self.cache = json.load(f)
                self.cache = {str(k): int(v) for k, v in self.cache.items()}
                print(f"[*] Loaded NLI cache: {cache_path}, entries={len(self.cache)}")
            except Exception:
                self.cache = {}

    def save_cache(self):
        if not self.cache_path:
            return

        try:
            os.makedirs(os.path.dirname(self.cache_path), exist_ok=True)
            with open(self.cache_path, "w", encoding="utf-8") as f:
                json.dump(self.cache, f, ensure_ascii=False, indent=2)
        except Exception:
            pass

    def make_key(self, claim: str, source: str) -> str:
        return stable_hash(self.model + "||" + claim + "||" + stable_hash(source))

    def yesno(self, claim: str, source: str) -> int:
        source = source.strip()
        claim = claim.strip()

        if not claim or not source:
            return 0

        key = self.make_key(claim, source)

        if key in self.cache:
            return int(self.cache[key])

        prompt = NLI_PROMPT.replace("[CLAIM]", claim).replace("[SOURCE]", source)

        try:
            resp = self.api_model.chat(prompt, temperature=self.temperature)
        except Exception as e:
            print(f"[WARN] NLI API failed: {e}")
            self.cache[key] = 0
            return 0

        ans = (resp or "").strip().lower()

        if re.match(r"^\s*yes\b", ans):
            val = 1
        elif re.match(r"^\s*no\b", ans):
            val = 0
        else:
            val = 1 if ("yes" in ans and "no" not in ans) else 0

        self.cache[key] = int(val)
        return int(val)


# =========================
# Citation grounding metrics
# =========================

def sample_indices(n: int, max_n: int, seed: int) -> List[int]:
    idxs = list(range(n))

    if max_n and max_n > 0 and n > max_n:
        rng = random.Random(seed)
        idxs = rng.sample(idxs, max_n)
        idxs.sort()

    return idxs


def truncate_source(src: str, max_chars: int) -> str:
    src = src.strip()

    if max_chars <= 0:
        return src

    if len(src) <= max_chars:
        return src

    return src[:max_chars] + "\n...[TRUNCATED]"


def build_combined_source(
    nums: List[str],
    source_map: Dict[str, str],
    max_source_chars: int,
    max_combined_chars: int,
) -> str:
    chunks = []

    for num in nums:
        src = source_map.get(num, "").strip()
        if not src:
            continue
        src = truncate_source(src, max_source_chars)
        chunks.append(f"[{num}] {src}")

    combined = "\n\n".join(chunks).strip()

    if max_combined_chars and max_combined_chars > 0 and len(combined) > max_combined_chars:
        combined = combined[:max_combined_chars] + "\n...[TRUNCATED]"

    return combined


def evaluate_grounding_for_file(
    json_path: str,
    nli: Optional[NLIJudge],
    db,
    args,
) -> Dict[str, Any]:
    survey, references = read_survey_json(json_path)

    claims, link_stats = extract_cited_claims(
        survey_text=survey,
        references=references,
        skip_tables=(not args.include_tables),
        skip_code_blocks=(not args.include_code),
    )

    source_map, source_stats = try_lookup_sources_from_db(
        db=db,
        references=references,
        max_source_chars=args.max_source_chars,
    )

    topic = os.path.splitext(os.path.basename(json_path))[0]

    record: Dict[str, Any] = {
        "file": json_path,
        "topic": topic,
        "reference_count": len(references),
        "claims_found": len(claims),
        **link_stats,
        **source_stats,
    }

    if not claims:
        record.update(
            {
                "claims_evaluated": 0,
                "precision_pairs_evaluated": 0,
                "citation_precision": 0.0,
                "citation_recall": 0.0,
                "citation_f1": 0.0,
                "recall_supported": 0,
                "precision_supported": 0,
            }
        )
        return record

    if args.no_nli:
        record.update(
            {
                "claims_evaluated": 0,
                "precision_pairs_evaluated": 0,
                "citation_precision": 0.0,
                "citation_recall": 0.0,
                "citation_f1": 0.0,
                "recall_supported": 0,
                "precision_supported": 0,
                "note": "NLI skipped. Only link-resolution metrics are meaningful.",
            }
        )
        return record

    if nli is None:
        raise RuntimeError("NLI judge is None but --no_nli is not set.")

    seed_for_file = args.seed + int(stable_hash(topic)[:8], 16)

    claim_idxs = sample_indices(len(claims), args.max_claims, seed_for_file)
    claims_eval = [claims[i] for i in claim_idxs]

    # Claim-level recall:
    # Does the whole cited source set support the claim?
    recall_flags = [0] * len(claims_eval)

    def recall_job(i: int) -> int:
        item = claims_eval[i]
        source = build_combined_source(
            nums=item.citation_nums,
            source_map=source_map,
            max_source_chars=args.max_source_chars,
            max_combined_chars=args.max_combined_source_chars,
        )
        return nli.yesno(item.claim, source)

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(recall_job, i): i for i in range(len(claims_eval))}

        it = as_completed(futs)
        if tqdm is not None and args.inner_progress:
            it = tqdm(it, total=len(futs), desc=f"Recall {topic[:35]}", leave=False)

        for fut in it:
            i = futs[fut]
            try:
                recall_flags[i] = int(fut.result() or 0)
            except Exception:
                recall_flags[i] = 0

    citation_recall = sum(recall_flags) / len(recall_flags) if recall_flags else 0.0

    # Pair-level precision:
    # Does each individual cited paper support the claim?
    pair_tasks: List[Tuple[str, str]] = []

    for item in claims_eval:
        for num in item.citation_nums:
            pair_tasks.append((item.claim, num))

    if args.max_precision_checks and args.max_precision_checks > 0 and len(pair_tasks) > args.max_precision_checks:
        rng = random.Random(seed_for_file + 17)
        pair_tasks = rng.sample(pair_tasks, args.max_precision_checks)

    precision_flags = [0] * len(pair_tasks)

    def precision_job(i: int) -> int:
        claim, num = pair_tasks[i]
        source = source_map.get(num, "").strip()
        source = truncate_source(source, args.max_source_chars)
        return nli.yesno(claim, source)

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(precision_job, i): i for i in range(len(pair_tasks))}

        it = as_completed(futs)
        if tqdm is not None and args.inner_progress:
            it = tqdm(it, total=len(futs), desc=f"Precision {topic[:35]}", leave=False)

        for fut in it:
            i = futs[fut]
            try:
                precision_flags[i] = int(fut.result() or 0)
            except Exception:
                precision_flags[i] = 0

    citation_precision = sum(precision_flags) / len(precision_flags) if precision_flags else 0.0
    citation_f1 = harmonic_f1(citation_precision, citation_recall)

    record.update(
        {
            "claims_evaluated": len(claims_eval),
            "precision_pairs_evaluated": len(pair_tasks),
            "citation_precision": citation_precision,
            "citation_recall": citation_recall,
            "citation_f1": citation_f1,
            "recall_supported": int(sum(recall_flags)),
            "precision_supported": int(sum(precision_flags)),
        }
    )

    return record


# =========================
# Save outputs
# =========================

CSV_FIELDS = [
    "topic",
    "file",
    "reference_count",
    "claims_found",
    "claims_evaluated",
    "precision_pairs_evaluated",
    "citation_precision",
    "citation_recall",
    "citation_f1",
    "citation_resolution_rate",
    "reference_usage_recall",
    "link_f1",
    "total_citation_mentions",
    "resolved_citation_mentions",
    "unresolved_citation_mentions",
    "unique_cited_references",
    "recall_supported",
    "precision_supported",
    "db_used",
    "source_type_counts",
    "skip_tables",
    "skip_code_blocks",
]


def write_jsonl(path: str, records: List[Dict[str, Any]]):
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def write_csv(path: str, records: List[Dict[str, Any]]):
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()

        for r in records:
            row = {}
            for k in CSV_FIELDS:
                v = r.get(k, "")
                if isinstance(v, (dict, list)):
                    v = json.dumps(v, ensure_ascii=False)
                row[k] = v
            writer.writerow(row)


def aggregate_records(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    valid = [r for r in records if r.get("claims_found", 0) > 0]

    def macro_mean(key: str) -> float:
        vals = [safe_float(r.get(key, 0.0)) for r in valid]
        return sum(vals) / len(vals) if vals else 0.0

    total_recall_supported = sum(int(r.get("recall_supported", 0)) for r in valid)
    total_claims_eval = sum(int(r.get("claims_evaluated", 0)) for r in valid)
    micro_recall = total_recall_supported / total_claims_eval if total_claims_eval else 0.0

    total_prec_supported = sum(int(r.get("precision_supported", 0)) for r in valid)
    total_pairs_eval = sum(int(r.get("precision_pairs_evaluated", 0)) for r in valid)
    micro_precision = total_prec_supported / total_pairs_eval if total_pairs_eval else 0.0

    micro_f1 = harmonic_f1(micro_precision, micro_recall)

    agg = {
        "num_files": len(records),
        "num_valid_files": len(valid),

        "macro_citation_precision": macro_mean("citation_precision"),
        "macro_citation_recall": macro_mean("citation_recall"),
        "macro_citation_f1": macro_mean("citation_f1"),

        "micro_citation_precision": micro_precision,
        "micro_citation_recall": micro_recall,
        "micro_citation_f1": micro_f1,

        "macro_citation_resolution_rate": macro_mean("citation_resolution_rate"),
        "macro_reference_usage_recall": macro_mean("reference_usage_recall"),
        "macro_link_f1": macro_mean("link_f1"),

        "total_claims_found": sum(int(r.get("claims_found", 0)) for r in records),
        "total_claims_evaluated": total_claims_eval,
        "total_precision_pairs_evaluated": total_pairs_eval,
        "total_references": sum(int(r.get("reference_count", 0)) for r in records),
    }

    return agg


def print_record_short(r: Dict[str, Any]):
    print(
        f"[OK] {r.get('topic')}\n"
        f"     refs={r.get('reference_count')} "
        f"claims={r.get('claims_found')} "
        f"eval_claims={r.get('claims_evaluated')} "
        f"P={safe_float(r.get('citation_precision')):.4f} "
        f"R={safe_float(r.get('citation_recall')):.4f} "
        f"F1={safe_float(r.get('citation_f1')):.4f} "
        f"resolution={safe_float(r.get('citation_resolution_rate')):.4f} "
        f"source_types={r.get('source_type_counts')}"
    )


# =========================
# Main
# =========================

def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate citation precision/recall/F1 for final generated surveys in new_output/none."
    )

    parser.add_argument(
        "--saving_path",
        default="./new_output/none",
        type=str,
        help="Folder containing final generated survey JSON files.",
    )

    parser.add_argument(
        "--recursive",
        action="store_true",
        help="Recursively search JSON files.",
    )

    parser.add_argument(
        "--max_files",
        default=0,
        type=int,
        help="Only evaluate first N files for debugging. 0 means all files.",
    )

    parser.add_argument(
        "--api_url",
        default="https://api.openai.com/v1/chat/completions",
        type=str,
        help="API URL for NLI judge.",
    )

    parser.add_argument(
        "--api_key",
        default="",
        type=str,
        help="API key for NLI judge.",
    )

    parser.add_argument(
        "--model",
        default="gpt-4o-2024-05-13",
        type=str,
        help="NLI judge model.",
    )
    parser.add_argument("--temperature", default=0.0, type=float)

    parser.add_argument(
        "--db_path",
        default="./database",
        type=str,
        help="MESS retrieval database path.",
    )

    parser.add_argument(
        "--no_db",
        action="store_true",
        help="Disable local title+abstract DB and use reference titles as sources.",
    )

    parser.add_argument(
        "--no_nli",
        action="store_true",
        help="Skip NLI calls. Useful for checking parsing and reference resolution only.",
    )

    parser.add_argument(
        "--max_claims",
        default=0,
        type=int,
        help="Max cited claims evaluated per file. 0 means all.",
    )

    parser.add_argument(
        "--max_precision_checks",
        default=0,
        type=int,
        help="Max claim-citation pairs evaluated per file. 0 means all.",
    )

    parser.add_argument(
        "--workers",
        default=4,
        type=int,
        help="Concurrent NLI API calls.",
    )

    parser.add_argument(
        "--seed",
        default=42,
        type=int,
        help="Random seed for sampling.",
    )

    parser.add_argument(
        "--include_tables",
        action="store_true",
        help="Include markdown tables when extracting cited claims. Default: skip tables.",
    )

    parser.add_argument(
        "--include_code",
        action="store_true",
        help="Include code blocks when extracting cited claims. Default: skip code blocks.",
    )

    parser.add_argument(
        "--max_source_chars",
        default=2500,
        type=int,
        help="Max characters per cited source in NLI prompt.",
    )

    parser.add_argument(
        "--max_combined_source_chars",
        default=12000,
        type=int,
        help="Max characters for all cited sources combined in claim-level recall.",
    )

    parser.add_argument(
        "--inner_progress",
        action="store_true",
        help="Show progress bars inside each file.",
    )

    parser.add_argument(
        "--output_prefix",
        default="citation_prf_summary",
        type=str,
        help="Output file prefix under saving_path.",
    )

    parser.add_argument(
        "--cache_path",
        default="",
        type=str,
        help="Optional NLI cache path. Default: saving_path/citation_nli_cache.json",
    )

    return parser.parse_args()


def main():
    args = parse_args()

    if not os.path.exists(args.saving_path):
        raise FileNotFoundError(f"saving_path not found: {args.saving_path}")

    json_files = collect_json_files(
        saving_path=args.saving_path,
        recursive=args.recursive,
        max_files=args.max_files,
    )

    if not json_files:
        print(f"No candidate JSON files found under: {args.saving_path}")
        return

    print(f"Found {len(json_files)} candidate JSON files under: {args.saving_path}")

    db = load_database(
        db_path=args.db_path,
        no_db=args.no_db,
    )

    nli = None

    if not args.no_nli:
        if not args.api_key:
            raise ValueError("Please provide --api_key, or use --no_nli for parsing-only mode.")

        cache_path = args.cache_path.strip()
        if not cache_path:
            cache_path = os.path.join(args.saving_path, "citation_nli_cache.json")

        nli = NLIJudge(
            model=args.model,
            api_key=args.api_key,
            api_url=args.api_url,
            cache_path=cache_path,
            temperature=args.temperature,
        )

    records: List[Dict[str, Any]] = []

    outer = json_files
    if tqdm is not None:
        outer = tqdm(json_files, desc="Evaluating survey JSON files")

    start_time = time.time()

    for path in outer:
        try:
            r = evaluate_grounding_for_file(
                json_path=path,
                nli=nli,
                db=db,
                args=args,
            )
            records.append(r)
            print_record_short(r)

            if nli is not None:
                nli.save_cache()

        except Exception as e:
            print(f"[ERROR] Failed to evaluate {path}: {e}")
            records.append(
                {
                    "file": path,
                    "topic": os.path.splitext(os.path.basename(path))[0],
                    "error": str(e),
                }
            )

    elapsed = time.time() - start_time

    jsonl_path = os.path.join(args.saving_path, f"{args.output_prefix}.jsonl")
    csv_path = os.path.join(args.saving_path, f"{args.output_prefix}.csv")
    agg_path = os.path.join(args.saving_path, f"{args.output_prefix}_aggregate.json")

    write_jsonl(jsonl_path, records)
    write_csv(csv_path, records)

    agg = aggregate_records(records)
    agg["elapsed_seconds"] = elapsed
    agg["saving_path"] = args.saving_path
    agg["model"] = args.model
    agg["max_claims"] = args.max_claims
    agg["max_precision_checks"] = args.max_precision_checks
    agg["no_nli"] = args.no_nli
    agg["no_db"] = args.no_db

    with open(agg_path, "w", encoding="utf-8") as f:
        json.dump(agg, f, ensure_ascii=False, indent=2)

    print("\n================ Aggregate ================")
    print(json.dumps(agg, ensure_ascii=False, indent=2))
    print("===========================================")
    print(f"Saved JSONL: {jsonl_path}")
    print(f"Saved CSV:   {csv_path}")
    print(f"Saved AGG:   {agg_path}")


if __name__ == "__main__":
    main()
