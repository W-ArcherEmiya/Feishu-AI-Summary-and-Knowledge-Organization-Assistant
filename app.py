import base64
import io
import json
import hashlib
import html
import mimetypes
import os
import re
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from collections import Counter
from datetime import datetime, timezone
from fastapi import FastAPI, Request, UploadFile
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from html.parser import HTMLParser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import numpy as np
from pathlib import Path
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, FieldCondition, Filter, MatchAny, PointIdsList, PointStruct, VectorParams
from threading import Lock
from uuid import uuid4
import xml.etree.ElementTree as ET

try:
    from pypdf import PdfReader
except Exception:  # pragma: no cover - optional dependency at runtime
    PdfReader = None


BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
DATA_DIR = BASE_DIR / "data"
ENV_FILE = BASE_DIR / ".env"
LIBRARY_FILE = DATA_DIR / "knowledge_base.json"
AGENT_SESSION_FILE = DATA_DIR / "agent_sessions.json"
QDRANT_DIR = DATA_DIR / "qdrant"
QDRANT_COLLECTION = "knowledge_chunks"
EMBED_DIMENSION = 256
OPENAI_TRANSCRIPTION_MODEL = "gpt-4o-mini-transcribe"
SUPPORTED_DOCUMENT_EXTENSIONS = {"txt", "md", "markdown", "csv", "json", "html", "htm", "pdf", "docx"}
SUPPORTED_AUDIO_EXTENSIONS = {"mp3", "wav", "m4a", "ogg", "webm", "mp4", "mpeg", "mpga", "flac", "aac"}

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8000
DEFAULT_MODELS = {
    "openai": "gpt-4o-mini",
    "gemini": "gemini-flash-latest",
    "mock": "local-preview",
}
TEMPLATES = {
    "general": "通用摘要",
    "meeting": "会议纪要",
    "class": "课堂总结",
    "reading": "阅读摘要",
}
LIST_FIELDS = ("keywords", "action_items", "review_questions", "follow_ups", "tags")
OWNER_MARKERS = ("产品", "研发", "测试", "运营", "设计", "市场", "销售", "客服", "PM", "负责人")
ACTION_MARKERS = (
    "TODO", "todo", "待办", "行动", "需要", "请", "跟进", "deadline", "截止",
    "整理", "完成", "准备", "补充", "推进", "同步", "发布", "确认", "输出", "回归",
    "联调", "上线", "评审", "交付", "修复",
)
TIME_MARKERS = ("今天", "明天", "后天", "本周", "下周", "周一", "周二", "周三", "周四", "周五", "周六", "周日", "前", "后")
STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "have", "will", "into", "about",
    "请", "我们", "你们", "一个", "以及", "进行", "因为", "如果", "需要", "已经", "相关", "内容", "通过", "可以",
}
LIBRARY_LOCK = Lock()
SESSION_LOCK = Lock()
QDRANT_CLIENT: QdrantClient | None = None


def load_env_file(path: Path) -> None:
    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


load_env_file(ENV_FILE)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def ensure_data_dir() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)


def load_library() -> dict:
    ensure_data_dir()
    if not LIBRARY_FILE.exists():
        return {"documents": []}
    try:
        return json.loads(LIBRARY_FILE.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {"documents": []}


KNOWLEDGE_LIBRARY = load_library()


def load_agent_sessions() -> dict:
    ensure_data_dir()
    if not AGENT_SESSION_FILE.exists():
        return {"sessions": []}
    try:
        return json.loads(AGENT_SESSION_FILE.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {"sessions": []}


AGENT_SESSIONS = load_agent_sessions()


def save_library() -> None:
    ensure_data_dir()
    LIBRARY_FILE.write_text(
        json.dumps(KNOWLEDGE_LIBRARY, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def save_agent_sessions() -> None:
    ensure_data_dir()
    AGENT_SESSION_FILE.write_text(
        json.dumps(AGENT_SESSIONS, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def get_qdrant_client() -> QdrantClient:
    global QDRANT_CLIENT
    if QDRANT_CLIENT is None:
        ensure_data_dir()
        QDRANT_DIR.mkdir(parents=True, exist_ok=True)
        QDRANT_CLIENT = QdrantClient(path=str(QDRANT_DIR))
    return QDRANT_CLIENT


def ensure_qdrant_collection() -> None:
    client = get_qdrant_client()
    if not client.collection_exists(QDRANT_COLLECTION):
        client.create_collection(
            collection_name=QDRANT_COLLECTION,
            vectors_config=VectorParams(size=EMBED_DIMENSION, distance=Distance.COSINE),
        )


class VisibleTextParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self._skip_depth = 0
        self._chunks: list[str] = []

    def handle_starttag(self, tag: str, attrs) -> None:
        if tag in {"script", "style", "noscript"}:
            self._skip_depth += 1

    def handle_endtag(self, tag: str) -> None:
        if tag in {"script", "style", "noscript"} and self._skip_depth > 0:
            self._skip_depth -= 1

    def handle_data(self, data: str) -> None:
        if self._skip_depth > 0:
            return
        cleaned = re.sub(r"\s+", " ", data).strip()
        if cleaned:
            self._chunks.append(cleaned)

    def get_text(self) -> str:
        return "\n".join(self._chunks)


def read_json(handler: BaseHTTPRequestHandler) -> dict:
    content_length = int(handler.headers.get("Content-Length", "0"))
    raw = handler.rfile.read(content_length) if content_length else b"{}"
    if not raw:
        return {}
    return json.loads(raw.decode("utf-8"))


def send_json(handler: BaseHTTPRequestHandler, status: int, payload: dict) -> None:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json; charset=utf-8")
    handler.send_header("Content-Length", str(len(data)))
    handler.end_headers()
    handler.wfile.write(data)


def guess_mime_type(path: Path) -> str:
    guessed, _ = mimetypes.guess_type(path.name)
    return guessed or "application/octet-stream"


def resolve_static_path(route_path: str) -> Path | None:
    relative = "index.html" if route_path in {"/", "/index.html"} else route_path.lstrip("/")
    candidate = (STATIC_DIR / relative).resolve()
    if STATIC_DIR.resolve() not in candidate.parents and candidate != STATIC_DIR.resolve():
        return None
    return candidate if candidate.exists() and candidate.is_file() else None


def serve_file(handler: BaseHTTPRequestHandler, path: Path) -> None:
    body = path.read_bytes()
    handler.send_response(HTTPStatus.OK)
    handler.send_header("Content-Type", f"{guess_mime_type(path)}; charset=utf-8")
    handler.send_header("Content-Length", str(len(body)))
    handler.end_headers()
    handler.wfile.write(body)


def strip_code_fence(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```(?:json)?\s*", "", stripped)
        stripped = re.sub(r"\s*```$", "", stripped)
    return stripped.strip()


def extract_json_from_text(text: str) -> dict | None:
    stripped = strip_code_fence(text)
    try:
        return json.loads(stripped)
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{.*\}", stripped, flags=re.DOTALL)
    if not match:
        return None
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return None


def ensure_list(value) -> list[str]:
    if isinstance(value, list):
        items = value
    elif isinstance(value, str):
        items = re.split(r"[\n,，;；]+", value)
    else:
        items = []
    cleaned: list[str] = []
    seen: set[str] = set()
    for item in items:
        text = str(item).strip().lstrip("-").strip()
        if text and text not in seen:
            seen.add(text)
            cleaned.append(text)
    return cleaned


def sentence_split(text: str) -> list[str]:
    parts = re.split(r"[。！？!?；;\n]+", text)
    return [item.strip(" -\t，,") for item in parts if item.strip(" -\t，,")]


def clause_split(text: str) -> list[str]:
    return [item.strip(" -\t，,。") for item in re.split(r"[，,。！？!?；;\n]+", text) if item.strip(" -\t，,。")]


def detect_owner(text: str) -> str:
    for marker in OWNER_MARKERS:
        if marker in text:
            return marker
    return ""


def detect_deadline(text: str) -> str:
    patterns = [
        r"(今天|明天|后天)",
        r"(本周(?:内)?|下周(?:内)?)",
        r"(周[一二三四五六日天](?:前|后)?)",
        r"(\d{1,2}月\d{1,2}日(?:前|后)?)",
        r"(\d{1,2}号(?:前|后)?)",
        r"(\d{4}-\d{1,2}-\d{1,2}(?:前|后)?)",
    ]
    for pattern in patterns:
        match = re.search(pattern, text)
        if match:
            return match.group(1)
    return ""


def normalize_task_text(text: str, owner: str, deadline: str) -> str:
    task = text.strip().lstrip("请").strip()
    if owner:
        task = task.replace(owner, "", 1).strip(" ：:，,")
    if deadline:
        task = task.replace(deadline, "", 1).strip(" ：:，,")
    task = re.sub(r"^(负责|需要|安排|请负责)", "", task).strip(" ：:，,")
    return task or text.strip()


def normalize_structured_action_item(item: dict) -> dict:
    raw_text = str(item.get("raw_text", "")).strip()
    owner = str(item.get("owner", "")).strip()
    task = str(item.get("task", "")).strip()
    deadline = str(item.get("deadline", "")).strip()
    if raw_text and not owner:
        owner = detect_owner(raw_text)
    if raw_text and not deadline:
        deadline = detect_deadline(raw_text)
    if raw_text and not task:
        task = normalize_task_text(raw_text, owner, deadline)
    return {
        "owner": owner,
        "task": task,
        "deadline": deadline,
        "raw_text": raw_text or "整理本次内容的关键结论并确认下一步负责人。",
    }


def ensure_structured_action_items(value, fallback_text: str) -> list[dict]:
    items = value if isinstance(value, list) else []
    normalized: list[dict] = []
    seen: set[str] = set()
    for item in items:
        if isinstance(item, dict):
            candidate = normalize_structured_action_item(item)
        else:
            text = str(item).strip()
            candidate = normalize_structured_action_item({"raw_text": text})
        key = "|".join(
            [
                candidate.get("owner", ""),
                candidate.get("task", ""),
                candidate.get("deadline", ""),
                candidate.get("raw_text", ""),
            ]
        )
        if key not in seen and candidate.get("raw_text"):
            seen.add(key)
            normalized.append(candidate)
    if normalized:
        return normalized
    if not fallback_text:
        fallback_text = "整理本次内容的关键结论并确认下一步负责人。"
    return [normalize_structured_action_item({"raw_text": text}) for text in detect_action_items(fallback_text)]


def extract_keywords(text: str, limit: int = 6) -> list[str]:
    clauses = [
        re.sub(r"^(请|需要|建议|安排)", "", chunk).strip()
        for chunk in re.split(r"[，,。！？!?；;\n]+", text)
    ]
    clause_keywords = [
        chunk for chunk in clauses
        if 2 <= len(chunk) <= 14 and chunk not in STOPWORDS
    ]
    english_chunks = [word.lower() for word in re.findall(r"[A-Za-z][A-Za-z\-]{3,20}", text)]
    candidates = clause_keywords + english_chunks
    counter = Counter(item for item in candidates if item and item not in STOPWORDS and not item.isdigit())
    return [word for word, _ in counter.most_common(limit)]


def detect_action_items(text: str, limit: int = 5) -> list[str]:
    candidates = clause_split(text)
    matches = []

    for line in candidates:
        has_owner = any(marker in line for marker in OWNER_MARKERS)
        has_action = any(marker in line for marker in ACTION_MARKERS)
        has_time = any(marker in line for marker in TIME_MARKERS)
        if has_owner and (has_action or has_time):
            matches.append(line)

    if not matches:
        matches = [
            line for line in candidates
            if line.strip() and any(marker in line for marker in ACTION_MARKERS)
        ]
    if not matches:
        matches = ["整理本次内容的关键结论并确认下一步负责人。"]

    cleaned: list[str] = []
    seen: set[str] = set()
    for item in matches:
        normalized = item.strip().lstrip("请").strip()
        if normalized and normalized not in seen:
            seen.add(normalized)
            cleaned.append(normalized)
    return cleaned[:limit]


def build_local_fallback(text: str, template_key: str) -> dict:
    sentences = sentence_split(text)
    template_questions = {
        "meeting": ["这次会议的最终决策是什么？", "还有哪些事项需要继续跟进？"],
        "class": ["本次课程最重要的三个知识点是什么？", "哪些概念还需要进一步练习？"],
        "reading": ["作者的核心观点是什么？", "哪些论据最值得二次查证？"],
    }
    summary = " ".join(sentences[:3]) if sentences else text[:180]
    keywords = extract_keywords(text)
    return {
        "summary": summary or "暂无可用摘要，请补充更完整的内容。",
        "keywords": keywords,
        "action_items": detect_action_items(text),
        "structured_action_items": ensure_structured_action_items([], text),
        "review_questions": template_questions.get(
            template_key,
            ["这段内容最值得记住的结论是什么？", "接下来应该优先处理什么？"],
        ),
        "follow_ups": [
            "把结论同步给相关成员并收集反馈。",
            "一周后回顾本次输出是否产生实际推进。",
        ],
        "tags": keywords[:4] or ["AI摘要", "知识整理"],
    }


def normalize_result(payload: dict, source_text: str, template_key: str) -> dict:
    normalized = {
        "summary": str(payload.get("summary", "")).strip(),
        "keywords": ensure_list(payload.get("keywords")),
        "action_items": ensure_list(payload.get("action_items")),
        "structured_action_items": ensure_structured_action_items(payload.get("structured_action_items"), source_text),
        "review_questions": ensure_list(payload.get("review_questions")),
        "follow_ups": ensure_list(payload.get("follow_ups")),
        "tags": ensure_list(payload.get("tags")),
    }
    fallback = build_local_fallback(source_text, template_key)
    if not normalized["summary"]:
        normalized["summary"] = fallback["summary"]
    for field in LIST_FIELDS:
        if not normalized[field]:
            normalized[field] = fallback[field]
    if not normalized["structured_action_items"]:
        normalized["structured_action_items"] = fallback["structured_action_items"]
    if not normalized["action_items"]:
        normalized["action_items"] = [
            item["raw_text"] for item in normalized["structured_action_items"] if item.get("raw_text")
        ]
    return normalized


def template_instruction(template_key: str) -> str:
    template_map = {
        "general": "适合整理通用沟通、笔记、文档片段。",
        "meeting": "突出会议背景、关键决策、负责人、截止时间和风险。",
        "class": "突出知识点、公式概念、易错点和可复习题。",
        "reading": "突出主题、论点、证据、启发和可延伸阅读方向。",
    }
    return template_map.get(template_key, template_map["general"])


def build_prompt(template_key: str) -> str:
    return (
        "你是飞书知识助手。\n"
        "请阅读用户输入内容，并严格输出 JSON 对象，不要输出任何额外说明。\n"
        "JSON 字段必须包含：summary, keywords, action_items, structured_action_items, review_questions, follow_ups, tags。\n"
        "字段要求：\n"
        "- summary: 120 字以内的中文摘要。\n"
        "- keywords: 3-8 个关键词数组。\n"
        "- action_items: 0-6 个行动项数组，尽量提炼负责人、动作和时间。\n"
        "- structured_action_items: 0-6 个对象数组，每个对象包含 owner, task, deadline, raw_text。\n"
        "- review_questions: 2-5 个复习问题数组。\n"
        "- follow_ups: 2-5 个后续建议数组。\n"
        "- tags: 2-6 个可用于归档的短标签数组。\n"
        f"- 当前模板：{TEMPLATES.get(template_key, TEMPLATES['general'])}，{template_instruction(template_key)}\n"
        "如果原文没有明确行动项，也要根据内容给出合理的下一步建议。"
    )


def resolve_api_key(provider: str, request_key: str | None) -> str:
    if request_key and str(request_key).strip():
        return str(request_key).strip()
    if provider == "openai":
        return os.getenv("OPENAI_API_KEY", "")
    if provider == "gemini":
        return os.getenv("GEMINI_API_KEY", "") or os.getenv("GOOGLE_API_KEY", "")
    return ""


def friendly_http_error_message(status_code: int, details: str) -> str:
    parsed: dict = {}
    try:
        parsed = json.loads(details) if details else {}
    except json.JSONDecodeError:
        parsed = {}

    error_info = parsed.get("error", {}) if isinstance(parsed.get("error"), dict) else {}
    openai_code = str(error_info.get("code", "")).strip().lower()
    openai_type = str(error_info.get("type", "")).strip().lower()
    openai_message = str(error_info.get("message", "")).strip()

    gemini_status = str(error_info.get("status", "")).strip().upper()
    gemini_message = str(error_info.get("message", "")).strip()
    retry_delay = ""
    details_list = error_info.get("details", []) if isinstance(error_info.get("details"), list) else []
    is_gemini_error = bool(gemini_status or details_list)
    for item in details_list:
        if isinstance(item, dict) and str(item.get("@type", "")).endswith("RetryInfo"):
            retry_delay = str(item.get("retryDelay", "")).strip()
            break

    if status_code == 429 and is_gemini_error and gemini_status == "RESOURCE_EXHAUSTED":
        suffix = f" 建议等待 {retry_delay} 后重试。" if retry_delay else " 请稍后重试。"
        return "Gemini 免费额度或频率限制已用尽，当前请求被拒绝。" + suffix
    if status_code == 429 and is_gemini_error and gemini_message:
        return f"Gemini 配额不足或触发限流：{gemini_message}"
    if status_code == 429 and (openai_code == "insufficient_quota" or openai_type == "insufficient_quota"):
        return "OpenAI 额度不足或当前项目未开通可用计费，暂时无法调用真实模型。请检查余额、项目配额和 Billing 设置。"
    if status_code == 429 and openai_message:
        return f"OpenAI 请求被限流或额度不足：{openai_message}"

    if status_code >= 400:
        compact_message = openai_message or gemini_message
        if compact_message:
            return f"HTTP {status_code}：{compact_message}"
        if details.strip():
            return f"HTTP {status_code}：{details[:240]}"
    return f"HTTP {status_code}: {details}"


def post_json(url: str, payload: dict, headers: dict[str, str], timeout: int = 90) -> dict:
    data = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(url, data=data, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            charset = response.headers.get_content_charset("utf-8")
            body = response.read().decode(charset)
            return json.loads(body) if body else {}
    except urllib.error.HTTPError as error:
        details = error.read().decode("utf-8", errors="ignore")
        raise RuntimeError(friendly_http_error_message(error.code, details)) from error
    except urllib.error.URLError as error:
        raise RuntimeError(f"网络请求失败: {error.reason}") from error


def post_multipart_json(
    url: str,
    fields: dict[str, str],
    files: list[tuple[str, str, str, bytes]],
    headers: dict[str, str],
    timeout: int = 180,
) -> dict:
    boundary = f"----CodexBoundary{uuid4().hex}"
    body = bytearray()
    for key, value in fields.items():
        body.extend(f"--{boundary}\r\n".encode("utf-8"))
        body.extend(f'Content-Disposition: form-data; name="{key}"\r\n\r\n'.encode("utf-8"))
        body.extend(str(value).encode("utf-8"))
        body.extend(b"\r\n")
    for field_name, filename, content_type, data in files:
        body.extend(f"--{boundary}\r\n".encode("utf-8"))
        body.extend(
            (
                f'Content-Disposition: form-data; name="{field_name}"; '
                f'filename="{filename}"\r\n'
            ).encode("utf-8")
        )
        body.extend(f"Content-Type: {content_type}\r\n\r\n".encode("utf-8"))
        body.extend(data)
        body.extend(b"\r\n")
    body.extend(f"--{boundary}--\r\n".encode("utf-8"))

    request_headers = dict(headers)
    request_headers["Content-Type"] = f"multipart/form-data; boundary={boundary}"
    request = urllib.request.Request(url, data=bytes(body), headers=request_headers, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            charset = response.headers.get_content_charset("utf-8")
            raw_body = response.read().decode(charset, errors="ignore")
            return json.loads(raw_body) if raw_body else {}
    except urllib.error.HTTPError as error:
        details = error.read().decode("utf-8", errors="ignore")
        raise RuntimeError(friendly_http_error_message(error.code, details)) from error
    except urllib.error.URLError as error:
        raise RuntimeError(f"缃戠粶璇锋眰澶辫触: {error.reason}") from error


def parse_form_json(value: object, fallback):
    if value in (None, ""):
        return fallback
    if isinstance(value, (dict, list)):
        return value
    try:
        parsed = json.loads(str(value))
    except (TypeError, ValueError):
        return fallback
    return parsed if isinstance(parsed, type(fallback)) else fallback


def parse_form_bool(value: object) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def normalize_uploaded_file(filename: str, content_type: str, data: bytes) -> dict:
    safe_name = Path(filename or "upload").name
    inferred_type = content_type or mimetypes.guess_type(safe_name)[0] or "application/octet-stream"
    return {"filename": safe_name, "content_type": inferred_type, "data": data}


async def parse_request_payload(request: Request) -> dict:
    content_type = request.headers.get("content-type", "")
    if "multipart/form-data" not in content_type:
        try:
            return await request.json()
        except Exception:
            return {}

    form = await request.form()
    payload: dict[str, object] = {}
    for key, value in form.multi_items():
        if isinstance(value, UploadFile):
            data = await value.read()
            payload[key] = normalize_uploaded_file(value.filename or "upload", value.content_type or "", data)
        else:
            payload[key] = value

    payload["selectedDocumentIds"] = parse_form_json(payload.get("selectedDocumentIds"), [])
    payload["latestAnalysis"] = parse_form_json(payload.get("latestAnalysis"), {})
    payload["reuseLatestAnalysis"] = parse_form_bool(payload.get("reuseLatestAnalysis"))
    payload["uploadedFile"] = payload.get("file") if isinstance(payload.get("file"), dict) else payload.get("uploadedFile")
    return payload


def uploaded_file_extension(uploaded_file: dict) -> str:
    return Path(str(uploaded_file.get("filename", ""))).suffix.lower().lstrip(".")


def decode_uploaded_text(data: bytes) -> str:
    for encoding in ("utf-8-sig", "utf-8", "gb18030", "utf-16", "latin-1"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="ignore")


def extract_pdf_text(data: bytes) -> str:
    if PdfReader is None:
        raise ValueError("PDF 文档解析需要安装 pypdf，请先安装 requirements.txt 中的依赖。")
    reader = PdfReader(io.BytesIO(data))
    text = "\n\n".join((page.extract_text() or "").strip() for page in reader.pages).strip()
    if not text:
        raise ValueError("PDF 文档未提取到可用文本，请尝试更换文档或直接粘贴正文。")
    return text


def extract_docx_text(data: bytes) -> str:
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            xml_bytes = archive.read("word/document.xml")
    except (KeyError, zipfile.BadZipFile) as error:
        raise ValueError("DOCX 文档读取失败，请确认文件格式正确。") from error
    namespace = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
    root = ET.fromstring(xml_bytes)
    paragraphs = []
    for paragraph in root.findall(".//w:p", namespace):
        line = "".join(node.text or "" for node in paragraph.findall(".//w:t", namespace)).strip()
        if line:
            paragraphs.append(line)
    text = "\n".join(paragraphs).strip()
    if not text:
        raise ValueError("DOCX 文档未提取到可用文本。")
    return text


def extract_uploaded_document_text(uploaded_file: dict) -> str:
    extension = uploaded_file_extension(uploaded_file)
    content_type = str(uploaded_file.get("content_type", "")).lower()
    data = uploaded_file.get("data", b"")
    if not isinstance(data, (bytes, bytearray)) or not data:
        raise ValueError("上传文档为空，请重新选择文件。")

    if extension == "pdf" or "pdf" in content_type:
        return extract_pdf_text(bytes(data))
    if extension == "docx" or "wordprocessingml.document" in content_type:
        return extract_docx_text(bytes(data))

    text = decode_uploaded_text(bytes(data))
    if "html" in content_type or extension in {"html", "htm"}:
        parser = VisibleTextParser()
        parser.feed(text)
        text = parser.get_text()
    elif extension == "json":
        try:
            text = json.dumps(json.loads(text), ensure_ascii=False, indent=2)
        except ValueError:
            pass
    cleaned = re.sub(r"\n{3,}", "\n\n", html.unescape(text)).strip()
    if not cleaned:
        raise ValueError("文档未提取到可用文本。")
    return cleaned


def upload_file_to_gemini(api_key: str, uploaded_file: dict) -> dict:
    mime_type = str(uploaded_file.get("content_type", "")).strip() or "application/octet-stream"
    file_name = str(uploaded_file.get("filename", "upload")).strip() or "upload"
    data = uploaded_file.get("data", b"")
    if not isinstance(data, (bytes, bytearray)) or not data:
        raise ValueError("上传文件为空，请重新选择。")

    start_headers = {
        "Content-Type": "application/json",
        "X-Goog-Upload-Protocol": "resumable",
        "X-Goog-Upload-Command": "start",
        "X-Goog-Upload-Header-Content-Length": str(len(data)),
        "X-Goog-Upload-Header-Content-Type": mime_type,
    }
    start_request = urllib.request.Request(
        f"https://generativelanguage.googleapis.com/upload/v1beta/files?key={urllib.parse.quote(api_key)}",
        data=json.dumps({"file": {"display_name": Path(file_name).stem[:80] or "upload"}}).encode("utf-8"),
        headers=start_headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(start_request, timeout=120) as response:
            upload_url = response.headers.get("X-Goog-Upload-URL") or response.headers.get("x-goog-upload-url")
    except urllib.error.HTTPError as error:
        details = error.read().decode("utf-8", errors="ignore")
        raise RuntimeError(friendly_http_error_message(error.code, details)) from error
    except urllib.error.URLError as error:
        raise RuntimeError(f"缃戠粶璇锋眰澶辫触: {error.reason}") from error

    if not upload_url:
        raise RuntimeError("Gemini 文件上传失败，未获取到上传地址。")

    upload_request = urllib.request.Request(
        upload_url,
        data=bytes(data),
        headers={
            "Content-Length": str(len(data)),
            "X-Goog-Upload-Offset": "0",
            "X-Goog-Upload-Command": "upload, finalize",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(upload_request, timeout=180) as response:
            charset = response.headers.get_content_charset("utf-8")
            body = response.read().decode(charset, errors="ignore")
            payload = json.loads(body) if body else {}
    except urllib.error.HTTPError as error:
        details = error.read().decode("utf-8", errors="ignore")
        raise RuntimeError(friendly_http_error_message(error.code, details)) from error
    except urllib.error.URLError as error:
        raise RuntimeError(f"缃戠粶璇锋眰澶辫触: {error.reason}") from error

    file_info = payload.get("file", {}) if isinstance(payload, dict) else {}
    if not file_info.get("uri"):
        raise RuntimeError("Gemini 文件上传成功但未返回 file_uri。")
    return file_info


def delete_gemini_file(api_key: str, file_name: str) -> None:
    if not file_name:
        return
    request = urllib.request.Request(
        f"https://generativelanguage.googleapis.com/v1beta/{file_name}?key={urllib.parse.quote(api_key)}",
        method="DELETE",
    )
    try:
        with urllib.request.urlopen(request, timeout=30):
            return
    except Exception:
        return


def transcribe_audio_with_openai(api_key: str, uploaded_file: dict) -> str:
    response = post_multipart_json(
        "https://api.openai.com/v1/audio/transcriptions",
        {"model": OPENAI_TRANSCRIPTION_MODEL, "language": "zh", "response_format": "json"},
        [
            (
                "file",
                str(uploaded_file.get("filename", "audio")),
                str(uploaded_file.get("content_type", "application/octet-stream")),
                bytes(uploaded_file.get("data", b"")),
            )
        ],
        {"Authorization": f"Bearer {api_key}"},
        timeout=240,
    )
    transcript = str(response.get("text", "")).strip()
    if not transcript:
        raise RuntimeError("OpenAI 已接收录音音频，但未返回转写文本。")
    return transcript


def transcribe_audio_with_gemini(model: str, api_key: str, uploaded_file: dict) -> str:
    file_info = upload_file_to_gemini(api_key, uploaded_file)
    file_name = str(file_info.get("name", "")).strip()
    try:
        clean_model = model.replace("models/", "")
        endpoint = (
            "https://generativelanguage.googleapis.com/v1beta/models/"
            f"{urllib.parse.quote(clean_model)}:generateContent?key={urllib.parse.quote(api_key)}"
        )
        payload = {
            "contents": [
                {
                    "role": "user",
                    "parts": [
                        {"text": "请把这段音频完整转写成文字，尽量保留段落和要点，不要额外总结。"},
                        {
                            "file_data": {
                                "mime_type": str(file_info.get("mimeType") or uploaded_file.get("content_type", "application/octet-stream")),
                                "file_uri": str(file_info.get("uri", "")).strip(),
                            }
                        },
                    ],
                }
            ],
            "generationConfig": {"temperature": 0.1},
        }
        response = post_json(endpoint, payload, {"Content-Type": "application/json"}, timeout=240)
        parts = response.get("candidates", [{}])[0].get("content", {}).get("parts", [])
        transcript = "\n".join(
            str(part.get("text", "")).strip()
            for part in parts
            if isinstance(part, dict) and str(part.get("text", "")).strip()
        ).strip()
        if not transcript:
            raise RuntimeError("Gemini 已接收录音音频，但未返回转写文本。")
        return transcript
    finally:
        delete_gemini_file(api_key, file_name)


def transcribe_audio_file(provider: str, model: str, api_key: str, uploaded_file: dict) -> tuple[str, dict]:
    if provider == "openai":
        if not api_key:
            raise ValueError("上传录音文件进行转写时，请提供 OpenAI API Key。")
        return transcribe_audio_with_openai(api_key, uploaded_file), {
            "transcriptionProvider": "openai",
            "transcriptionModel": OPENAI_TRANSCRIPTION_MODEL,
        }
    if provider == "gemini":
        if not api_key:
            raise ValueError("上传录音文件进行转写时，请提供 Gemini API Key。")
        return transcribe_audio_with_gemini(model, api_key, uploaded_file), {
            "transcriptionProvider": "gemini",
            "transcriptionModel": model,
        }
    raise ValueError("本地演示模式暂不支持录音文件转写，请切换到 OpenAI 或 Gemini。")


def call_openai(model: str, api_key: str, prompt: str, source_text: str) -> str:
    payload = {
        "model": model,
        "temperature": 0.3,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": prompt},
            {"role": "user", "content": f"请根据以下内容完成结构化整理：\n{source_text}"},
        ],
    }
    response = post_json(
        "https://api.openai.com/v1/chat/completions",
        payload,
        {"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
    )
    return response["choices"][0]["message"]["content"]


def call_gemini(model: str, api_key: str, prompt: str, source_text: str) -> str:
    clean_model = model.replace("models/", "")
    endpoint = (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        f"{urllib.parse.quote(clean_model)}:generateContent?key={urllib.parse.quote(api_key)}"
    )
    payload = {
        "systemInstruction": {"parts": [{"text": prompt}]},
        "contents": [{"role": "user", "parts": [{"text": f"请根据以下内容完成结构化整理：\n{source_text}"}]}],
        "generationConfig": {"temperature": 0.3, "responseMimeType": "application/json"},
    }
    response = post_json(endpoint, payload, {"Content-Type": "application/json"})
    return response["candidates"][0]["content"]["parts"][0]["text"]


def fetch_public_text(url: str) -> str:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in {"http", "https"}:
        raise ValueError("只支持 http 或 https 链接。")
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 CodexMVP/1.0"}, method="GET")
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            content_type = response.headers.get("Content-Type", "")
            charset = response.headers.get_content_charset("utf-8")
            raw = response.read(1024 * 1024).decode(charset, errors="ignore")
    except urllib.error.HTTPError as error:
        raise RuntimeError(f"读取链接失败，HTTP {error.code}。如果是私有飞书文档，请直接粘贴正文内容。") from error
    except urllib.error.URLError as error:
        raise RuntimeError(f"读取链接失败：{error.reason}") from error
    if "html" in content_type:
        parser = VisibleTextParser()
        parser.feed(raw)
        text = parser.get_text()
    else:
        text = raw
    cleaned = re.sub(r"\n{3,}", "\n\n", text).strip()
    if len(cleaned) < 30:
        raise RuntimeError("链接正文提取结果过短，请直接粘贴飞书文档内容再试。")
    return cleaned


def analyze_content(provider: str, model: str, template_key: str, source_text: str, api_key: str) -> dict:
    if provider == "mock":
        return normalize_result(build_local_fallback(source_text, template_key), source_text, template_key)
    prompt = build_prompt(template_key)
    if provider == "openai":
        raw_response = call_openai(model, api_key, prompt, source_text)
    elif provider == "gemini":
        raw_response = call_gemini(model, api_key, prompt, source_text)
    else:
        raise ValueError("暂不支持该模型提供商。")
    parsed = extract_json_from_text(raw_response)
    if not parsed:
        raise RuntimeError("模型返回内容不是合法 JSON，请调整输入内容或更换模型重试。")
    return normalize_result(parsed, source_text, template_key)


def first_non_empty_sentence(text: str) -> str:
    sentences = sentence_split(text)
    return sentences[0] if sentences else text.strip()


def generated_title_from_analysis(analysis: dict | None) -> str:
    if not isinstance(analysis, dict):
        return ""
    summary = str(analysis.get("summary", "")).strip()
    if summary:
        sentence = first_non_empty_sentence(summary).strip("：: -")
        if sentence:
            return sentence[:36]
    keywords = [str(item).strip() for item in ensure_list(analysis.get("keywords")) if str(item).strip()]
    if keywords:
        return " / ".join(keywords[:3])[:36]
    return ""


def derive_title(title: str, source_text: str, source_url: str, analysis: dict | None = None, source_name: str = "") -> str:
    clean_title = title.strip()
    if clean_title:
        return clean_title[:80]
    generated = generated_title_from_analysis(analysis)
    if generated:
        return generated
    if source_url:
        parsed = urllib.parse.urlparse(source_url)
        host = parsed.netloc.replace("www.", "")
        if parsed.path and parsed.path != "/":
            tail = parsed.path.strip("/").split("/")[-1]
            if tail:
                return f"{host} / {tail[:36]}"
        if host:
            return host
    if source_name:
        stem = Path(source_name).stem.replace("_", " ").replace("-", " ").strip()
        if stem:
            return stem[:36]
    sentence = first_non_empty_sentence(source_text)
    return sentence[:36] or f"文档-{uuid4().hex[:6]}"


def resolve_input_source(payload: dict, provider: str = "mock", model: str = "", api_key: str = "") -> tuple[str, str, str, dict]:
    input_mode = str(payload.get("inputMode", "text")).strip().lower()
    text_content = str(payload.get("textContent", "")).strip()
    source_url = str(payload.get("sourceUrl", "")).strip()
    uploaded_file = payload.get("uploadedFile") if isinstance(payload.get("uploadedFile"), dict) else None
    source_meta: dict[str, str] = {}

    if input_mode == "url":
        if not source_url:
            raise ValueError("Please enter a public document URL.")
        source_text = fetch_public_text(source_url)
    elif input_mode in {"document", "audio"}:
        if not uploaded_file:
            raise ValueError("Please choose a file to upload first.")
        extension = uploaded_file_extension(uploaded_file)
        filename = str(uploaded_file.get("filename", "")).strip()
        source_meta = {
            "fileName": filename,
            "fileType": str(uploaded_file.get("content_type", "")).strip(),
        }
        if input_mode == "document":
            if extension and extension not in SUPPORTED_DOCUMENT_EXTENSIONS:
                raise ValueError("Supported document types: txt, md, csv, json, html, pdf, docx.")
            source_text = extract_uploaded_document_text(uploaded_file)
        else:
            if extension and extension not in SUPPORTED_AUDIO_EXTENSIONS:
                raise ValueError("Supported audio types: mp3, wav, m4a, ogg, webm, mp4, flac, aac.")
            source_text, transcription_meta = transcribe_audio_file(
                provider,
                model or DEFAULT_MODELS.get(provider, ""),
                api_key,
                uploaded_file,
            )
            source_meta.update(transcription_meta)
    else:
        if not text_content:
            raise ValueError("Please enter text content to analyze.")
        source_text = text_content

    if len(source_text) < 20:
        raise ValueError("The input is too short. Please provide a fuller document or transcript.")
    return input_mode, source_text, source_url, source_meta

def public_document(doc: dict) -> dict:
    return {
        "id": doc["id"],
        "title": doc["title"],
        "summary": doc.get("summary", ""),
        "tags": doc.get("tags", []),
        "keywords": doc.get("keywords", []),
        "template": doc.get("template", "general"),
        "charCount": doc.get("char_count", 0),
        "createdAt": doc.get("created_at", ""),
        "sourceUrl": doc.get("source_url", ""),
        "sourceFileName": doc.get("source_file_name", ""),
        "inputMode": doc.get("input_mode", "text"),
        "preview": doc.get("preview", ""),
        "analysisProvider": doc.get("analysis_provider", "mock"),
        "actionItemCount": len(doc.get("structured_action_items", []) or []),
    }


def library_documents() -> list[dict]:
    with LIBRARY_LOCK:
        docs = list(KNOWLEDGE_LIBRARY.get("documents", []))
    docs.sort(key=lambda item: item.get("created_at", ""), reverse=True)
    return docs


def library_public_documents() -> list[dict]:
    return [public_document(doc) for doc in library_documents()]


def agent_sessions() -> list[dict]:
    with SESSION_LOCK:
        sessions = list(AGENT_SESSIONS.get("sessions", []))
    sessions.sort(key=lambda item: item.get("created_at", ""), reverse=True)
    return sessions


def append_agent_session(session: dict, limit: int = 50) -> None:
    with SESSION_LOCK:
        sessions = AGENT_SESSIONS.setdefault("sessions", [])
        sessions.append(session)
        AGENT_SESSIONS["sessions"] = sessions[-limit:]
        save_agent_sessions()


def clear_agent_sessions() -> None:
    with SESSION_LOCK:
        AGENT_SESSIONS["sessions"] = []
        save_agent_sessions()


def find_agent_session(session_id: str) -> dict | None:
    for session in agent_sessions():
        if str(session.get("id", "")).strip() == session_id:
            return session
    return None


def add_document_to_library(doc: dict) -> None:
    with LIBRARY_LOCK:
        KNOWLEDGE_LIBRARY.setdefault("documents", []).append(doc)
        save_library()
    index_document_in_vector_store(doc)


def delete_document_from_library(doc_id: str) -> bool:
    with LIBRARY_LOCK:
        documents = KNOWLEDGE_LIBRARY.setdefault("documents", [])
        original_len = len(documents)
        removed = [doc for doc in documents if doc.get("id") == doc_id]
        KNOWLEDGE_LIBRARY["documents"] = [doc for doc in documents if doc.get("id") != doc_id]
        changed = len(KNOWLEDGE_LIBRARY["documents"]) != original_len
        if changed:
            save_library()
    if changed:
        for doc in removed:
            delete_document_from_vector_store(doc)
    return changed


def clear_library() -> None:
    with LIBRARY_LOCK:
        KNOWLEDGE_LIBRARY["documents"] = []
        save_library()
    reset_vector_store()


def find_documents_by_ids(selected_ids: list[str]) -> list[dict]:
    docs = library_documents()
    if not selected_ids:
        return docs
    selected = set(selected_ids)
    return [doc for doc in docs if doc.get("id") in selected]


def document_structured_action_items(doc: dict) -> list[dict]:
    stored = doc.get("structured_action_items")
    if isinstance(stored, list) and stored:
        return ensure_structured_action_items(stored, doc.get("content", ""))
    return ensure_structured_action_items([], doc.get("content", ""))


def library_action_export_rows(documents: list[dict]) -> list[list[str]]:
    rows = [[
        "document_id",
        "source_title",
        "template",
        "provider",
        "created_at",
        "owner",
        "task",
        "deadline",
        "raw_text",
        "tags",
        "source_url",
    ]]
    for doc in documents:
        tags = "、".join(doc.get("tags", []) or [])
        for item in document_structured_action_items(doc):
            rows.append([
                str(doc.get("id", "")),
                str(doc.get("title", "")),
                str(doc.get("template", "")),
                str(doc.get("analysis_provider", "")),
                str(doc.get("created_at", "")),
                str(item.get("owner", "")),
                str(item.get("task", "")),
                str(item.get("deadline", "")),
                str(item.get("raw_text", "")),
                tags,
                str(doc.get("source_url", "")),
            ])
    return rows


def tokenize_text(text: str) -> list[str]:
    tokens: list[str] = []
    chinese_chunks = re.findall(r"[\u4e00-\u9fff]{2,}", text)
    for chunk in chinese_chunks:
        if len(chunk) <= 6:
            tokens.append(chunk)
        else:
            tokens.extend(chunk[i:i + 2] for i in range(len(chunk) - 1))
            tokens.extend(chunk[i:i + 3] for i in range(len(chunk) - 2))
    english_words = [
        word.lower()
        for word in re.findall(r"[A-Za-z][A-Za-z\-]{2,20}", text)
        if word.lower() not in STOPWORDS
    ]
    tokens.extend(english_words)
    return [token for token in tokens if token and token not in STOPWORDS]


def embed_text(text: str, dimension: int = EMBED_DIMENSION) -> list[float]:
    vector = np.zeros(dimension, dtype=np.float32)
    tokens = tokenize_text(text)
    if not tokens:
        return vector.tolist()
    counts = Counter(tokens)
    for token, count in counts.items():
        digest = hashlib.sha256(token.encode("utf-8")).digest()
        index = int.from_bytes(digest[:4], "big") % dimension
        sign = 1.0 if digest[4] % 2 == 0 else -1.0
        vector[index] += sign * float(count)
    norm = float(np.linalg.norm(vector))
    if norm > 0:
        vector /= norm
    return vector.tolist()


def chunk_point_id(doc_id: str, chunk_index: int) -> int:
    digest = hashlib.sha1(f"{doc_id}:{chunk_index}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") & 0x7FFFFFFFFFFFFFFF


def split_into_chunks(text: str, max_chars: int = 340) -> list[str]:
    paragraphs = [item.strip() for item in re.split(r"\n{2,}", text) if item.strip()]
    if not paragraphs:
        paragraphs = sentence_split(text)

    chunks: list[str] = []
    current = ""

    def flush_current() -> None:
        nonlocal current
        cleaned = current.strip()
        if cleaned:
            chunks.append(cleaned)
        current = ""

    for paragraph in paragraphs:
        pieces = [paragraph]
        if len(paragraph) > max_chars:
            pieces = sentence_split(paragraph) or [paragraph]
        for piece in pieces:
            piece = piece.strip()
            if not piece:
                continue
            if len(piece) > max_chars:
                start = 0
                while start < len(piece):
                    part = piece[start:start + max_chars]
                    if current:
                        flush_current()
                    chunks.append(part)
                    start += max_chars - 40
                continue
            if len(current) + len(piece) + 1 <= max_chars:
                current = f"{current}\n{piece}".strip()
            else:
                flush_current()
                current = piece
    flush_current()
    return chunks[:24]


def build_document_chunk_points(doc: dict) -> list[PointStruct]:
    title = doc.get("title", "")
    summary = doc.get("summary", "")
    tags = doc.get("tags", []) or []
    text_chunks = split_into_chunks(doc.get("content", ""))
    points: list[PointStruct] = []
    for index, chunk in enumerate(text_chunks):
        enriched_text = f"标题：{title}\n摘要：{summary}\n标签：{'、'.join(tags)}\n正文片段：{chunk}".strip()
        payload = {
            "document_id": doc.get("id", ""),
            "title": title,
            "summary": summary,
            "tags": tags,
            "template": doc.get("template", "general"),
            "analysis_provider": doc.get("analysis_provider", "mock"),
            "created_at": doc.get("created_at", ""),
            "source_url": doc.get("source_url", ""),
            "chunk_index": index,
            "chunk_text": chunk,
        }
        points.append(
            PointStruct(
                id=chunk_point_id(str(doc.get("id", "")), index),
                vector=embed_text(enriched_text),
                payload=payload,
            )
        )
    return points


def index_document_in_vector_store(doc: dict) -> None:
    ensure_qdrant_collection()
    points = build_document_chunk_points(doc)
    if not points:
        return
    get_qdrant_client().upsert(collection_name=QDRANT_COLLECTION, points=points)


def delete_document_from_vector_store(doc: dict) -> None:
    points = build_document_chunk_points(doc)
    if not points:
        return
    point_ids = [point.id for point in points]
    get_qdrant_client().delete(
        collection_name=QDRANT_COLLECTION,
        points_selector=PointIdsList(points=point_ids),
    )


def reset_vector_store() -> None:
    ensure_qdrant_collection()
    client = get_qdrant_client()
    if client.collection_exists(QDRANT_COLLECTION):
        client.delete_collection(QDRANT_COLLECTION)
    client.create_collection(
        collection_name=QDRANT_COLLECTION,
        vectors_config=VectorParams(size=EMBED_DIMENSION, distance=Distance.COSINE),
    )


def sync_library_to_vector_store() -> None:
    ensure_qdrant_collection()
    reset_vector_store()
    for doc in library_documents():
        index_document_in_vector_store(doc)


def score_chunk(question: str, question_tokens: Counter, chunk_text: str) -> int:
    chunk_tokens = Counter(tokenize_text(chunk_text))
    overlap = sum(min(count, chunk_tokens[token]) for token, count in question_tokens.items())
    phrase_hits = sum(
        1
        for phrase in re.findall(r"[\u4e00-\u9fff]{2,8}|[A-Za-z][A-Za-z\-]{3,20}", question)
        if phrase and phrase.lower() in chunk_text.lower()
    )
    return overlap * 3 + phrase_hits * 5


def select_relevant_contexts_locally(question: str, documents: list[dict], limit: int = 6) -> list[dict]:
    question_tokens = Counter(tokenize_text(question))
    scored_chunks: list[dict] = []
    for doc in documents:
        for index, chunk in enumerate(split_into_chunks(doc.get("content", ""))):
            score = score_chunk(question, question_tokens, chunk)
            if score <= 0:
                continue
            scored_chunks.append(
                {
                    "document_id": doc["id"],
                    "title": doc["title"],
                    "snippet": chunk[:260],
                    "score": score,
                    "index": index,
                    "tags": doc.get("tags", []),
                }
            )
    if not scored_chunks:
        return [
            {
                "document_id": doc["id"],
                "title": doc["title"],
                "snippet": (split_into_chunks(doc.get("content", "")) or [doc.get("summary", "")])[0][:260],
                "score": 1,
                "index": 0,
                "tags": doc.get("tags", []),
            }
            for doc in documents[:limit]
            if doc.get("content") or doc.get("summary")
        ]
    scored_chunks.sort(key=lambda item: (item["score"], -item["index"]), reverse=True)
    return scored_chunks[:limit]


def select_relevant_contexts(question: str, documents: list[dict], limit: int = 6) -> list[dict]:
    if not documents:
        return []
    try:
        ensure_qdrant_collection()
        selected_ids = [str(doc.get("id", "")) for doc in documents if doc.get("id")]
        query_filter = None
        if selected_ids:
            query_filter = Filter(
                must=[FieldCondition(key="document_id", match=MatchAny(any=selected_ids))]
            )
        response = get_qdrant_client().query_points(
            collection_name=QDRANT_COLLECTION,
            query=embed_text(question),
            query_filter=query_filter,
            limit=max(limit, 8),
        )
        points = response.points if hasattr(response, "points") else []
        if not points:
            return select_relevant_contexts_locally(question, documents, limit=limit)
        contexts: list[dict] = []
        for point in points[:limit]:
            payload = point.payload or {}
            contexts.append(
                {
                    "document_id": payload.get("document_id", ""),
                    "title": payload.get("title", ""),
                    "snippet": payload.get("chunk_text", ""),
                    "score": float(getattr(point, "score", 0.0) or 0.0),
                    "index": int(payload.get("chunk_index", 0) or 0),
                    "tags": payload.get("tags", []) or [],
                }
            )
        return contexts
    except Exception:
        return select_relevant_contexts_locally(question, documents, limit=limit)


def build_local_answer(question: str, contexts: list[dict]) -> dict:
    if not contexts:
        return {
            "answer": "知识库里还没有足够内容来回答这个问题，请先加入文档。",
            "confidence": 0.15,
            "citations": [],
            "related_tags": [],
            "matched_documents": [],
        }

    citations = [
        {
            "document_id": context["document_id"],
            "title": context["title"],
            "snippet": context["snippet"],
        }
        for context in contexts[:4]
    ]
    related_tags = list(dict.fromkeys(tag for ctx in contexts for tag in ctx.get("tags", [])))[:6]
    snippets = [f"{index}. {ctx['snippet']}" for index, ctx in enumerate(contexts[:3], start=1)]
    answer = (
        f"根据已选文档，和“{question}”最相关的信息主要是：\n"
        + "\n".join(snippets)
        + "\n\n如果你希望得到更完整的归纳答案，可以切换到 OpenAI 或 Gemini 问答模式。"
    )
    return {
        "answer": answer,
        "confidence": round(min(0.45 + len(citations) * 0.1, 0.82), 2),
        "citations": citations,
        "related_tags": related_tags,
        "matched_documents": [citation["title"] for citation in citations],
    }


def build_qa_prompt() -> str:
    return (
        "你是飞书知识库问答助手。"
        "你只能根据提供的文档上下文回答问题，不能编造不存在的信息。"
        "请严格输出 JSON 对象，不要输出额外说明。"
        "JSON 字段必须包含：answer, confidence, citations, related_tags。"
        "其中 citations 是数组，每一项包含 document_id, title, snippet。"
        "如果文档信息不足，请在 answer 中明确说明“依据不足”。"
        "confidence 为 0 到 1 之间的小数。"
    )


def call_provider_json(provider: str, model: str, api_key: str, system_prompt: str, user_text: str) -> str:
    if provider == "openai":
        payload = {
            "model": model,
            "temperature": 0.3,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_text},
            ],
        }
        response = post_json(
            "https://api.openai.com/v1/chat/completions",
            payload,
            {"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
        )
        return response["choices"][0]["message"]["content"]
    if provider == "gemini":
        clean_model = model.replace("models/", "")
        endpoint = (
            "https://generativelanguage.googleapis.com/v1beta/models/"
            f"{urllib.parse.quote(clean_model)}:generateContent?key={urllib.parse.quote(api_key)}"
        )
        payload = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_text}]}],
            "generationConfig": {"temperature": 0.3, "responseMimeType": "application/json"},
        }
        response = post_json(endpoint, payload, {"Content-Type": "application/json"})
        return response["candidates"][0]["content"]["parts"][0]["text"]
    raise ValueError("暂不支持该模型提供商。")


def build_qa_user_prompt(question: str, contexts: list[dict]) -> str:
    context_lines = []
    for index, context in enumerate(contexts, start=1):
        context_lines.append(
            f"[片段{index}] 文档ID={context['document_id']} 标题={context['title']}\n{context['snippet']}"
        )
    return (
        f"问题：{question}\n\n"
        f"可用上下文如下：\n{'\n\n'.join(context_lines)}\n\n"
        "请只依据这些片段回答，并输出 JSON。"
    )


def answer_question(provider: str, model: str, api_key: str, question: str, documents: list[dict]) -> tuple[dict, str]:
    contexts = select_relevant_contexts(question, documents)
    if provider == "mock" or not api_key:
        return build_local_answer(question, contexts), "mock"

    raw_response = call_provider_json(provider, model, api_key, build_qa_prompt(), build_qa_user_prompt(question, contexts))
    parsed = extract_json_from_text(raw_response)
    if not parsed:
        return build_local_answer(question, contexts), "mock"

    citations = []
    for item in parsed.get("citations", []) if isinstance(parsed.get("citations"), list) else []:
        if not isinstance(item, dict):
            continue
        citations.append(
            {
                "document_id": str(item.get("document_id", "")).strip(),
                "title": str(item.get("title", "")).strip(),
                "snippet": str(item.get("snippet", "")).strip(),
            }
        )
    result = {
        "answer": str(parsed.get("answer", "")).strip(),
        "confidence": max(0.0, min(1.0, float(parsed.get("confidence", 0.55) or 0.55))),
        "citations": citations[:4],
        "related_tags": ensure_list(parsed.get("related_tags")),
    }
    if not result["answer"]:
        return build_local_answer(question, contexts), "mock"
    if not result["related_tags"]:
        result["related_tags"] = list(dict.fromkeys(tag for ctx in contexts for tag in ctx.get("tags", [])))[:6]
    result["matched_documents"] = [item["title"] for item in result["citations"] if item.get("title")]
    return result, provider


def build_document_record(
    title: str,
    input_mode: str,
    source_url: str,
    source_text: str,
    source_meta: dict | None,
    template_key: str,
    provider: str,
    model: str,
    api_key: str,
    analysis_override: dict | None = None,
) -> tuple[dict, str]:
    analysis_provider = provider if provider == "mock" or api_key else "mock"
    analysis = normalize_result(analysis_override, source_text, template_key) if isinstance(analysis_override, dict) else analyze_content(
        analysis_provider,
        model,
        template_key,
        source_text,
        api_key if analysis_provider != "mock" else "",
    )
    document = {
        "id": uuid4().hex,
        "title": derive_title(title, source_text, source_url, analysis, str((source_meta or {}).get("fileName", ""))),
        "input_mode": input_mode,
        "source_url": source_url,
        "source_file_name": str((source_meta or {}).get("fileName", "")).strip(),
        "source_file_type": str((source_meta or {}).get("fileType", "")).strip(),
        "template": template_key,
        "created_at": utc_now_iso(),
        "char_count": len(source_text),
        "content": source_text,
        "preview": source_text[:220],
        "summary": analysis["summary"],
        "keywords": analysis["keywords"],
        "action_items": analysis["action_items"],
        "structured_action_items": analysis.get("structured_action_items", []),
        "tags": analysis["tags"],
        "analysis_provider": analysis_provider,
        "transcription_provider": str((source_meta or {}).get("transcriptionProvider", "")).strip(),
        "transcription_model": str((source_meta or {}).get("transcriptionModel", "")).strip(),
    }
    return document, analysis_provider


def build_feishu_payload(title: str, analysis: dict) -> dict:
    lines = [
        f"摘要：{analysis['summary']}",
        f"关键词：{'、'.join(analysis['keywords'])}",
        "行动项：",
        *[f"- {item}" for item in analysis["action_items"]],
        "复习问题：",
        *[f"- {item}" for item in analysis["review_questions"]],
        "后续建议：",
        *[f"- {item}" for item in analysis["follow_ups"]],
        f"标签：{'、'.join(analysis['tags'])}",
    ]
    return {
        "msg_type": "post",
        "content": {
            "post": {
                "zh_cn": {
                    "title": title,
                    "content": [[{"tag": "text", "text": line}] for line in lines if line.strip()],
                }
            }
        },
    }


TOOL_NAMES = {
    "summarize_content",
    "save_document_to_library",
    "ask_knowledge_base",
    "export_selected_action_items",
    "push_to_feishu",
    "run_agent_workflow",
}
EXECUTABLE_TOOL_NAMES = tuple(
    tool_name for tool_name in TOOL_NAMES if tool_name != "run_agent_workflow"
)


def build_tool_schema_registry() -> dict[str, dict]:
    return {
        "summarize_content": {
            "description": "总结当前输入内容，输出摘要、关键词、行动项和结构化行动项。",
            "parameters": {
                "type": "object",
                "properties": {
                    "title": {"type": "string", "description": "可选，当前内容的标题。"},
                },
                "required": [],
                "additionalProperties": False,
            },
        },
        "save_document_to_library": {
            "description": "把当前输入内容分析后存入知识库。",
            "parameters": {
                "type": "object",
                "properties": {
                    "title": {"type": "string", "description": "可选，保存到知识库时使用的文档标题。"},
                },
                "required": [],
                "additionalProperties": False,
            },
        },
        "ask_knowledge_base": {
            "description": "基于知识库里当前勾选的文档回答问题。",
            "parameters": {
                "type": "object",
                "properties": {
                    "question": {"type": "string", "description": "要回答的问题。"},
                },
                "required": ["question"],
                "additionalProperties": False,
            },
        },
        "export_selected_action_items": {
            "description": "导出当前勾选文档的结构化行动项 CSV 数据。",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
                "additionalProperties": False,
            },
        },
        "push_to_feishu": {
            "description": "把当前分析结果推送到飞书机器人。",
            "parameters": {
                "type": "object",
                "properties": {
                    "title": {"type": "string", "description": "可选，飞书消息标题。"},
                },
                "required": [],
                "additionalProperties": False,
            },
        },
        "run_agent_workflow": {
            "description": "当用户一句话里包含多个动作时，按顺序执行一个 2 到 4 步的工具链。",
            "parameters": {
                "type": "object",
                "properties": {
                    "summary": {"type": "string", "description": "可选，对这条工作流的简短中文说明。"},
                    "steps": {
                        "type": "array",
                        "minItems": 2,
                        "maxItems": 4,
                        "items": {
                            "type": "object",
                            "properties": {
                                "tool": {"type": "string", "enum": list(EXECUTABLE_TOOL_NAMES)},
                                "args": {
                                    "type": "object",
                                    "properties": {
                                        "question": {"type": "string"},
                                        "title": {"type": "string"},
                                    },
                                    "additionalProperties": False,
                                },
                            },
                            "required": ["tool"],
                            "additionalProperties": False,
                        },
                    },
                },
                "required": ["steps"],
                "additionalProperties": False,
            },
        },
    }


def build_tool_catalog() -> list[dict]:
    registry = build_tool_schema_registry()
    return [{"name": name, "description": schema["description"], "parameters": schema["parameters"]} for name, schema in registry.items()]


def build_openai_tool_schemas() -> list[dict]:
    registry = build_tool_schema_registry()
    return [
        {
            "type": "function",
            "function": {
                "name": name,
                "description": schema["description"],
                "parameters": schema["parameters"],
            },
        }
        for name, schema in registry.items()
    ]


def build_openai_executable_tool_schemas() -> list[dict]:
    registry = build_tool_schema_registry()
    return [
        {
            "type": "function",
            "function": {
                "name": name,
                "description": registry[name]["description"],
                "parameters": registry[name]["parameters"],
            },
        }
        for name in EXECUTABLE_TOOL_NAMES
    ]


def latest_analysis_payload(payload: dict) -> dict:
    for field in ("latestAnalysis", "analysis"):
        candidate = payload.get(field)
        if isinstance(candidate, dict):
            return candidate
    return {}


def has_current_input(payload: dict) -> bool:
    return bool(
        str(payload.get("textContent", "")).strip()
        or str(payload.get("sourceUrl", "")).strip()
        or (isinstance(payload.get("uploadedFile"), dict) and payload.get("uploadedFile", {}).get("data"))
    )


def build_router_context(payload: dict, command: str) -> dict:
    selected_ids = [str(item).strip() for item in (payload.get("selectedDocumentIds") or []) if str(item).strip()]
    latest_analysis = latest_analysis_payload(payload)
    selected_documents = find_documents_by_ids(selected_ids) if selected_ids else []
    return {
        "command": command,
        "hasCurrentInput": has_current_input(payload),
        "hasLatestAnalysis": bool(latest_analysis),
        "selectedDocumentCount": len(selected_ids),
        "selectedDocumentTitles": [doc.get("title", "") for doc in selected_documents[:6]],
        "libraryCount": len(library_documents()),
        "availableTools": build_tool_catalog(),
    }


def normalize_tool_args(tool: str, args: dict, command: str) -> dict:
    clean_args = args if isinstance(args, dict) else {}
    if tool == "run_agent_workflow":
        return {
            "summary": str(clean_args.get("summary", "")).strip(),
            "steps": normalize_workflow_steps(clean_args.get("steps"), command),
        }
    if tool == "ask_knowledge_base":
        question = str(clean_args.get("question", "")).strip() or command
        return {"question": question}
    if tool in {"summarize_content", "save_document_to_library", "push_to_feishu"}:
        title = str(clean_args.get("title", "")).strip()
        return {"title": title} if title else {}
    return {}


TOOL_KEYWORDS = {
    "summarize_content": ("总结", "整理", "摘要", "纪要", "提炼", "概括", "summarize", "summary"),
    "save_document_to_library": (
        "加入知识库", "保存到知识库", "入知识库", "存入知识库", "保存文档", "加入文档库",
        "save to library", "save document", "add to library",
    ),
    "ask_knowledge_base": ("回答", "问答", "提问", "问", "哪些", "什么", "如何", "为什么", "根据", "基于", "answer", "ask"),
    "export_selected_action_items": ("导出", "csv", "行动项", "表格", "export", "action items"),
    "push_to_feishu": ("推送", "发送到飞书", "发到飞书", "发到群", "同步到飞书", "飞书", "push", "feishu"),
}


def extract_question_from_command(command: str) -> str:
    for marker in ("回答：", "回答:", "问题：", "问题:", "问答：", "问答:"):
        if marker in command:
            question = command.split(marker, 1)[1].strip()
            if question:
                return question
    for punctuation in ("？", "?"):
        if punctuation in command:
            candidate = command.split(punctuation, 1)[0].strip()
            if candidate:
                return f"{candidate}{punctuation}"
    return command.strip()


def ordered_tools_from_command(command: str) -> list[str]:
    command_lower = command.lower()
    positions: list[tuple[int, str]] = []
    for tool, keywords in TOOL_KEYWORDS.items():
        hits = []
        for keyword in keywords:
            search_in = command_lower if keyword.isascii() else command
            target = keyword.lower() if keyword.isascii() else keyword
            index = search_in.find(target)
            if index >= 0:
                hits.append(index)
        if hits:
            positions.append((min(hits), tool))
    ordered: list[str] = []
    seen: set[str] = set()
    for _, tool in sorted(positions, key=lambda item: item[0]):
        if tool not in seen:
            seen.add(tool)
            ordered.append(tool)
    return ordered


def normalize_workflow_steps(steps, command: str) -> list[dict]:
    normalized: list[dict] = []
    for step in steps if isinstance(steps, list) else []:
        if not isinstance(step, dict):
            continue
        tool = str(step.get("tool", "")).strip()
        if tool not in EXECUTABLE_TOOL_NAMES:
            continue
        args = normalize_tool_args(tool, step.get("args", {}), extract_question_from_command(command))
        normalized.append({"tool": tool, "args": args})
    return normalized[:4]


def heuristic_workflow_route(command: str) -> dict | None:
    ordered_tools = ordered_tools_from_command(command)
    if len(ordered_tools) < 2:
        return None
    steps = []
    question = extract_question_from_command(command)
    for tool in ordered_tools[:4]:
        args = {"question": question} if tool == "ask_knowledge_base" else {}
        steps.append({"tool": tool, "args": args})
    return {
        "tool": "run_agent_workflow",
        "args": {
            "summary": "基于一句话指令生成的多步工具链。",
            "steps": steps,
        },
        "reason": "检测到多个动作意图，已切换为多步工作流。",
        "source": "heuristic_workflow",
    }


def route_with_openai_function_call(model: str, api_key: str, payload: dict, command: str) -> dict:
    response = post_json(
        "https://api.openai.com/v1/chat/completions",
        {
            "model": model,
            "temperature": 0,
            "messages": [
                {"role": "system", "content": build_openai_tool_router_prompt()},
                {"role": "user", "content": json.dumps(build_router_context(payload, command), ensure_ascii=False)},
            ],
            "tools": build_openai_tool_schemas(),
            "tool_choice": "required",
        },
        {"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
    )
    message = response.get("choices", [{}])[0].get("message", {})
    tool_calls = message.get("tool_calls") or []
    if not tool_calls:
        raise ValueError("OpenAI 未返回可执行的工具调用。")
    function_call = tool_calls[0].get("function", {})
    tool = str(function_call.get("name", "")).strip()
    if tool not in TOOL_NAMES:
        raise ValueError("OpenAI 返回了未注册的工具。")
    raw_arguments = function_call.get("arguments", "{}")
    try:
        parsed_args = json.loads(raw_arguments) if raw_arguments else {}
    except json.JSONDecodeError:
        parsed_args = {}
    normalized_args = normalize_tool_args(tool, parsed_args, command)
    if tool == "run_agent_workflow" and len(normalized_args.get("steps", [])) < 2:
        raise ValueError("OpenAI 返回的工作流步骤不足。")
    return {
        "tool": tool,
        "args": normalized_args,
        "reason": "OpenAI function calling 已完成工具选择。",
        "source": "openai_function_call",
    }


def route_with_json_prompt(provider: str, model: str, api_key: str, payload: dict, command: str) -> dict:
    raw_response = call_provider_json(
        provider,
        model,
        api_key,
        build_router_prompt(),
        json.dumps(build_router_context(payload, command), ensure_ascii=False),
    )
    parsed = extract_json_from_text(raw_response) or {}
    tool = str(parsed.get("tool", "")).strip()
    if tool not in TOOL_NAMES:
        return heuristic_route_command(command)
    normalized_args = normalize_tool_args(tool, parsed.get("args", {}), command)
    if tool == "run_agent_workflow" and len(normalized_args.get("steps", [])) < 2:
        return heuristic_route_command(command)
    return {
        "tool": tool,
        "args": normalized_args,
        "reason": str(parsed.get("reason", "")).strip() or "模型已完成工具路由。",
        "source": provider,
    }


def build_openai_tool_router_prompt() -> str:
    return (
        "你是一个 AI 工作流工具路由器。"
        "请严格从已注册工具中选择一个最合适的函数调用，不要输出自然语言答案。"
        "如果用户一句话里明确要求了两个或更多连续动作，请选择 run_agent_workflow，并在 steps 里给出顺序。"
        "如果用户想总结当前内容，选择 summarize_content。"
        "如果用户想把当前内容加入知识库，选择 save_document_to_library。"
        "如果用户在问知识库问题，选择 ask_knowledge_base，并填写 question。"
        "如果用户要导出当前勾选文档的行动项 CSV，选择 export_selected_action_items。"
        "如果用户要把分析结果推送到飞书，选择 push_to_feishu。"
    )


def build_openai_agent_loop_prompt() -> str:
    return (
        "你是一个 AI Agent 执行器。"
        "你需要根据用户指令自主决定是否调用工具，并且可以连续调用多个工具来完成任务。"
        "每一轮优先考虑下一步最有帮助的一个工具。"
        "如果任务已经完成，就不要再调用工具。"
        "不要臆造外部结果；你只能依据用户输入、已选文档、已有分析结果和工具返回结果继续决策。"
        "当用户要总结内容时，调用 summarize_content。"
        "当用户要保存到知识库时，调用 save_document_to_library。"
        "当用户要回答知识库问题时，调用 ask_knowledge_base，并填写 question。"
        "当用户要导出行动项 CSV 时，调用 export_selected_action_items。"
        "当用户要推送到飞书时，调用 push_to_feishu。"
    )


def build_router_prompt() -> str:
    return (
        "你是一个 AI 工作流函数路由器。"
        "你的任务是根据用户的一句话意图，从给定工具中选择最合适的一个，或在需要时输出多步工作流。"
        "请严格输出 JSON，不要输出额外说明。"
        "JSON 格式必须是："
        '{"tool":"工具名","args":{"question":"可选","title":"可选"},"reason":"简短中文理由"}。'
        "可选工具有：summarize_content, save_document_to_library, ask_knowledge_base, "
        "export_selected_action_items, push_to_feishu, run_agent_workflow。"
        "如果用户一句话里包含两个或更多连续动作，请输出 run_agent_workflow，并在 args.steps 里给出顺序。"
        "如果用户是在提问知识库内容，就选 ask_knowledge_base，并把原问题放入 args.question。"
        "如果用户提到加入知识库、保存文档、入库，就选 save_document_to_library。"
        "如果用户提到导出、CSV、行动项，就选 export_selected_action_items。"
        "如果用户提到推送、飞书、发送到群，就选 push_to_feishu。"
        "其他默认选 summarize_content。"
    )


def heuristic_route_command(command: str) -> dict:
    workflow_route = heuristic_workflow_route(command)
    if workflow_route:
        return workflow_route
    command_lower = command.lower()
    if ("导出" in command or "csv" in command_lower) and ("行动项" in command or "action" in command_lower):
        tool = "export_selected_action_items"
    elif any(keyword in command for keyword in ("推送", "发送到飞书", "发到飞书", "发到群", "同步到飞书")):
        tool = "push_to_feishu"
    elif any(keyword in command for keyword in ("加入知识库", "保存到知识库", "入知识库", "存入知识库", "保存文档")):
        tool = "save_document_to_library"
    elif any(keyword in command for keyword in ("问题", "问", "哪些", "什么", "如何", "为什么", "根据", "基于")):
        tool = "ask_knowledge_base"
    else:
        tool = "summarize_content"
    return {
        "tool": tool,
        "args": {"question": command} if tool == "ask_knowledge_base" else {},
        "reason": "基于关键词的本地路由结果。",
        "source": "heuristic",
    }


def route_agent_command(payload: dict) -> dict:
    command = str(payload.get("command", "")).strip()
    if not command:
        raise ValueError("请输入一条要执行的指令。")

    provider = str(payload.get("provider", "mock")).strip().lower()
    model = str(payload.get("model", DEFAULT_MODELS.get(provider, "local-preview"))).strip()
    api_key = resolve_api_key(provider, payload.get("apiKey"))

    if provider == "mock" or not api_key:
        return heuristic_route_command(command)

    if provider == "openai":
        try:
            return route_with_openai_function_call(model, api_key, payload, command)
        except ValueError:
            return route_with_json_prompt(provider, model, api_key, payload, command)
    return route_with_json_prompt(provider, model, api_key, payload, command)


def api_error_response(error: Exception) -> JSONResponse:
    if isinstance(error, ValueError):
        return JSONResponse(status_code=HTTPStatus.BAD_REQUEST, content={"error": str(error)})
    if isinstance(error, RuntimeError):
        return JSONResponse(status_code=HTTPStatus.BAD_GATEWAY, content={"error": str(error)})
    return JSONResponse(status_code=HTTPStatus.INTERNAL_SERVER_ERROR, content={"error": f"服务异常: {error}"})


def config_payload() -> dict:
    return {
        "default_models": DEFAULT_MODELS,
        "templates": TEMPLATES,
        "providers": {
            "openai": {"configured": bool(resolve_api_key("openai", None))},
            "gemini": {"configured": bool(resolve_api_key("gemini", None))},
            "mock": {"configured": True},
        },
        "agentRouting": {
            "openai": "function_calling_agent_loop",
            "gemini": "json_prompt_workflow",
            "mock": "heuristic_workflow",
        },
        "agentTools": build_tool_catalog(),
        "agentSessionCount": len(agent_sessions()),
        "libraryCount": len(library_documents()),
    }


def perform_analyze_request(payload: dict) -> dict:
    provider = str(payload.get("provider", "mock")).strip().lower()
    model = str(payload.get("model", DEFAULT_MODELS.get(provider, "local-preview"))).strip()
    template_key = str(payload.get("template", "general")).strip().lower()
    api_key = resolve_api_key(provider, payload.get("apiKey"))

    if template_key not in TEMPLATES:
        raise ValueError("无效的模板类型。")
    if provider not in DEFAULT_MODELS:
        raise ValueError("无效的模型提供商。")
    if provider != "mock" and not api_key:
        raise ValueError("请提供对应模型的 API Key，或先使用本地演示模式。")

    input_mode, source_text, source_url, source_meta = resolve_input_source(payload, provider, model, api_key)
    analysis = analyze_content(provider, model, template_key, source_text, api_key)
    return {
        "analysis": analysis,
        "meta": {
            "provider": provider,
            "model": model,
            "template": template_key,
            "inputMode": input_mode,
            "sourceUrl": source_url,
            "sourceChars": len(source_text),
            "sourceFileName": str(source_meta.get("fileName", "")).strip(),
            "sourceFileType": str(source_meta.get("fileType", "")).strip(),
            "transcriptionProvider": str(source_meta.get("transcriptionProvider", "")).strip(),
        },
    }


def perform_push_feishu_request(payload: dict) -> dict:
    webhook_url = str(payload.get("webhookUrl", "")).strip()
    title = str(payload.get("title", "飞书知识助手")).strip() or "飞书知识助手"
    analysis = payload.get("analysis")

    if not webhook_url:
        raise ValueError("请输入飞书机器人 Webhook 地址。")
    if not isinstance(analysis, dict):
        raise ValueError("缺少可推送的分析结果。")

    response = post_json(
        webhook_url,
        build_feishu_payload(title, analysis),
        {"Content-Type": "application/json"},
        timeout=30,
    )
    return {"success": True, "response": response}


def perform_save_document_request(payload: dict) -> dict:
    provider = str(payload.get("provider", "mock")).strip().lower()
    model = str(payload.get("model", DEFAULT_MODELS.get(provider, "local-preview"))).strip()
    template_key = str(payload.get("template", "general")).strip().lower()
    title = str(payload.get("title", "")).strip()
    api_key = resolve_api_key(provider, payload.get("apiKey"))

    if template_key not in TEMPLATES:
        raise ValueError("无效的模板类型。")
    if provider not in DEFAULT_MODELS:
        raise ValueError("无效的模型提供商。")

    input_mode, source_text, source_url, source_meta = resolve_input_source(payload, provider, model, api_key)
    analysis_override = latest_analysis_payload(payload) if payload.get("reuseLatestAnalysis") else None
    document, provider_used = build_document_record(
        title,
        input_mode,
        source_url,
        source_text,
        source_meta,
        template_key,
        provider,
        model,
        api_key,
        analysis_override=analysis_override,
    )
    add_document_to_library(document)
    return {
        "document": public_document(document),
        "meta": {
            "requestedProvider": provider,
            "providerUsed": provider_used,
            "count": len(library_documents()),
        },
    }


def perform_library_ask_request(payload: dict, question_override: str | None = None) -> dict:
    provider = str(payload.get("provider", "mock")).strip().lower()
    model = str(payload.get("model", DEFAULT_MODELS.get(provider, "local-preview"))).strip()
    api_key = resolve_api_key(provider, payload.get("apiKey"))
    question = question_override or str(payload.get("question", "")).strip()
    selected_ids = [str(item) for item in (payload.get("selectedDocumentIds") or [])]

    if provider not in DEFAULT_MODELS:
        raise ValueError("无效的模型提供商。")
    if not question:
        raise ValueError("请输入要提问的问题。")

    documents = find_documents_by_ids(selected_ids)
    if not documents:
        raise ValueError("请先加入至少一篇文档到知识库。")

    result, provider_used = answer_question(provider, model, api_key, question, documents)
    return {
        "result": result,
        "meta": {
            "requestedProvider": provider,
            "providerUsed": provider_used,
            "documentCount": len(documents),
        },
    }


def perform_export_action_items_request(payload: dict, selected_ids_override: list[str] | None = None) -> dict:
    selected_ids = selected_ids_override or [
        str(item).strip() for item in (payload.get("selectedDocumentIds") or []) if str(item).strip()
    ]
    if not selected_ids:
        raise ValueError("请先勾选至少一篇文档。")

    documents = find_documents_by_ids(selected_ids)
    if not documents:
        raise ValueError("未找到已勾选的文档。")

    rows = library_action_export_rows(documents)
    return {
        "rows": rows,
        "meta": {
            "documentCount": len(documents),
            "actionItemCount": max(len(rows) - 1, 0),
        },
    }


def execute_agent_step(tool: str, payload: dict, args: dict | None = None) -> dict:
    step_payload = dict(payload)
    step_args = args if isinstance(args, dict) else {}
    if step_args:
        step_payload.update(step_args)

    if tool == "summarize_content":
        result = perform_analyze_request(step_payload)
        return {"kind": "analysis", "payload": result}
    if tool == "save_document_to_library":
        if isinstance(step_payload.get("latestAnalysis"), dict):
            step_payload["reuseLatestAnalysis"] = True
        result = perform_save_document_request(step_payload)
        return {"kind": "document_saved", "payload": result}
    if tool == "ask_knowledge_base":
        question = str(step_args.get("question", "")).strip()
        result = perform_library_ask_request(step_payload, question_override=question or None)
        return {"kind": "knowledge_answer", "payload": result}
    if tool == "export_selected_action_items":
        result = perform_export_action_items_request(step_payload)
        return {
            "kind": "export_csv",
            "payload": result,
            "filename": f"tool-routed-action-items-{datetime.now().strftime('%Y-%m-%d-%H-%M-%S')}.csv",
        }
    if tool == "push_to_feishu":
        if not isinstance(step_payload.get("analysis"), dict):
            latest_analysis = latest_analysis_payload(step_payload)
            if isinstance(latest_analysis, dict) and latest_analysis:
                step_payload["analysis"] = latest_analysis
            else:
                analyzed = perform_analyze_request(step_payload)
                step_payload["analysis"] = analyzed["analysis"]
                step_payload["latestAnalysis"] = analyzed["analysis"]
        result = perform_push_feishu_request(step_payload)
        return {"kind": "feishu_push", "payload": result}
    raise ValueError("暂不支持该工具。")


def merge_payload_from_step(payload: dict, step_result: dict) -> dict:
    merged = dict(payload)
    kind = step_result.get("kind")
    result_payload = step_result.get("payload", {})
    if kind == "analysis" and isinstance(result_payload, dict):
        analysis = result_payload.get("analysis")
        if isinstance(analysis, dict):
            merged["analysis"] = analysis
            merged["latestAnalysis"] = analysis
    if kind == "document_saved" and isinstance(result_payload, dict):
        document = result_payload.get("document")
        if isinstance(document, dict) and document.get("id"):
            selected_ids = [str(item).strip() for item in (merged.get("selectedDocumentIds") or []) if str(item).strip()]
            if document["id"] not in selected_ids:
                selected_ids.append(document["id"])
            merged["selectedDocumentIds"] = selected_ids
    return merged


def execute_agent_workflow(route: dict, payload: dict) -> dict:
    steps = route.get("args", {}).get("steps", [])
    normalized_steps = normalize_workflow_steps(steps, str(payload.get("command", "")).strip())
    if len(normalized_steps) < 2:
        raise ValueError("多步工作流至少需要两个有效步骤。")

    working_payload = dict(payload)
    executed_steps: list[dict] = []
    final_result: dict | None = None
    for step in normalized_steps:
        result = execute_agent_step(step["tool"], working_payload, step.get("args", {}))
        executed_steps.append(
            {
                "tool": step["tool"],
                "args": step.get("args", {}),
                "kind": result.get("kind"),
                "result_summary": summarize_agent_result_for_session(result),
            }
        )
        final_result = result
        working_payload = merge_payload_from_step(working_payload, result)

    if not final_result:
        raise ValueError("工作流没有产生执行结果。")
    final_result["route"] = route
    final_result["workflow"] = {
        "summary": str(route.get("args", {}).get("summary", "")).strip() or "已完成多步工具链执行。",
        "stepCount": len(executed_steps),
        "executedSteps": executed_steps,
    }
    return final_result


def build_agent_loop_context(payload: dict) -> dict:
    selected_ids = [str(item).strip() for item in (payload.get("selectedDocumentIds") or []) if str(item).strip()]
    selected_documents = find_documents_by_ids(selected_ids) if selected_ids else []
    latest_analysis = latest_analysis_payload(payload)
    return {
        "inputMode": str(payload.get("inputMode", "text")).strip().lower(),
        "hasCurrentInput": has_current_input(payload),
        "sourceUrl": str(payload.get("sourceUrl", "")).strip(),
        "documentTitle": str(payload.get("title", "") or payload.get("documentTitle", "")).strip(),
        "selectedDocumentCount": len(selected_documents),
        "selectedDocumentTitles": [doc.get("title", "") for doc in selected_documents[:6]],
        "libraryCount": len(library_documents()),
        "hasLatestAnalysis": bool(latest_analysis),
        "latestAnalysisSummary": str(latest_analysis.get("summary", "")).strip() if latest_analysis else "",
        "availableTools": [item["name"] for item in build_tool_catalog() if item["name"] in EXECUTABLE_TOOL_NAMES],
    }


def summarize_step_result_for_model(step_result: dict) -> dict:
    kind = step_result.get("kind")
    payload = step_result.get("payload", {})
    if kind == "analysis":
        analysis = payload.get("analysis", {}) if isinstance(payload, dict) else {}
        return {
            "kind": kind,
            "summary": str(analysis.get("summary", "")).strip(),
            "keywords": ensure_list(analysis.get("keywords"))[:6],
            "action_items": ensure_list(analysis.get("action_items"))[:4],
        }
    if kind == "document_saved":
        document = payload.get("document", {}) if isinstance(payload, dict) else {}
        return {
            "kind": kind,
            "document_id": str(document.get("id", "")).strip(),
            "title": str(document.get("title", "")).strip(),
        }
    if kind == "knowledge_answer":
        result = payload.get("result", {}) if isinstance(payload, dict) else {}
        return {
            "kind": kind,
            "answer": str(result.get("answer", "")).strip()[:300],
            "matched_documents": ensure_list(result.get("matched_documents"))[:4],
        }
    if kind == "export_csv":
        meta = payload.get("meta", {}) if isinstance(payload, dict) else {}
        return {
            "kind": kind,
            "documentCount": int(meta.get("documentCount", 0) or 0),
            "actionItemCount": int(meta.get("actionItemCount", 0) or 0),
        }
    if kind == "feishu_push":
        return {"kind": kind, "success": bool(payload.get("success")) if isinstance(payload, dict) else False}
    return {"kind": str(kind or "unknown")}


def summarize_agent_result_for_session(result: dict) -> str:
    kind = result.get("kind")
    payload = result.get("payload", {})
    if kind == "analysis" and isinstance(payload, dict):
        analysis = payload.get("analysis", {})
        return str(analysis.get("summary", "")).strip()[:160]
    if kind == "document_saved" and isinstance(payload, dict):
        document = payload.get("document", {})
        return f"已保存文档：{str(document.get('title', '')).strip()}".strip()
    if kind == "knowledge_answer" and isinstance(payload, dict):
        result_payload = payload.get("result", {})
        return str(result_payload.get("answer", "")).strip()[:160]
    if kind == "export_csv" and isinstance(payload, dict):
        meta = payload.get("meta", {})
        return f"导出 {int(meta.get('actionItemCount', 0) or 0)} 条行动项"
    if kind == "feishu_push":
        return "已推送到飞书"
    return ""


def sanitize_step_args(args: dict) -> dict:
    clean_args = args if isinstance(args, dict) else {}
    sanitized: dict[str, str] = {}
    for key in ("question", "title"):
        value = str(clean_args.get(key, "")).strip()
        if value:
            sanitized[key] = value[:200]
    return sanitized


def build_step_trace(step: dict) -> dict:
    return {
        "tool": str(step.get("tool", "")).strip(),
        "kind": str(step.get("kind", "")).strip(),
        "args": sanitize_step_args(step.get("args", {})),
        "result_summary": str(step.get("result_summary", "")).strip(),
    }


def summarize_agent_session(session: dict) -> dict:
    return {
        "id": str(session.get("id", "")).strip(),
        "created_at": str(session.get("created_at", "")).strip(),
        "command": str(session.get("command", "")).strip(),
        "provider": str(session.get("provider", "")).strip(),
        "model": str(session.get("model", "")).strip(),
        "route_source": str(session.get("route_source", "")).strip(),
        "route_tool": str(session.get("route_tool", "")).strip(),
        "kind": str(session.get("kind", "")).strip(),
        "summary": str(session.get("summary", "")).strip(),
        "step_count": int(session.get("step_count", 0) or 0),
        "steps": [
            {
                "tool": str(step.get("tool", "")).strip(),
                "kind": str(step.get("kind", "")).strip(),
            }
            for step in (session.get("steps", []) if isinstance(session.get("steps"), list) else [])
            if isinstance(step, dict)
        ],
    }


def record_agent_execution(payload: dict, result: dict) -> None:
    route = result.get("route", {}) if isinstance(result, dict) else {}
    workflow = result.get("workflow", {}) if isinstance(result, dict) else {}
    session = {
        "id": uuid4().hex,
        "created_at": utc_now_iso(),
        "command": str(payload.get("command", "")).strip(),
        "provider": str(payload.get("provider", "mock")).strip().lower(),
        "model": str(payload.get("model", "")).strip(),
        "route_source": str(route.get("source", "")).strip(),
        "route_tool": str(route.get("tool", "")).strip(),
        "kind": str(result.get("kind", "")).strip(),
        "summary": summarize_agent_result_for_session(result),
        "step_count": int(workflow.get("stepCount", 0) or 0),
        "template": str(payload.get("template", "")).strip(),
        "input_mode": str(payload.get("inputMode", "")).strip(),
        "steps": [build_step_trace(step) for step in (workflow.get("executedSteps", []) if isinstance(workflow, dict) else []) if isinstance(step, dict)],
    }
    append_agent_session(session)


def build_openai_agent_loop_messages(payload: dict) -> list[dict]:
    command = str(payload.get("command", "")).strip()
    context = build_agent_loop_context(payload)
    return [
        {"role": "system", "content": build_openai_agent_loop_prompt()},
        {
            "role": "user",
            "content": json.dumps(
                {
                    "command": command,
                    "context": context,
                },
                ensure_ascii=False,
            ),
        },
    ]


def call_openai_agent_turn(model: str, api_key: str, messages: list[dict]) -> dict:
    response = post_json(
        "https://api.openai.com/v1/chat/completions",
        {
            "model": model,
            "temperature": 0,
            "messages": messages,
            "tools": build_openai_executable_tool_schemas(),
            "tool_choice": "auto",
        },
        {"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
    )
    return response.get("choices", [{}])[0].get("message", {})


def execute_openai_agent_loop(payload: dict, max_steps: int = 4) -> dict:
    provider = str(payload.get("provider", "mock")).strip().lower()
    model = str(payload.get("model", DEFAULT_MODELS.get(provider, "local-preview"))).strip()
    api_key = resolve_api_key(provider, payload.get("apiKey"))
    if provider != "openai" or not api_key:
        raise ValueError("当前请求无法使用 OpenAI agent loop。")

    working_payload = dict(payload)
    messages = build_openai_agent_loop_messages(working_payload)
    executed_steps: list[dict] = []
    final_result: dict | None = None

    for _ in range(max_steps):
        assistant_message = call_openai_agent_turn(model, api_key, messages)
        tool_calls = assistant_message.get("tool_calls") or []
        assistant_entry: dict[str, object] = {"role": "assistant"}
        if assistant_message.get("content") is not None:
            assistant_entry["content"] = assistant_message.get("content")
        if tool_calls:
            assistant_entry["tool_calls"] = tool_calls
        messages.append(assistant_entry)

        if not tool_calls:
            break

        for tool_call in tool_calls:
            function_call = tool_call.get("function", {})
            tool = str(function_call.get("name", "")).strip()
            if tool not in EXECUTABLE_TOOL_NAMES:
                raise ValueError("OpenAI agent loop 返回了未注册的工具。")
            raw_arguments = function_call.get("arguments", "{}")
            try:
                parsed_args = json.loads(raw_arguments) if raw_arguments else {}
            except json.JSONDecodeError:
                parsed_args = {}
            normalized_args = normalize_tool_args(tool, parsed_args, str(payload.get("command", "")).strip())
            step_result = execute_agent_step(tool, working_payload, normalized_args)
            final_result = step_result
            executed_steps.append(
                {
                    "tool": tool,
                    "args": normalized_args,
                    "kind": step_result.get("kind"),
                    "result_summary": summarize_agent_result_for_session(step_result),
                }
            )
            working_payload = merge_payload_from_step(working_payload, step_result)
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": str(tool_call.get("id", "")),
                    "content": json.dumps(summarize_step_result_for_model(step_result), ensure_ascii=False),
                }
            )

    if not executed_steps or not final_result:
        raise ValueError("OpenAI agent loop 未执行任何工具。")

    final_result["route"] = {
        "tool": executed_steps[-1]["tool"],
        "args": executed_steps[-1]["args"],
        "reason": "OpenAI agent loop 已根据工具结果动态决定下一步。",
        "source": "openai_agent_loop",
    }
    final_result["workflow"] = {
        "summary": "OpenAI agent loop 已完成多轮工具执行。",
        "stepCount": len(executed_steps),
        "executedSteps": executed_steps,
    }
    return final_result


def perform_agent_tool_via_route(payload: dict) -> dict:
    route = route_agent_command(payload)
    tool = route["tool"]

    if tool == "run_agent_workflow":
        return execute_agent_workflow(route, payload)
    result = execute_agent_step(tool, payload, route.get("args", {}))
    result["route"] = route
    result["workflow"] = {
        "summary": "已完成单步工具执行。",
        "stepCount": 1,
        "executedSteps": [
            {
                "tool": tool,
                "args": route.get("args", {}),
                "kind": result.get("kind"),
                "result_summary": summarize_agent_result_for_session(result),
            }
        ],
    }
    return result


def perform_agent_tool(payload: dict) -> dict:
    provider = str(payload.get("provider", "mock")).strip().lower()
    api_key = resolve_api_key(provider, payload.get("apiKey"))
    result: dict
    if provider == "openai" and api_key:
        try:
            result = execute_openai_agent_loop(payload)
        except ValueError:
            result = perform_agent_tool_via_route(payload)
    else:
        result = perform_agent_tool_via_route(payload)
    record_agent_execution(payload, result)
    return result


app = FastAPI(title="Feishu Knowledge Assistant", version="0.3.0")


@app.on_event("startup")
def on_startup():
    sync_library_to_vector_store()


@app.get("/api/config")
def get_config():
    return config_payload()


@app.get("/api/agent/tools")
def get_agent_tools():
    return {
        "catalog": build_tool_catalog(),
        "openaiTools": build_openai_tool_schemas(),
        "openaiExecutableTools": build_openai_executable_tool_schemas(),
    }


@app.get("/api/agent/sessions")
def get_agent_sessions():
    sessions = agent_sessions()
    return {"sessions": [summarize_agent_session(session) for session in sessions], "meta": {"count": len(sessions)}}


@app.get("/api/agent/sessions/{session_id}")
def get_agent_session_detail(session_id: str):
    session = find_agent_session(session_id.strip())
    if not session:
        return JSONResponse(status_code=HTTPStatus.NOT_FOUND, content={"error": "Agent 轨迹不存在。"})
    return {"session": session}


@app.get("/api/library")
def get_library():
    documents = library_public_documents()
    return {"documents": documents, "meta": {"count": len(documents)}}


@app.get("/api/library/action-items")
def get_library_action_items():
    documents = library_documents()
    rows = library_action_export_rows(documents)
    return {
        "rows": rows,
        "meta": {
            "documentCount": len(documents),
            "actionItemCount": max(len(rows) - 1, 0),
        },
    }


@app.post("/api/analyze")
async def post_analyze(request: Request):
    try:
        payload = await parse_request_payload(request)
        return perform_analyze_request(payload)
    except Exception as error:
        return api_error_response(error)


@app.post("/api/push-feishu")
def post_push_feishu(payload: dict):
    try:
        return perform_push_feishu_request(payload)
    except Exception as error:
        return api_error_response(error)


@app.post("/api/library/documents")
async def post_library_document(request: Request):
    try:
        payload = await parse_request_payload(request)
        return perform_save_document_request(payload)
    except Exception as error:
        return api_error_response(error)


@app.post("/api/library/ask")
def post_library_ask(payload: dict):
    try:
        return perform_library_ask_request(payload)
    except Exception as error:
        return api_error_response(error)


@app.post("/api/library/action-items/export")
def post_library_action_item_export(payload: dict):
    try:
        return perform_export_action_items_request(payload)
    except Exception as error:
        return api_error_response(error)


@app.post("/api/agent/execute")
async def post_agent_execute(request: Request):
    try:
        payload = await parse_request_payload(request)
        return perform_agent_tool(payload)
    except Exception as error:
        return api_error_response(error)


@app.post("/api/agent/sessions/reset")
def post_agent_sessions_reset():
    try:
        clear_agent_sessions()
        return {"success": True}
    except Exception as error:
        return api_error_response(error)


@app.post("/api/library/reset")
def post_library_reset():
    try:
        clear_library()
        return {"success": True}
    except Exception as error:
        return api_error_response(error)


@app.delete("/api/library/documents/{doc_id}")
def delete_library_document(doc_id: str):
    try:
        if not doc_id.strip():
            raise ValueError("缺少文档 ID。")
        if not delete_document_from_library(doc_id):
            return JSONResponse(status_code=HTTPStatus.NOT_FOUND, content={"error": "文档不存在。"})
        return {"success": True}
    except Exception as error:
        return api_error_response(error)


app.mount("/", StaticFiles(directory=str(STATIC_DIR), html=True), name="static")


def main() -> None:
    host = os.getenv("HOST", DEFAULT_HOST)
    port = int(os.getenv("PORT", str(DEFAULT_PORT)))
    print(f"Server running at http://{host}:{port}")
    import uvicorn

    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    main()
