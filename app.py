import os
import re
import ast
import math
import operator
import time
import base64
import logging
import sqlite3
import uuid
import tempfile
from pathlib import Path

import gradio as gr
import requests
from PIL import Image
from google import genai
from google.genai import types

# ============================================================
# ALPHA AI — THINK BEYOND LIMITS
# ============================================================

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("alpha")

PORT = int(os.environ.get("PORT", "10000"))
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.8-flash").strip()
GEMINI_BACKUP_MODEL = os.environ.get(
    "GEMINI_BACKUP_MODEL", "gemini-3.5-flash-lite"
).strip()
CLOUDFLARE_API_TOKEN = os.environ.get("CLOUDFLARE_API_TOKEN", "").strip()
CLOUDFLARE_ACCOUNT_ID = os.environ.get("CLOUDFLARE_ACCOUNT_ID", "").strip()
IMAGE_MODEL = os.environ.get(
    "IMAGE_MODEL", "@cf/black-forest-labs/flux-1-schnell"
).strip()

AGNES_API_KEY = os.environ.get("AGNES_API_KEY", "").strip()
AGNES_BASE_URL = "https://apihub.agnes-ai.com"
AGNES_VIDEO_MODEL = os.environ.get(
    "AGNES_VIDEO_MODEL", "agnes-video-2.5-flash"
).strip()

MAX_OUTPUT_TOKENS = int(os.environ.get("MAX_OUTPUT_TOKENS", "1200"))
CHAT_HISTORY_LIMIT = 30
REQUEST_TIMEOUT = 120

VIDEO_POLL_INTERVAL = 8
VIDEO_MAX_WAIT_SECONDS = 600
VIDEO_MAX_DOWNLOAD_BYTES = 300 * 1024 * 1024
VIDEO_CREATE_RETRIES = 4

DATABASE_PATH = os.environ.get("DATABASE_PATH", "alpha_data/alpha.db")

SYSTEM_PROMPT = """
You are Alpha, a helpful, intelligent, friendly general-purpose AI assistant.
Your tagline is: THINK BEYOND LIMITS.

Help with science, physics, chemistry, biology, astronomy, mathematics,
technology, computers, programming, AI, robotics, education, geography,
history, languages, business, finance education, sports, entertainment,
daily life, and other reasonable subjects.

Understand complete questions, single words, short phrases, long messages,
greetings, statements, spelling mistakes, missing punctuation, emojis,
and follow-up questions. Use conversation context to understand messages
such as "Why?", "How?", "Explain more", and "What about the other one?"

Recognize common spelling mistakes without criticizing the user.
Understand country names and supported national flag emojis. Do not guess
when uncertain.

For mathematics, show formulas and calculations when useful.
For programming, help with common languages and debugging.
Never invent facts or sources. Do not pretend to browse the internet.
Explain uncertainty. Be natural, respectful, accurate, and helpful.
Use simple explanations when appropriate and detailed explanations when asked.
"""

NUMERICAL_PROMPT = """
For numerical questions:
1. Identify the given values and what is required.
2. Select the correct formula.
3. Substitute values and calculate carefully.
4. Check the result and include units when necessary.
Never invent missing values.
"""

# ============================================================
# GEMINI
# ============================================================

client = None
if GEMINI_API_KEY:
    try:
        client = genai.Client(api_key=GEMINI_API_KEY)
        logger.info("Gemini client initialized.")
    except Exception:
        logger.exception("Gemini initialization failed.")
else:
    logger.warning("GEMINI_API_KEY is missing.")


def get_models():
    models = [GEMINI_MODEL]
    if GEMINI_BACKUP_MODEL and GEMINI_BACKUP_MODEL != GEMINI_MODEL:
        models.append(GEMINI_BACKUP_MODEL)
    return models


# ============================================================
# DATABASE AND CHAT HISTORY
# ============================================================

Path(DATABASE_PATH).parent.mkdir(parents=True, exist_ok=True)


def get_db():
    db = sqlite3.connect(DATABASE_PATH, timeout=30)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA foreign_keys = ON")
    return db


def initialize_database():
    db = get_db()
    try:
        db.execute("""
            CREATE TABLE IF NOT EXISTS conversations (
                id TEXT PRIMARY KEY,
                owner_id TEXT NOT NULL,
                title TEXT NOT NULL,
                created_at REAL NOT NULL,
                updated_at REAL NOT NULL
            )
        """)
        db.execute("""
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                conversation_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at REAL NOT NULL,
                FOREIGN KEY(conversation_id) REFERENCES conversations(id)
                ON DELETE CASCADE
            )
        """)
        db.execute("""
            CREATE INDEX IF NOT EXISTS conversation_owner_index
            ON conversations(owner_id)
        """)
        db.execute("""
            CREATE INDEX IF NOT EXISTS message_conversation_index
            ON messages(conversation_id)
        """)
        db.commit()
    finally:
        db.close()


initialize_database()


def create_conversation(owner_id, title="New Chat"):
    conversation_id = str(uuid.uuid4())
    now = time.time()
    db = get_db()
    try:
        db.execute(
            """INSERT INTO conversations
            (id, owner_id, title, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?)""",
            (conversation_id, owner_id, title, now, now)
        )
        db.commit()
    finally:
        db.close()
    return conversation_id


def get_conversations(owner_id):
    db = get_db()
    try:
        rows = db.execute(
            """SELECT id, title FROM conversations WHERE owner_id = ?
            ORDER BY updated_at DESC""", (owner_id,)
        ).fetchall()
        return [(row["title"], row["id"]) for row in rows]
    finally:
        db.close()


def valid_conversation(owner_id, conversation_id):
    if not owner_id or not conversation_id:
        return False
    db = get_db()
    try:
        row = db.execute(
            """SELECT id FROM conversations
            WHERE id = ? AND owner_id = ?""",
            (conversation_id, owner_id)
        ).fetchone()
        return row is not None
    finally:
        db.close()


def save_message(conversation_id, role, content):
    db = get_db()
    try:
        now = time.time()
        db.execute(
            """INSERT INTO messages
            (conversation_id, role, content, created_at)
            VALUES (?, ?, ?, ?)""",
            (conversation_id, role, content, now)
        )
        db.execute(
            "UPDATE conversations SET updated_at = ? WHERE id = ?",
            (now, conversation_id)
        )
        db.commit()
    finally:
        db.close()


def get_messages(conversation_id):
    db = get_db()
    try:
        rows = db.execute(
            """SELECT role, content FROM messages
            WHERE conversation_id = ? ORDER BY id ASC""",
            (conversation_id,)
        ).fetchall()
        return [{"role": r["role"], "content": r["content"]} for r in rows]
    finally:
        db.close()


def load_conversation(owner_id, conversation_id):
    if not valid_conversation(owner_id, conversation_id):
        return []
    return get_messages(conversation_id)


def rename_conversation(owner_id, conversation_id, new_title):
    title = (new_title or "").strip()[:60]
    if not title:
        return
    db = get_db()
    try:
        db.execute(
            """UPDATE conversations SET title = ?
            WHERE id = ? AND owner_id = ?""",
            (title, conversation_id, owner_id)
        )
        db.commit()
    finally:
        db.close()


def delete_conversation(owner_id, conversation_id):
    db = get_db()
    try:
        db.execute(
            "DELETE FROM conversations WHERE id = ? AND owner_id = ?",
            (conversation_id, owner_id)
        )
        db.commit()
    finally:
        db.close()


# ============================================================
# SAFE CALCULATOR
# ============================================================

_ALLOWED_OPERATORS = {
    ast.Add: operator.add, ast.Sub: operator.sub,
    ast.Mult: operator.mul, ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod,
    ast.Pow: operator.pow, ast.USub: operator.neg,
    ast.UAdd: operator.pos
}


def safe_math_node(node):
    if isinstance(node, ast.Expression):
        return safe_math_node(node.body)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return node.value
    if isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_OPERATORS:
        return _ALLOWED_OPERATORS[type(node.op)](safe_math_node(node.operand))
    if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_OPERATORS:
        left, right = safe_math_node(node.left), safe_math_node(node.right)
        if isinstance(node.op, ast.Pow) and (abs(right) > 10 or abs(left) > 100000):
            raise ValueError("Exponent too large.")
        result = _ALLOWED_OPERATORS[type(node.op)](left, right)
        if isinstance(result, complex) or not math.isfinite(float(result)) or abs(result) > 1e100:
            raise ValueError("Result outside supported range.")
        return result
    raise ValueError("Unsupported mathematical expression.")


def quick_calculation(message):
    text = (message or "").strip().lower()
    text = re.sub(r"^(what is|calculate|compute|evaluate)\s+", "", text)
    text = text.rstrip("? ")
    if not re.fullmatch(r"[\d\s.+\-*/()%]+", text):
        return None
    try:
        result = safe_math_node(ast.parse(text, mode="eval"))
        if isinstance(result, float) and result.is_integer():
            result = int(result)
        return f"🧮 **Answer:** `{result}`"
    except Exception:
        return None


# ============================================================
# GEMINI CHAT
# ============================================================

def make_contents(history, message, image_path=None):
    contents = []
    for item in history[-CHAT_HISTORY_LIMIT:]:
        role, content = item.get("role"), item.get("content")
        if role not in ("user", "assistant") or not content:
            continue
        contents.append(types.Content(
            role="user" if role == "user" else "model",
            parts=[types.Part.from_text(text=str(content))]
        ))

    parts = [types.Part.from_text(text=message or "")]
    if image_path:
        with open(image_path, "rb") as f:
            image_bytes = f.read()
        if len(image_bytes) > 15 * 1024 * 1024:
            raise ValueError("Image is too large. Maximum size is 15 MB.")
        with Image.open(image_path) as image:
            image_format = image.format or "PNG"
            mime = Image.MIME.get(image_format, "image/png")
        parts.append(types.Part.from_bytes(data=image_bytes, mime_type=mime))

    contents.append(types.Content(role="user", parts=parts))
    return contents


def generate_chat_response(history, message, image_path=None):
    if not client:
        raise RuntimeError("Gemini API is not configured. Check GEMINI_API_KEY in Render.")

    numerical = bool(re.search(
        r"\b(calculate|compute|solve|equation|derivative|integral|velocity|"
        r"acceleration|force|energy|pressure|molarity|percentage)\b",
        (message or "").lower()
    ))
    prompt = SYSTEM_PROMPT + ("\n\n" + NUMERICAL_PROMPT if numerical else "")
    contents = make_contents(history, message, image_path)
    last_error = None

    for model_name in get_models():
        chunks = []
        try:
            logger.info("Alpha using model: %s", model_name)
            stream = client.models.generate_content_stream(
                model=model_name,
                contents=contents,
                config=types.GenerateContentConfig(
                    system_instruction=prompt,
                    max_output_tokens=MAX_OUTPUT_TOKENS,
                    temperature=0.7
                )
            )
            for chunk in stream:
                chunk_text = getattr(chunk, "text", None)
                if chunk_text:
                    chunks.append(chunk_text)
                    yield "".join(chunks)
            if chunks:
                return
            raise RuntimeError("Gemini returned an empty response.")
        except Exception as exc:
            last_error = exc
            logger.exception("Model %s failed.", model_name)
            if chunks:
                raise RuntimeError("The response stream stopped unexpectedly.") from exc

    raise RuntimeError("Alpha could not generate a response: " + str(last_error)[:300])


# ============================================================
# CHAT UI FUNCTIONS
# ============================================================

def initialize_app(owner_id):
    if not owner_id:
        owner_id = str(uuid.uuid4())
    conversations = get_conversations(owner_id)
    if conversations:
        active_id = conversations[0][1]
        messages = load_conversation(owner_id, active_id)
    else:
        active_id = create_conversation(owner_id)
        conversations = get_conversations(owner_id)
        messages = []
    return owner_id, gr.update(choices=conversations, value=active_id), messages, active_id


def create_new_chat(owner_id):
    if not owner_id:
        owner_id = str(uuid.uuid4())
    conversation_id = create_conversation(owner_id)
    return [], conversation_id, gr.update(
        choices=get_conversations(owner_id), value=conversation_id
    ), ""


def select_chat(owner_id, conversation_id):
    if not conversation_id:
        return [], None
    return load_conversation(owner_id, conversation_id), conversation_id


def rename_chat_action(owner_id, conversation_id, title):
    if conversation_id:
        rename_conversation(owner_id, conversation_id, title)
    return gr.update(choices=get_conversations(owner_id), value=conversation_id)


def delete_chat_action(owner_id, conversation_id):
    if conversation_id:
        delete_conversation(owner_id, conversation_id)
    conversations = get_conversations(owner_id)
    if conversations:
        new_id = conversations[0][1]
        messages = load_conversation(owner_id, new_id)
    else:
        new_id = create_conversation(owner_id)
        conversations = get_conversations(owner_id)
        messages = []
    return messages, new_id, gr.update(choices=conversations, value=new_id)


def chat_submit(message, image_path, owner_id, conversation_id):
    message = (message or "").strip()
    if not message and not image_path:
        yield [], "", None, conversation_id, gr.update()
        return
    if not owner_id:
        owner_id = str(uuid.uuid4())
    if not valid_conversation(owner_id, conversation_id):
        conversation_id = create_conversation(owner_id)

    display_message = message or "Please describe this image."
    if image_path:
        display_message += "\n\n📎 Image attached"
    save_message(conversation_id, "user", display_message)
    history = get_messages(conversation_id)

    yield history, "", None, conversation_id, gr.update(
        choices=get_conversations(owner_id), value=conversation_id
    )

    quick = quick_calculation(message) if message and not image_path else None
    if quick:
        save_message(conversation_id, "assistant", quick)
        yield get_messages(conversation_id), "", None, conversation_id, gr.update(
            choices=get_conversations(owner_id), value=conversation_id
        )
        return

    try:
        final_answer = ""
        for partial in generate_chat_response(history[:-1], display_message, image_path):
            final_answer = partial
            yield history + [{"role": "assistant", "content": partial}], "", None, conversation_id, gr.update(
                choices=get_conversations(owner_id), value=conversation_id
            )
        if not final_answer:
            raise RuntimeError("Alpha received an empty answer.")
        save_message(conversation_id, "assistant", final_answer)
    except Exception as exc:
        logger.exception("Chat request failed.")
        error_message = "⚠️ Alpha encountered an error:\n\n" + str(exc)[:500]
        save_message(conversation_id, "assistant", error_message)

    yield get_messages(conversation_id), "", None, conversation_id, gr.update(
        choices=get_conversations(owner_id), value=conversation_id
    )


# ============================================================
# IMAGE GENERATION — CLOUDFLARE
# ============================================================

def generate_image(prompt, steps):
    prompt = (prompt or "").strip()
    if not prompt:
        raise gr.Error("Please enter an image description.")
    if len(prompt) > 1800:
        raise gr.Error("Image prompt must be under 1,800 characters.")
    if not (CLOUDFLARE_API_TOKEN and CLOUDFLARE_ACCOUNT_ID):
        raise gr.Error("Configure Cloudflare API credentials in Render.")

    url = (
        "https://api.cloudflare.com/client/v4/accounts/"
        f"{CLOUDFLARE_ACCOUNT_ID}/ai/run/{IMAGE_MODEL}"
    )
    try:
        response = requests.post(
            url,
            headers={
                "Authorization": f"Bearer {CLOUDFLARE_API_TOKEN}",
                "Content-Type": "application/json"
            },
            json={"prompt": prompt, "steps": int(steps)},
            timeout=REQUEST_TIMEOUT
        )
        response.raise_for_status()
        content_type = response.headers.get("content-type", "")
        if "application/json" in content_type:
            payload = response.json()
            result = payload.get("result", payload)
            encoded = result.get("image") or result.get("data")
            if not encoded:
                raise RuntimeError(str(payload.get("errors") or "No image returned."))
            image_bytes = bytes(encoded) if isinstance(encoded, list) else base64.b64decode(encoded)
        else:
            image_bytes = response.content

        if not image_bytes:
            raise RuntimeError("Empty image returned.")
        output_dir = Path(tempfile.gettempdir()) / "alpha_generated"
        output_dir.mkdir(parents=True, exist_ok=True)
        output = output_dir / f"alpha_{uuid.uuid4().hex}.png"
        output.write_bytes(image_bytes)
        return str(output), str(output)
    except Exception as exc:
        logger.exception("Image generation failed.")
        raise gr.Error(f"Image generation failed: {str(exc)[:400]}") from exc


# ============================================================
# AGNES VIDEO HELPERS
# ============================================================

def _extract_video_id(payload):
    if not isinstance(payload, dict):
        return None
    candidates = [payload.get("video_id"), payload.get("id")]
    for key in ("data", "result"):
        nested = payload.get(key)
        if isinstance(nested, dict):
            candidates.extend([nested.get("video_id"), nested.get("id")])
    return next((str(x) for x in candidates if x), None)


def _extract_status(payload):
    if not isinstance(payload, dict):
        return "", None
    status = str(payload.get("status", "")).lower()
    video_url = payload.get("url")
    for key in ("data", "result"):
        nested = payload.get(key)
        if isinstance(nested, dict):
            status = status or str(nested.get("status", "")).lower()
            video_url = video_url or nested.get("url")
    return status, video_url


def _download_generated_video(video_url):
    output_dir = Path(tempfile.gettempdir()) / "alpha_generated"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"alpha_video_{uuid.uuid4().hex}.mp4"
    total = 0

    with requests.get(video_url, stream=True, timeout=(30, 120)) as response:
        response.raise_for_status()
        content_type = response.headers.get("content-type", "").lower()
        if "text/html" in content_type or "application/json" in content_type:
            raise RuntimeError("The video service returned a webpage, not a video.")
        with open(output_path, "wb") as output_file:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if not chunk:
                    continue
                total += len(chunk)
                if total > VIDEO_MAX_DOWNLOAD_BYTES:
                    raise RuntimeError("Generated video exceeds the 300 MB download limit.")
                output_file.write(chunk)
    if total == 0:
        raise RuntimeError("The generated video file was empty.")
    return str(output_path)


def _response_error_code(response):
    try:
        payload = response.json()
        if isinstance(payload, dict):
            return str(payload.get("code", "")).lower(), str(
                payload.get("message", "")
            )
    except ValueError:
        pass
    return "", (response.text or "")[:300]


def generate_video(prompt, seconds, aspect_ratio):
    """Submit a video job, retry explicit queue-full/rate-limit rejections,
    poll for completion, and download the resulting MP4."""
    prompt = (prompt or "").strip()
    if not prompt:
        yield "⚠️ Please enter a video description.", None, None
        return
    if len(prompt) > 1500:
        yield "⚠️ Video prompt must be 1,500 characters or fewer.", None, None
        return
    if not AGNES_API_KEY:
        yield "⚠️ Add AGNES_API_KEY to Render environment variables.", None, None
        return
    try:
        seconds = int(seconds)
    except (TypeError, ValueError):
        yield "⚠️ Choose a valid video duration.", None, None
        return
    if seconds < 4 or seconds > 12:
        yield "⚠️ This model supports durations from 4 to 12 seconds.", None, None
        return
    if aspect_ratio not in {"16:9", "9:16", "1:1"}:
        aspect_ratio = "16:9"

    create_url = f"{AGNES_BASE_URL}/v1/videos"
    headers = {
        "Authorization": f"Bearer {AGNES_API_KEY}",
        "Content-Type": "application/json"
    }
    request_body = {
        "model": AGNES_VIDEO_MODEL,
        "prompt": prompt,
        "mode": "text",
        "seconds": str(seconds),
        "size": "720P",
        "aspect_ratio": aspect_ratio,
        "n": 1
    }

    video_id = None
    delays = [10, 20, 40]
    yield "⏳ Sending your video request to Agnes AI...", None, None

    # Only retry when Agnes explicitly rejects the request as queue-full
    # or rate-limited. Do not retry an uncertain network timeout on POST,
    # because the provider may already have accepted the job.
    for attempt in range(VIDEO_CREATE_RETRIES):
        try:
            create_response = requests.post(
                create_url, headers=headers, json=request_body, timeout=60
            )
        except requests.RequestException as exc:
            logger.exception("Uncertain Agnes create-request network error.")
            yield (
                "⚠️ Could not confirm whether Agnes received the request. "
                "To avoid accidentally creating duplicate jobs, Alpha did not "
                "resubmit it automatically. Please check Agnes status before retrying. "
                + str(exc)[:180],
                None, None
            )
            return

        if create_response.status_code in (429, 503):
            code, message = _response_error_code(create_response)
            retryable = (
                create_response.status_code == 429
                or code == "video_queue_full"
            )
            if retryable and attempt < VIDEO_CREATE_RETRIES - 1:
                wait_seconds = delays[min(attempt, len(delays) - 1)]
                yield (
                    f"⏳ Agnes is busy. Retrying in {wait_seconds} seconds "
                    f"(attempt {attempt + 2}/{VIDEO_CREATE_RETRIES})...",
                    None, None
                )
                time.sleep(wait_seconds)
                continue

            if retryable:
                yield (
                    "⚠️ Agnes is still busy and its video queue is full. "
                    "Please wait a little and try again. " + message[:200],
                    None, None
                )
                return

        try:
            create_response.raise_for_status()
            create_payload = create_response.json()
        except requests.HTTPError:
            code, message = _response_error_code(create_response)
            logger.error("Agnes create failed: HTTP %s %s",
                         create_response.status_code, message[:300])
            yield (
                f"⚠️ Agnes API error (HTTP {create_response.status_code}): "
                + message[:350],
                None, None
            )
            return
        except ValueError:
            yield "⚠️ Agnes returned an unreadable job response.", None, None
            return

        video_id = _extract_video_id(create_payload)
        if not video_id:
            logger.error("Agnes create response missing video_id: %s",
                         str(create_payload)[:1000])
            yield "⚠️ Agnes did not return a video ID. Check Render logs.", None, None
            return
        break

    if not video_id:
        yield "⚠️ Agnes could not accept the video request. Please try later.", None, None
        return

    logger.info("Agnes video job submitted: %s", video_id)
    yield "🎬 Video job created. Alpha is waiting for the result...", None, None

    poll_url = f"{AGNES_BASE_URL}/agnesapi"
    deadline = time.monotonic() + VIDEO_MAX_WAIT_SECONDS
    last_status = ""

    while time.monotonic() < deadline:
        time.sleep(VIDEO_POLL_INTERVAL)
        try:
            poll_response = requests.get(
                poll_url,
                headers={"Authorization": f"Bearer {AGNES_API_KEY}"},
                params={"video_id": video_id, "model_name": AGNES_VIDEO_MODEL},
                timeout=40
            )
        except requests.RequestException as exc:
            logger.warning("Agnes status-check network error: %s", exc)
            yield "⏳ Temporary connection issue while checking video status. Retrying...", None, None
            continue

        if poll_response.status_code in (429, 503):
            yield "⏳ Agnes is temporarily busy checking the job. Waiting...", None, None
            continue
        try:
            poll_response.raise_for_status()
            poll_payload = poll_response.json()
        except requests.HTTPError as exc:
            logger.warning("Agnes polling HTTP error: %s", exc)
            yield "⏳ Temporary Agnes status-check error. Retrying...", None, None
            continue
        except ValueError:
            yield "⏳ Agnes returned an unreadable status response. Retrying...", None, None
            continue

        status, video_url = _extract_status(poll_payload)
        if status != last_status:
            logger.info("Agnes video status: %s", status or "unknown")
            last_status = status

        if status in {"completed", "complete", "success", "succeeded"}:
            if not video_url:
                yield "⚠️ Agnes completed the job but did not provide a video URL.", None, None
                return
            try:
                yield "⬇️ Video generated. Downloading it for playback...", None, None
                video_path = _download_generated_video(video_url)
                yield "✅ Video generated successfully!", video_path, video_path
            except Exception as exc:
                logger.exception("Video download failed.")
                yield f"⚠️ Video was generated but download failed: {str(exc)[:300]}", None, None
            return

        if status in {"failed", "error", "cancelled", "canceled"}:
            error_text = ""
            if isinstance(poll_payload, dict):
                error_text = str(
                    poll_payload.get("error") or poll_payload.get("message") or ""
                )
            yield "⚠️ Agnes video generation failed. " + error_text[:300], None, None
            return

        yield (
            f"⏳ Video is processing with Agnes AI. Status: {status or 'processing'}",
            None, None
        )

    yield (
        "⚠️ Video generation is taking longer than 10 minutes. "
        "The job may still be processing at Agnes. Check again later.",
        None, None
    )


# ============================================================
# DESIGN
# ============================================================

CUSTOM_CSS = """
.gradio-container {
    max-width: 1250px !important;
    margin: auto !important;
}
#alpha-title { text-align: center; margin-bottom: 0; }
#alpha-subtitle { text-align: center; opacity: .75; }
#chatbot { border-radius: 14px; }
"""


# ============================================================
# GRADIO INTERFACE
# ============================================================

with gr.Blocks(title="Alpha AI — Think Beyond Limits") as demo:
    browser_owner = gr.State(value=str(uuid.uuid4()))
    active_chat = gr.State(None)

    gr.Markdown("# 🚀 Alpha AI", elem_id="alpha-title")
    gr.Markdown("### Think Beyond Limits", elem_id="alpha-subtitle")

    with gr.Tabs():
        with gr.Tab("💬 Chat"):
            with gr.Row():
                with gr.Column(scale=1):
                    gr.Markdown("### 💬 Your conversations")
                    chat_selector = gr.Dropdown(
                        label="Chat history", choices=[], value=None
                    )
                    new_chat_btn = gr.Button("➕ New Chat", variant="primary")
                    rename_box = gr.Textbox(
                        label="New chat title", placeholder="Enter a title..."
                    )
                    rename_btn = gr.Button("✏️ Rename Chat")
                    delete_btn = gr.Button("🗑️ Delete Chat", variant="stop")

                with gr.Column(scale=3):
                    chatbot = gr.Chatbot(
                        label="Alpha conversation",
                        height=540,
                        elem_id="chatbot"
                    )
                    with gr.Row():
                        message_box = gr.Textbox(
                            placeholder="Ask Alpha anything...",
                            label="Message",
                            lines=2,
                            scale=8
                        )
                        image_upload = gr.Image(
                            label="Attach image",
                            type="filepath",
                            sources=["upload"],
                            height=100,
                            scale=2
                        )
                    send_btn = gr.Button("🚀 Send", variant="primary")

        with gr.Tab("🎨 Generate Image"):
            gr.Markdown("Create images using Cloudflare FLUX.")
            image_prompt = gr.Textbox(
                label="Image description",
                placeholder="A futuristic city on Mars...",
                lines=3
            )
            image_steps = gr.Slider(
                minimum=4, maximum=8, value=4, step=1,
                label="Generation steps"
            )
            image_btn = gr.Button("✨ Generate Image", variant="primary")
            generated_image = gr.Image(label="Generated image", type="filepath")
            image_file = gr.File(label="Download image")
            image_btn.click(
                generate_image,
                inputs=[image_prompt, image_steps],
                outputs=[generated_image, image_file],
                concurrency_limit=1,
                concurrency_id="alpha_image"
            )

        with gr.Tab("🎬 Generate Video"):
            gr.Markdown("""
            ### Create a video with Agnes AI

            Enter a text prompt. Alpha submits it to Agnes, waits for completion,
            and displays the finished video.

            **Engine:** Agnes Video 2.5 Flash · 720P.
            """)
            video_prompt = gr.Textbox(
                label="Video description",
                placeholder="A cinematic view of a futuristic city on Mars...",
                lines=4,
                max_lines=8
            )
            with gr.Row():
                video_duration = gr.Dropdown(
                    choices=[4, 5, 6, 8, 10, 12],
                    value=5,
                    label="Video duration (seconds)"
                )
                video_aspect_ratio = gr.Dropdown(
                    choices=["16:9", "9:16", "1:1"],
                    value="16:9",
                    label="Aspect ratio"
                )
            video_btn = gr.Button("🎥 Generate Video", variant="primary")
            video_status = gr.Markdown("Video status will appear here.")
            generated_video = gr.Video(label="Generated video")
            video_file = gr.File(label="Download video")
            video_btn.click(
                generate_video,
                inputs=[video_prompt, video_duration, video_aspect_ratio],
                outputs=[video_status, generated_video, video_file],
                concurrency_limit=1,
                concurrency_id="alpha_video"
            )

    demo.load(
        initialize_app,
        inputs=[browser_owner],
        outputs=[browser_owner, chat_selector, chatbot, active_chat]
    )

    new_chat_btn.click(
        create_new_chat,
        inputs=[browser_owner],
        outputs=[chatbot, active_chat, chat_selector, rename_box]
    )
    chat_selector.change(
        select_chat,
        inputs=[browser_owner, chat_selector],
        outputs=[chatbot, active_chat]
    )
    rename_btn.click(
        rename_chat_action,
        inputs=[browser_owner, active_chat, rename_box],
        outputs=[chat_selector]
    )
    delete_btn.click(
        delete_chat_action,
        inputs=[browser_owner, active_chat],
        outputs=[chatbot, active_chat, chat_selector]
    )
    send_btn.click(
        chat_submit,
        inputs=[message_box, image_upload, browser_owner, active_chat],
        outputs=[chatbot, message_box, image_upload, active_chat, chat_selector],
        concurrency_limit=1,
        concurrency_id="alpha_chat"
    )
    message_box.submit(
        chat_submit,
        inputs=[message_box, image_upload, browser_owner, active_chat],
        outputs=[chatbot, message_box, image_upload, active_chat, chat_selector],
        concurrency_limit=1,
        concurrency_id="alpha_chat"
    )

    gr.Markdown("🔐 Alpha AI · Think Beyond Limits")


# ============================================================
# START SERVER
# ============================================================

if __name__ == "__main__":
    demo.queue(default_concurrency_limit=2).launch(
        server_name="0.0.0.0",
        server_port=PORT,
        show_error=True,
        theme=gr.themes.Soft(
            primary_hue="blue",
            secondary_hue="purple"
        ),
        css=CUSTOM_CSS
    )
