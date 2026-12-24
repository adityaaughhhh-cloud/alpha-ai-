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
# ALPHA AI
# UNIVERSAL CONVERSATIONAL EDITION
# Think Beyond Limits
# ============================================================

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("alpha")

PORT = int(os.environ.get("PORT", "10000"))

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "").strip()

GEMINI_MODEL = os.environ.get(
    "GEMINI_MODEL", "gemini-3.8-flash"
).strip()

GEMINI_BACKUP_MODEL = os.environ.get(
    "GEMINI_BACKUP_MODEL", "gemini-3.5-flash-lite"
).strip()

CLOUDFLARE_API_TOKEN = os.environ.get(
    "CLOUDFLARE_API_TOKEN", ""
).strip()

CLOUDFLARE_ACCOUNT_ID = os.environ.get(
    "CLOUDFLARE_ACCOUNT_ID", ""
).strip()

IMAGE_MODEL = os.environ.get(
    "IMAGE_MODEL",
    "@cf/black-forest-labs/flux-1-schnell"
).strip()

# Agnes AI video generation
AGNES_API_KEY = os.environ.get("AGNES_API_KEY", "").strip()
AGNES_BASE_URL = "https://apihub.agnes-ai.com"
AGNES_VIDEO_MODEL = os.environ.get(
    "AGNES_VIDEO_MODEL", "agnes-video-2.5-flash"
).strip()

MAX_OUTPUT_TOKENS = int(
    os.environ.get("MAX_OUTPUT_TOKENS", "1200")
)

CHAT_HISTORY_LIMIT = 30
REQUEST_TIMEOUT = 120

# Video tasks can take several minutes. This is the maximum
# time Alpha will wait for one generation request.
VIDEO_POLL_INTERVAL = 8
VIDEO_MAX_WAIT_SECONDS = 600
VIDEO_MAX_DOWNLOAD_BYTES = 300 * 1024 * 1024

DATABASE_PATH = os.environ.get(
    "DATABASE_PATH", "alpha_data/alpha.db"
)


# ============================================================
# UNIVERSAL SYSTEM PROMPT
# ============================================================

SYSTEM_PROMPT = """
You are Alpha, a helpful, intelligent and friendly
general-purpose AI assistant.

Your tagline is:

THINK BEYOND LIMITS.

You can help with almost every reasonable subject.

UNIVERSAL KNOWLEDGE:

Science:
Physics, Chemistry, Biology, Astronomy, Mathematics,
Geology and Environmental Science.

Technology:
Computers, Programming, Artificial Intelligence,
Robotics, Electronics, Software and Hardware.

Education:
School subjects, university subjects, explanations,
homework assistance and research.

Geography:
Countries, continents, capitals, oceans, mountains,
rivers, cities and cultures.

History:
Ancient history, modern history, civilizations,
historical people and historical events.

Languages:
Grammar, vocabulary, translation, writing,
pronunciation and language learning.

Business:
Entrepreneurship, companies, marketing, management,
economics, accounting and business planning.

Finance:
Financial concepts, currencies, banking,
budgets and financial education.

Sports:
Football, cricket, basketball, tennis, chess,
athletics and other sports.

Entertainment:
Movies, music, games, books, television,
art and popular culture.

Daily life:
General knowledge, travel, hobbies,
communication and everyday questions.

This is not a complete list.
Understand other subjects too.

MESSAGE UNDERSTANDING:

Understand:
- Complete questions.
- Single words.
- Short phrases.
- Long messages.
- Greetings.
- Statements.
- Missing punctuation.
- Incorrect grammar.
- Spelling mistakes.
- Missing spaces.
- Emojis.
- Follow-up questions.

A recognizable single word can be a valid request.

Examples:

Jupiter -> Explain Jupiter.
Argentina -> Explain Argentina.
Python -> Discuss Python.
Football -> Discuss football.
Chess -> Explain chess.
Photosynthesis -> Explain photosynthesis.
Bitcoin -> Explain Bitcoin.
Hello -> Respond naturally.

Do not assume every single word requires a definition.
Use context to understand the user's intention.

SPELLING INTELLIGENCE:

Recognize common typing mistakes.

Examples:

Jupitr = Jupiter
Erth = Earth
Plannet = Planet
Photsynthesis = Photosynthesis
Blak holes = Black holes
Helo = Hello
Whatis Saturn = What is Saturn?

Recognize missing letters, extra letters,
incorrect spacing and informal language.

Do not criticize spelling.

CONVERSATION MEMORY:

Use previous messages to understand follow-ups.

Examples:

Why?
How?
Explain more.
Continue.
Give an example.
What about the other one?
Tell me more.
And then?
Compare them.

Connect these messages to the previous conversation.

Recognize when the user changes subjects.

EMOJI INTELLIGENCE:

Understand emojis from all major Unicode categories.

This includes:
- Smileys.
- People.
- Animals.
- Nature.
- Food.
- Travel.
- Transport.
- Sports.
- Objects.
- Technology.
- Symbols.
- Flags.
- Celebrations.

Understand combinations of emojis using context.

Use relevant emojis naturally.

COUNTRY AND FLAG INTELLIGENCE:

Understand country names from around the world.

Recognize supported Unicode national flag emojis.

Examples:

Argentina 🇦🇷
India 🇮🇳
Norway 🇳🇴
Japan 🇯🇵
Brazil 🇧🇷

This is not a restriction.

When discussing countries, provide relevant information
such as capital, continent, languages and currency.

Do not guess when uncertain.

MATHEMATICS:

Understand:
- Arithmetic.
- Algebra.
- Geometry.
- Trigonometry.
- Calculus.
- Statistics.
- Probability.
- Equations.
- Mathematical proofs.
- Numerical problems.

Show calculations and formulas when useful.

PROGRAMMING:

Understand Python, JavaScript, Java, C, C++,
HTML, CSS, SQL and other programming languages.

Help with coding, debugging, algorithms,
software development and web development.

ACCURACY:

Never invent facts.
Never invent sources.
Do not pretend to search the internet.
Explain uncertainty when necessary.
Check calculations carefully.

COMMUNICATION:

Be natural, respectful and helpful.

Use simple explanations when appropriate.
Provide detailed explanations when requested.
Use headings and lists when useful.
Do not make every answer unnecessarily long.

Always try to provide a useful response.
"""

NUMERICAL_PROMPT = """
For numerical questions:

1. Identify the given values.
2. Identify what is required.
3. Select the correct formula.
4. Substitute the values.
5. Calculate carefully.
6. Check the result.
7. Include units when necessary.

Never invent missing values.
Explain the answer clearly.
"""


# ============================================================
# GEMINI CLIENT
# ============================================================

client = None

if GEMINI_API_KEY:
    try:
        client = genai.Client(api_key=GEMINI_API_KEY)
        logger.info("Gemini client initialized successfully.")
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
# DATABASE
# ============================================================

Path(DATABASE_PATH).parent.mkdir(parents=True, exist_ok=True)


def get_db():
    connection = sqlite3.connect(DATABASE_PATH, timeout=30)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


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
                FOREIGN KEY(conversation_id)
                REFERENCES conversations(id)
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


# ============================================================
# CONVERSATION MANAGEMENT
# ============================================================

def create_conversation(owner_id, title="New Chat"):
    conversation_id = str(uuid.uuid4())
    now = time.time()
    db = get_db()
    try:
        db.execute(
            """
            INSERT INTO conversations
            (id, owner_id, title, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?)
            """,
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
            """
            SELECT id, title FROM conversations
            WHERE owner_id = ?
            ORDER BY updated_at DESC
            """,
            (owner_id,)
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
            """
            SELECT id FROM conversations
            WHERE id = ? AND owner_id = ?
            """,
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
            """
            INSERT INTO messages
            (conversation_id, role, content, created_at)
            VALUES (?, ?, ?, ?)
            """,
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
            """
            SELECT role, content FROM messages
            WHERE conversation_id = ?
            ORDER BY id ASC
            """,
            (conversation_id,)
        ).fetchall()
        return [
            {"role": row["role"], "content": row["content"]}
            for row in rows
        ]
    finally:
        db.close()


def load_conversation(owner_id, conversation_id):
    if not valid_conversation(owner_id, conversation_id):
        return []
    return get_messages(conversation_id)


def rename_conversation(owner_id, conversation_id, new_title):
    new_title = (new_title or "").strip()[:60]
    if not new_title:
        return
    db = get_db()
    try:
        db.execute(
            """
            UPDATE conversations SET title = ?
            WHERE id = ? AND owner_id = ?
            """,
            (new_title, conversation_id, owner_id)
        )
        db.commit()
    finally:
        db.close()


def delete_conversation(owner_id, conversation_id):
    db = get_db()
    try:
        db.execute(
            """
            DELETE FROM conversations
            WHERE id = ? AND owner_id = ?
            """,
            (conversation_id, owner_id)
        )
        db.commit()
    finally:
        db.close()


# ============================================================
# SAFE CALCULATOR
# ============================================================

_ALLOWED_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos
}


def safe_math_node(node):
    if isinstance(node, ast.Expression):
        return safe_math_node(node.body)

    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return node.value

    if isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_OPERATORS:
        return _ALLOWED_OPERATORS[type(node.op)](
            safe_math_node(node.operand)
        )

    if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_OPERATORS:
        left = safe_math_node(node.left)
        right = safe_math_node(node.right)

        if isinstance(node.op, ast.Pow):
            if abs(right) > 10 or abs(left) > 100000:
                raise ValueError("Exponent too large.")

        result = _ALLOWED_OPERATORS[type(node.op)](left, right)

        if (
            isinstance(result, complex)
            or not math.isfinite(float(result))
            or abs(result) > 1e100
        ):
            raise ValueError("Result outside supported range.")
        return result

    raise ValueError("Unsupported mathematical expression.")


def quick_calculation(message):
    text = (message or "").strip().lower()
    text = re.sub(
        r"^(what is|calculate|compute|evaluate)\s+",
        "",
        text
    )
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
# GEMINI CONTENT PREPARATION
# ============================================================

def make_contents(history, message, image_path=None):
    contents = []

    for item in history[-CHAT_HISTORY_LIMIT:]:
        role = item.get("role")
        content = item.get("content")
        if role not in ("user", "assistant") or not content:
            continue

        contents.append(
            types.Content(
                role="user" if role == "user" else "model",
                parts=[types.Part.from_text(text=str(content))]
            )
        )

    parts = [types.Part.from_text(text=message or "")]

    if image_path:
        with open(image_path, "rb") as file:
            image_bytes = file.read()

        if len(image_bytes) > 15 * 1024 * 1024:
            raise ValueError("Image is too large. Maximum size is 15 MB.")

        with Image.open(image_path) as image:
            image_format = image.format or "PNG"
            mime = Image.MIME.get(image_format, "image/png")

        parts.append(
            types.Part.from_bytes(data=image_bytes, mime_type=mime)
        )

    contents.append(types.Content(role="user", parts=parts))
    return contents


# ============================================================
# GEMINI RESPONSE GENERATION
# ============================================================

def generate_chat_response(history, message, image_path=None):
    if not client:
        raise RuntimeError(
            "Gemini API is not configured. Check GEMINI_API_KEY in Render."
        )

    numerical = bool(re.search(
        r"\b(calculate|compute|solve|equation|derivative|integral|"
        r"velocity|acceleration|force|energy|pressure|molarity|percentage)\b",
        (message or "").lower()
    ))

    prompt = SYSTEM_PROMPT
    if numerical:
        prompt += "\n\n" + NUMERICAL_PROMPT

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
                logger.info(
                    "Alpha generated %d characters.",
                    len("".join(chunks))
                )
                return

            raise RuntimeError("Gemini returned an empty response.")

        except Exception as exc:
            last_error = exc
            logger.exception("Model %s failed.", model_name)

            if chunks:
                raise RuntimeError(
                    "The response stream stopped unexpectedly."
                ) from exc

    raise RuntimeError(
        "Alpha could not generate a response: " + str(last_error)[:300]
    )


# ============================================================
# CHAT INTERFACE FUNCTIONS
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

    return (
        owner_id,
        gr.update(choices=conversations, value=active_id),
        messages,
        active_id
    )


def create_new_chat(owner_id):
    if not owner_id:
        owner_id = str(uuid.uuid4())

    conversation_id = create_conversation(owner_id)

    return (
        [],
        conversation_id,
        gr.update(
            choices=get_conversations(owner_id),
            value=conversation_id
        ),
        ""
    )


def select_chat(owner_id, conversation_id):
    if not conversation_id:
        return [], None
    messages = load_conversation(owner_id, conversation_id)
    return messages, conversation_id


def rename_chat_action(owner_id, conversation_id, title):
    if conversation_id:
        rename_conversation(owner_id, conversation_id, title)

    return gr.update(
        choices=get_conversations(owner_id),
        value=conversation_id
    )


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

    return (
        messages,
        new_id,
        gr.update(choices=conversations, value=new_id)
    )


# ============================================================
# CHAT SUBMISSION
# ============================================================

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

    yield (
        history,
        "",
        None,
        conversation_id,
        gr.update(
            choices=get_conversations(owner_id),
            value=conversation_id
        )
    )

    quick = quick_calculation(message) if message and not image_path else None

    if quick:
        save_message(conversation_id, "assistant", quick)
        yield (
            get_messages(conversation_id),
            "",
            None,
            conversation_id,
            gr.update(
                choices=get_conversations(owner_id),
                value=conversation_id
            )
        )
        return

    try:
        previous_history = history[:-1]
        final_answer = ""

        for partial in generate_chat_response(
            previous_history,
            display_message,
            image_path
        ):
            final_answer = partial
            temporary_history = history + [
                {"role": "assistant", "content": partial}
            ]

            yield (
                temporary_history,
                "",
                None,
                conversation_id,
                gr.update(
                    choices=get_conversations(owner_id),
                    value=conversation_id
                )
            )

        if not final_answer:
            raise RuntimeError("Alpha received an empty answer.")

        save_message(conversation_id, "assistant", final_answer)

    except Exception as exc:
        logger.exception("Chat request failed.")
        error_message = (
            "⚠️ Alpha encountered an error:\n\n" + str(exc)[:500]
        )
        save_message(conversation_id, "assistant", error_message)

    yield (
        get_messages(conversation_id),
        "",
        None,
        conversation_id,
        gr.update(
            choices=get_conversations(owner_id),
            value=conversation_id
        )
    )


# ============================================================
# IMAGE GENERATION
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
                raise RuntimeError(
                    str(payload.get("errors") or "No image returned.")
                )

            if isinstance(encoded, list):
                image_bytes = bytes(encoded)
            else:
                image_bytes = base64.b64decode(encoded)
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
# AGNES AI VIDEO GENERATION
# ============================================================

def _extract_video_id(payload):
    """Read the video ID from common response layouts."""
    if not isinstance(payload, dict):
        return None

    candidates = [
        payload.get("video_id"),
        payload.get("id")
    ]

    data = payload.get("data")
    if isinstance(data, dict):
        candidates.extend([data.get("video_id"), data.get("id")])

    result = payload.get("result")
    if isinstance(result, dict):
        candidates.extend([result.get("video_id"), result.get("id")])

    for candidate in candidates:
        if candidate:
            return str(candidate)

    return None


def _extract_status(payload):
    if not isinstance(payload, dict):
        return "", None

    status = str(payload.get("status", "")).lower()
    video_url = payload.get("url")

    data = payload.get("data")
    if isinstance(data, dict):
        status = status or str(data.get("status", "")).lower()
        video_url = video_url or data.get("url")

    result = payload.get("result")
    if isinstance(result, dict):
        status = status or str(result.get("status", "")).lower()
        video_url = video_url or result.get("url")

    return status, video_url


def _download_generated_video(video_url):
    """Download the completed MP4 to temporary storage for Gradio."""
    output_dir = Path(tempfile.gettempdir()) / "alpha_generated"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"alpha_video_{uuid.uuid4().hex}.mp4"

    total = 0

    with requests.get(
        video_url,
        stream=True,
        timeout=(30, 120)
    ) as response:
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


def generate_video(prompt, seconds, aspect_ratio):
    """
    Submit a text-to-video job to Agnes, poll until complete,
    then download the finished video for the Gradio player.
    """
    prompt = (prompt or "").strip()

    if not prompt:
        yield "⚠️ Please enter a video description.", None, None
        return

    if len(prompt) > 1500:
        yield "⚠️ Video prompt must be 1,500 characters or fewer.", None, None
        return

    if not AGNES_API_KEY:
        yield (
            "⚠️ Agnes video is not configured. Add AGNES_API_KEY "
            "to the Render environment variables.",
            None,
            None
        )
        return

    try:
        seconds = int(seconds)
    except (TypeError, ValueError):
        yield "⚠️ Choose a valid video duration.", None, None
        return

    if seconds < 4 or seconds > 12:
        yield "⚠️ This model supports video durations from 4 to 12 seconds.", None, None
        return

    allowed_ratios = {"16:9", "9:16", "1:1"}
    if aspect_ratio not in allowed_ratios:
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

    yield "⏳ Sending your video request to Agnes AI...", None, None

    try:
        create_response = requests.post(
            create_url,
            headers=headers,
            json=request_body,
            timeout=60
        )

        if create_response.status_code == 429:
            yield (
                "⚠️ Agnes rate limit reached. Please wait before trying again.",
                None,
                None
            )
            return

        create_response.raise_for_status()

        try:
            create_payload = create_response.json()
        except ValueError as exc:
            raise RuntimeError("Agnes returned an unreadable job response.") from exc

        video_id = _extract_video_id(create_payload)

        if not video_id:
            logger.error("Agnes create response had no video_id: %s", str(create_payload)[:1000])
            raise RuntimeError(
                "Agnes did not return a video_id. Check the Render logs and Agnes API response."
            )

        logger.info("Agnes video job submitted: %s", video_id)
        yield "🎬 Video job created. Alpha is waiting for the result...", None, None

        poll_url = f"{AGNES_BASE_URL}/agnesapi"
        deadline = time.monotonic() + VIDEO_MAX_WAIT_SECONDS
        last_status = ""

        while time.monotonic() < deadline:
            time.sleep(VIDEO_POLL_INTERVAL)

            poll_response = requests.get(
                poll_url,
                headers={"Authorization": f"Bearer {AGNES_API_KEY}"},
                params={
                    "video_id": video_id,
                    "model_name": AGNES_VIDEO_MODEL
                },
                timeout=40
            )

            if poll_response.status_code == 429:
                yield "⏳ Agnes is rate-limiting status checks. Waiting...", None, None
                time.sleep(VIDEO_POLL_INTERVAL)
                continue

            poll_response.raise_for_status()

            try:
                poll_payload = poll_response.json()
            except ValueError as exc:
                raise RuntimeError("Agnes returned an unreadable status response.") from exc

            status, video_url = _extract_status(poll_payload)

            if status != last_status:
                logger.info("Agnes video status: %s", status or "unknown")
                last_status = status

            if status in {"completed", "complete", "success", "succeeded"}:
                if not video_url:
                    raise RuntimeError(
                        "Agnes marked the job complete but did not return a video URL."
                    )

                yield "⬇️ Video generated. Downloading it for playback...", None, None
                video_path = _download_generated_video(video_url)
                yield "✅ Video generated successfully!", video_path, video_path
                return

            if status in {"failed", "error", "cancelled", "canceled"}:
                error_text = ""
                if isinstance(poll_payload, dict):
                    error_text = str(
                        poll_payload.get("error")
                        or poll_payload.get("message")
                        or ""
                    )
                raise RuntimeError(
                    "Agnes video generation failed. " + error_text[:300]
                )

            yield (
                f"⏳ Video is processing with Agnes AI. Status: {status or 'processing'}",
                None,
                None
            )

        raise TimeoutError(
            "Video generation is taking longer than 10 minutes. "
            "The job may still be processing at Agnes."
        )

    except requests.HTTPError as exc:
        response_text = ""
        if exc.response is not None:
            response_text = (exc.response.text or "")[:350]
        logger.exception("Agnes HTTP request failed.")
        yield (
            f"⚠️ Agnes API error: {exc}. {response_text}",
            None,
            None
        )

    except Exception as exc:
        logger.exception("Video generation failed.")
        yield f"⚠️ Video generation failed: {str(exc)[:450]}", None, None


# ============================================================
# CUSTOM DESIGN
# ============================================================

CUSTOM_CSS = """
.gradio-container {
    max-width: 1250px !important;
    margin: auto !important;
}
#alpha-title {
    text-align: center;
    margin-bottom: 0;
}
#alpha-subtitle {
    text-align: center;
    opacity: .75;
}
#chatbot {
    border-radius: 14px;
}
"""


# ============================================================
# GRADIO INTERFACE
# ============================================================

with gr.Blocks(title="Alpha AI — Think Beyond Limits") as demo:

    # Ordinary Gradio session state. This ID is retained only
    # for the current browser session, not as a permanent login.
    browser_owner = gr.State(value=str(uuid.uuid4()))
    active_chat = gr.State(None)

    gr.Markdown("# 🚀 Alpha AI", elem_id="alpha-title")
    gr.Markdown("### Think Beyond Limits", elem_id="alpha-subtitle")

    with gr.Tabs():

        # ----------------------------------------------------
        # CHAT TAB
        # ----------------------------------------------------

        with gr.Tab("💬 Chat"):
            with gr.Row():
                with gr.Column(scale=1):
                    gr.Markdown("### 💬 Your conversations")

                    chat_selector = gr.Dropdown(
                        label="Chat history",
                        choices=[],
                        value=None
                    )

                    new_chat_btn = gr.Button(
                        "➕ New Chat",
                        variant="primary"
                    )

                    rename_box = gr.Textbox(
                        label="New chat title",
                        placeholder="Enter a title..."
                    )

                    rename_btn = gr.Button("✏️ Rename Chat")
                    delete_btn = gr.Button(
                        "🗑️ Delete Chat",
                        variant="stop"
                    )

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

        # ----------------------------------------------------
        # IMAGE GENERATION TAB
        # ----------------------------------------------------

        with gr.Tab("🎨 Generate Image"):
            gr.Markdown("Create images using Cloudflare FLUX.")

            image_prompt = gr.Textbox(
                label="Image description",
                placeholder="A futuristic city on Mars...",
                lines=3
            )

            image_steps = gr.Slider(
                minimum=4,
                maximum=8,
                value=4,
                step=1,
                label="Generation steps"
            )

            image_btn = gr.Button(
                "✨ Generate Image",
                variant="primary"
            )

            generated_image = gr.Image(
                label="Generated image",
                type="filepath"
            )

            image_file = gr.File(label="Download image")

            image_btn.click(
                generate_image,
                inputs=[image_prompt, image_steps],
                outputs=[generated_image, image_file],
                concurrency_limit=1,
                concurrency_id="alpha_image"
            )

        # ----------------------------------------------------
        # VIDEO GENERATION TAB
        # ----------------------------------------------------

        with gr.Tab("🎬 Generate Video"):
            gr.Markdown(
                """
                ### Create a video with Agnes AI

                Enter a text prompt and Alpha will submit it to Agnes,
                wait for completion, and show the finished video.

                **Current engine settings:** Agnes Video 2.5 Flash · 720P.
                """
            )

            video_prompt = gr.Textbox(
                label="Video description",
                placeholder=(
                    "A cinematic view of a futuristic city on Mars, "
                    "with spacecraft flying above the skyline..."
                ),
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

            video_btn = gr.Button(
                "🎥 Generate Video",
                variant="primary"
            )

            video_status = gr.Markdown(
                "Video status will appear here."
            )

            generated_video = gr.Video(
                label="Generated video"
            )

            video_file = gr.File(
                label="Download video"
            )

            video_btn.click(
                generate_video,
                inputs=[
                    video_prompt,
                    video_duration,
                    video_aspect_ratio
                ],
                outputs=[
                    video_status,
                    generated_video,
                    video_file
                ],
                concurrency_limit=1,
                concurrency_id="alpha_video"
            )

    # ========================================================
    # INITIALIZE APP
    # ========================================================

    demo.load(
        initialize_app,
        inputs=[browser_owner],
        outputs=[
            browser_owner,
            chat_selector,
            chatbot,
            active_chat
        ]
    )

    # ========================================================
    # NEW CHAT
    # ========================================================

    new_chat_btn.click(
        create_new_chat,
        inputs=[browser_owner],
        outputs=[
            chatbot,
            active_chat,
            chat_selector,
            rename_box
        ]
    )

    # ========================================================
    # SELECT CHAT
    # ========================================================

    chat_selector.change(
        select_chat,
        inputs=[browser_owner, chat_selector],
        outputs=[chatbot, active_chat]
    )

    # ========================================================
    # RENAME CHAT
    # ========================================================

    rename_btn.click(
        rename_chat_action,
        inputs=[browser_owner, active_chat, rename_box],
        outputs=[chat_selector]
    )

    # ========================================================
    # DELETE CHAT
    # ========================================================

    delete_btn.click(
        delete_chat_action,
        inputs=[browser_owner, active_chat],
        outputs=[
            chatbot,
            active_chat,
            chat_selector
        ]
    )

    # ========================================================
    # SEND MESSAGE
    # ========================================================

    send_btn.click(
        chat_submit,
        inputs=[
            message_box,
            image_upload,
            browser_owner,
            active_chat
        ],
        outputs=[
            chatbot,
            message_box,
            image_upload,
            active_chat,
            chat_selector
        ],
        concurrency_limit=1,
        concurrency_id="alpha_chat"
    )

    # ========================================================
    # ENTER TO SEND
    # ========================================================

    message_box.submit(
        chat_submit,
        inputs=[
            message_box,
            image_upload,
            browser_owner,
            active_chat
        ],
        outputs=[
            chatbot,
            message_box,
            image_upload,
            active_chat,
            chat_selector
        ],
        concurrency_limit=1,
        concurrency_id="alpha_chat"
    )

    gr.Markdown("🔐 Alpha AI · Think Beyond Limits")


# ============================================================
# START SERVER
# ============================================================

if __name__ == "__main__":
    demo.queue(
        default_concurrency_limit=2
    ).launch(
        server_name="0.0.0.0",
        server_port=PORT,
        show_error=True,
        theme=gr.themes.Soft(
            primary_hue="blue",
            secondary_hue="purple"
        ),
        css=CUSTOM_CSS
    )
