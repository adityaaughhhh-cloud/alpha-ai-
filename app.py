import os
import re
import ast
import math
import time
import uuid
import sqlite3
import logging
import tempfile
import textwrap
import io
import base64

from pathlib import Path
from urllib.parse import urlparse

import gradio as gr
import requests

from PIL import Image, ImageDraw, ImageFont, ImageOps
from google import genai
from google.genai import types


# ============================================================
# ALPHA AI
# THINK BEYOND LIMITS
# ============================================================

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("alpha_ai")

APP_NAME = "Alpha AI"
PORT = int(os.getenv("PORT", "10000"))

# RESPONSE TOKEN SETTINGS
MIN_OUTPUT_TOKENS = 500
NORMAL_OUTPUT_TOKENS = 1076
MAX_OUTPUT_TOKENS = 2098

# GEMINI
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
GEMINI_BACKUP_MODEL = os.getenv(
    "GEMINI_BACKUP_MODEL",
    "gemini-3.5-flash-lite"
)

# CLOUDFLARE
CLOUDFLARE_API_TOKEN = os.getenv("CLOUDFLARE_API_TOKEN", "")
CLOUDFLARE_ACCOUNT_ID = os.getenv("CLOUDFLARE_ACCOUNT_ID", "")

IMAGE_MODEL = os.getenv(
    "IMAGE_MODEL",
    "@cf/black-forest-labs/flux-1-schnell"
)

# MAGIC HOUR
MAGIC_HOUR_API_KEY = os.getenv("MAGIC_HOUR_API_KEY", "")
MAGIC_HOUR_BASE_URL = "https://api.magichour.ai"

MAGIC_HOUR_VIDEO_MODEL = os.getenv(
    "MAGIC_HOUR_VIDEO_MODEL",
    "ltx-2.5"
)

MAGIC_HOUR_VIDEO_RESOLUTION = os.getenv(
    "MAGIC_HOUR_VIDEO_RESOLUTION",
    "480p"
)

# DATABASE
DATABASE_PATH = os.getenv(
    "DATABASE_PATH",
    "alpha_data/alpha.db"
)

# OPENVERSE
OPENVERSE_API = "https://api.openverse.org/v1/images/"

# STORAGE
IMAGE_FOLDER = Path(tempfile.gettempdir()) / "alpha_visuals"
IMAGE_FOLDER.mkdir(parents=True, exist_ok=True)

VIDEO_FOLDER = Path("/tmp/alpha_generated")
VIDEO_FOLDER.mkdir(parents=True, exist_ok=True)

Path(DATABASE_PATH).parent.mkdir(parents=True, exist_ok=True)

gemini_client = (
    genai.Client(api_key=GEMINI_API_KEY)
    if GEMINI_API_KEY else None
)


# ============================================================
# DATABASE
# ============================================================

def get_db():
    connection = sqlite3.connect(
        DATABASE_PATH,
        timeout=30
    )
    connection.row_factory = sqlite3.Row
    return connection


def initialize_database():

    with get_db() as db:

        db.execute("""
            CREATE TABLE IF NOT EXISTS conversations (
                id TEXT PRIMARY KEY,
                owner TEXT NOT NULL,
                title TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)

        db.execute("""
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                conversation_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)

        db.execute("""
            CREATE TABLE IF NOT EXISTS video_projects (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                owner TEXT NOT NULL,
                project_id TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)


initialize_database()


# ============================================================
# CONVERSATION MANAGEMENT
# ============================================================

def create_conversation(owner):

    conversation_id = str(uuid.uuid4())

    with get_db() as db:
        db.execute(
            """
            INSERT INTO conversations (id, owner, title)
            VALUES (?, ?, ?)
            """,
            (conversation_id, owner, "New conversation")
        )

    return conversation_id


def get_conversations(owner):

    with get_db() as db:

        rows = db.execute(
            """
            SELECT id, title
            FROM conversations
            WHERE owner = ?
            ORDER BY created_at DESC
            """,
            (owner,)
        ).fetchall()

    return [
        (row["title"], row["id"])
        for row in rows
    ]


def save_message(conversation_id, role, content):

    with get_db() as db:

        db.execute(
            """
            INSERT INTO messages
            (conversation_id, role, content)
            VALUES (?, ?, ?)
            """,
            (conversation_id, role, content)
        )


def load_messages(conversation_id):

    with get_db() as db:

        rows = db.execute(
            """
            SELECT role, content
            FROM messages
            WHERE conversation_id = ?
            ORDER BY id
            """,
            (conversation_id,)
        ).fetchall()

    return [
        {
            "role": row["role"],
            "content": row["content"]
        }
        for row in rows
    ]


def rename_conversation(conversation_id, title):

    with get_db() as db:

        db.execute(
            """
            UPDATE conversations
            SET title = ?
            WHERE id = ?
            """,
            (title[:80], conversation_id)
        )


def delete_conversation(conversation_id):

    with get_db() as db:

        db.execute(
            "DELETE FROM messages WHERE conversation_id = ?",
            (conversation_id,)
        )

        db.execute(
            "DELETE FROM conversations WHERE id = ?",
            (conversation_id,)
        )


# ============================================================
# SAFE CALCULATOR
# ============================================================

ALLOWED_OPERATORS = {
    ast.Add: lambda a, b: a + b,
    ast.Sub: lambda a, b: a - b,
    ast.Mult: lambda a, b: a * b,
    ast.Div: lambda a, b: a / b,
    ast.Pow: lambda a, b: a ** b,
    ast.Mod: lambda a, b: a % b,
    ast.USub: lambda a: -a,
    ast.UAdd: lambda a: +a,
}


def calculate_expression(expression):

    try:

        tree = ast.parse(expression, mode="eval")

        def evaluate(node):

            if isinstance(node, ast.Expression):
                return evaluate(node.body)

            if isinstance(node, ast.Constant):

                if isinstance(node.value, (int, float)):
                    return node.value

                raise ValueError("Invalid number")

            if isinstance(node, ast.BinOp):

                operator_type = type(node.op)

                if operator_type not in ALLOWED_OPERATORS:
                    raise ValueError("Unsupported operator")

                left = evaluate(node.left)
                right = evaluate(node.right)

                if operator_type == ast.Pow and abs(right) > 100:
                    raise ValueError("Exponent too large")

                result = ALLOWED_OPERATORS[operator_type](
                    left,
                    right
                )

                if isinstance(result, complex):
                    raise ValueError("Complex results are unsupported")

                return result

            if isinstance(node, ast.UnaryOp):

                operator_type = type(node.op)

                if operator_type not in ALLOWED_OPERATORS:
                    raise ValueError("Unsupported operator")

                return ALLOWED_OPERATORS[operator_type](
                    evaluate(node.operand)
                )

            raise ValueError("Invalid expression")

        result = evaluate(tree)

        if not math.isfinite(float(result)):
            raise ValueError("Result is not finite")

        return str(result)

    except Exception:
        return None


# ============================================================
# RESPONSE TOKEN MANAGEMENT
# ============================================================

def get_token_limit(message):

    text = (message or "").lower().strip()

    short_messages = [
        "hi",
        "hello",
        "hey",
        "thanks",
        "thank you",
        "good morning",
        "good night"
    ]

    if text in short_messages:
        return 256

    complex_words = [
        "comprehensive",
        "deeply",
        "advanced",
        "step by step",
        "derive",
        "proof",
        "in detail",
        "compare",
        "analyze",
        "analyse",
        "research"
    ]

    if any(word in text for word in complex_words):
        return MAX_OUTPUT_TOKENS

    return NORMAL_OUTPUT_TOKENS


# ============================================================
# VISUAL ROUTING
# ============================================================

FUTURE_INTENT = re.compile(
    r"\b(future|futuristic|in 2050|in 2100|in 2200|"
    r"century|what will .* look like|imagine|concept art|"
    r"make an ai image|generate an image)\b",
    re.IGNORECASE
)

NON_VISUAL_INTENT = re.compile(
    r"^\s*(hi|hello|hey|thanks|thank you|"
    r"good morning|good night)\s*[!.?]*$",
    re.IGNORECASE
)

DIAGRAM_INTENT = re.compile(
    r"\b(explain|describe|how does|how do|"
    r"what is|what are|structure|working|"
    r"process|cycle|parts of|diagram|"
    r"photosynthesis|water cycle|solar system|"
    r"human heart|human body|brain|lungs|"
    r"atom|molecule|cell|electricity|"
    r"gravity|magnetism|volcano|ecosystem|"
    r"jupiter|planet|galaxy|neuron|"
    r"circulatory system|respiratory system)\b",
    re.IGNORECASE
)

SEARCH_IMAGE_INTENT = re.compile(
    r"\b(find|search|show|display|get)\b.{0,50}"
    r"\b(images?|photos?|pictures?)\b|"
    r"\b(images?|photos?|pictures?)\b.{0,50}"
    r"\b(of|for|about)\b",
    re.IGNORECASE
)

VISUAL_TOPIC_WORDS = {
    "jupiter", "saturn", "mars", "earth",
    "venus", "mercury", "neptune", "uranus",
    "sun", "moon", "solar", "planet", "planets",
    "space", "galaxy", "nebula", "star", "stars",
    "blackhole", "atom", "molecule", "cell",
    "heart", "brain", "lungs", "photosynthesis",
    "gravity", "volcano", "ocean", "dinosaur",
    "fossil", "electricity", "magnet", "magnetism",
    "evolution", "ecosystem", "water", "cycle",
    "neuron", "bacteria", "fungus", "fungi",
    "mitochondria", "chloroplast", "solar-system"
}


def should_make_visuals(message):

    message = (message or "").strip()

    if not message:
        return False

    if NON_VISUAL_INTENT.match(message):
        return False

    if calculate_expression(message) is not None:
        return False

    words = re.findall(
        r"[a-zA-Z]+",
        message.lower()
    )

    if not words:
        return False

    if len(words) == 1 and words[0] in VISUAL_TOPIC_WORDS:
        return True

    if SEARCH_IMAGE_INTENT.search(message):
        return True

    if DIAGRAM_INTENT.search(message):
        return True

    return False


def should_generate_ai_image(message):

    return bool(
        FUTURE_INTENT.search(message or "")
    )


def image_search_query(message):

    query = (message or "").strip()

    query = re.sub(
        r"^(please\s+)?(tell me about|what is|explain|"
        r"describe|show me|find|search for|search|"
        r"images of|photos of)\s+",
        "",
        query,
        flags=re.IGNORECASE
    )

    query = re.sub(
        r"[?.!,]+$",
        "",
        query
    ).strip()

    return query[:160] or (message or "")[:160]


# ============================================================
# GEMINI CHAT
# ============================================================

def stream_chat_response(history, message):

    if not gemini_client:
        yield "Gemini API key is not configured."
        return

    calculator_result = calculate_expression(
        message.strip()
    )

    if calculator_result is not None:
        yield f"**Answer:** {calculator_result}"
        return

    contents = []

    for item in history[-6:]:

        role = item.get("role")
        content = item.get("content", "")

        if isinstance(content, str):

            if role == "user":

                contents.append(
                    types.Content(
                        role="user",
                        parts=[
                            types.Part(text=content)
                        ]
                    )
                )

            elif role == "assistant":

                contents.append(
                    types.Content(
                        role="model",
                        parts=[
                            types.Part(text=content)
                        ]
                    )
                )

    contents.append(
        types.Content(
            role="user",
            parts=[
                types.Part(text=message)
            ]
        )
    )

    visual_request = should_make_visuals(message)

    instruction = """
You are Alpha AI.

Your tagline is THINK BEYOND LIMITS.

RESPONSE LENGTH:
- Aim for at least 500 tokens for normal educational answers
  when the topic genuinely requires detailed explanation.
- Aim for approximately 1,076 tokens for ordinary detailed questions.
- For complex questions, provide a comprehensive answer.
- Never exceed the output-token limit supplied by the application.
- Do not add unnecessary information just to increase length.
- Short greetings and simple calculations should remain short.

ANSWER QUALITY:
- Give accurate and useful answers.
- Use simple English when possible.
- Explain difficult ideas clearly.
- Use headings and bullet points where appropriate.
- Give examples when useful.
- Avoid repeating information.
- Never invent facts or sources.

EDUCATIONAL ANSWERS:
- Explain scientific topics accurately.
- Explain processes in logical order.
- Include important terminology.
- Explain diagrams and their labels when relevant.

VISUAL ANSWERS:
- Relevant educational, scientific, geographical and technical
  topics can receive automatic visuals.
- Do not request visuals for greetings or ordinary casual chat.
- Do not claim to have displayed an image yourself.
- The application separately inserts images and diagrams.

IDENTITY:
You are Alpha AI, not another AI assistant.
"""

    if visual_request:
        instruction += """
For this educational topic, structure the answer so that
relevant illustrations can be inserted between paragraphs.
"""

    config = types.GenerateContentConfig(
        max_output_tokens=get_token_limit(message),
        temperature=0.3,
        system_instruction=instruction
    )

    for model in (
        GEMINI_MODEL,
        GEMINI_BACKUP_MODEL
    ):

        try:

            pieces = []

            for chunk in gemini_client.models.generate_content_stream(
                model=model,
                contents=contents,
                config=config
            ):

                chunk_text = getattr(
                    chunk,
                    "text",
                    None
                )

                if chunk_text:

                    pieces.append(chunk_text)

                    yield "".join(pieces)

            if pieces:
                return

            yield "No response received."
            return

        except Exception as error:

            logger.warning(
                "Gemini model %s failed: %s",
                model,
                type(error).__name__
            )

            if model == GEMINI_BACKUP_MODEL:

                logger.exception(
                    "Gemini backup model failed"
                )

                yield (
                    "Alpha AI could not generate a response. "
                    "Please try again later."
                )

                return


# ============================================================
# OPENVERSE IMAGE SEARCH
# ============================================================

def search_images(query, limit=3):

    try:

        response = requests.get(
            OPENVERSE_API,
            params={
                "q": query[:180],
                "page_size": min(max(int(limit), 1), 3),
                "mature": "false"
            },
            headers={
                "User-Agent": "AlphaAI/1.0"
            },
            timeout=4
        )

        response.raise_for_status()

        results = response.json().get(
            "results",
            []
        )

        usable = []

        for item in results:

            image_url = (
                item.get("thumbnail")
                or item.get("url")
            )

            if not image_url:
                continue

            usable.append({
                "image_url": image_url,
                "title": item.get("title") or "Untitled image",
                "creator": item.get("creator") or "Creator not listed",
                "license": item.get("license") or "Licence not listed",
                "license_url": item.get("license_url") or "",
                "source_url": item.get("foreign_landing_url") or ""
            })

        return usable[:limit]

    except Exception as error:

        logger.warning(
            "Openverse search failed: %s",
            error
        )

        return []


def download_openverse_image(item):

    try:

        parsed = urlparse(item["image_url"])

        if parsed.scheme != "https":
            return None

        response = requests.get(
            item["image_url"],
            headers={
                "User-Agent": "AlphaAI/1.0"
            },
            timeout=4,
            stream=True
        )

        response.raise_for_status()

        content_type = response.headers.get(
            "Content-Type",
            ""
        ).lower()

        if not content_type.startswith("image/"):
            return None

        content = response.content

        if not content or len(content) > 12 * 1024 * 1024:
            return None

        path = IMAGE_FOLDER / (
            f"openverse_{uuid.uuid4().hex}.jpg"
        )

        with Image.open(io.BytesIO(content)) as source:

            image = ImageOps.exif_transpose(
                source
            ).convert("RGB")

            image.thumbnail((1100, 800))

            image.save(
                path,
                "JPEG",
                quality=88,
                optimize=True
            )

        return str(path)

    except Exception as error:

        logger.info(
            "Openverse image unavailable: %s",
            error
        )

        return None


# ============================================================
# THREE-IMAGE COLLAGE
# ============================================================

def merge_three_images(image_paths, output_path=None):

    paths = [
        path
        for path in image_paths
        if path and Path(path).exists()
    ]

    if len(paths) < 2:
        return None

    paths = paths[:3]

    canvas_width = 1200
    canvas_height = 470

    panel_width = canvas_width // len(paths)

    canvas = Image.new(
        "RGB",
        (canvas_width, canvas_height),
        "white"
    )

    draw = ImageDraw.Draw(canvas)

    try:
        font = ImageFont.truetype(
            "DejaVuSans.ttf",
            20
        )
    except Exception:
        font = ImageFont.load_default()

    for index, path in enumerate(paths):

        try:

            with Image.open(path) as source:

                image = ImageOps.fit(
                    source.convert("RGB"),
                    (panel_width - 16, 390)
                )

            x = index * panel_width + 8

            canvas.paste(
                image,
                (x, 8)
            )

            draw.text(
                (x + 4, 410),
                f"Image {index + 1}",
                fill="black",
                font=font
            )

        except Exception:
            continue

    output_path = output_path or (
        IMAGE_FOLDER /
        f"alpha_collage_{uuid.uuid4().hex}.jpg"
    )

    canvas.save(
        output_path,
        "JPEG",
        quality=88
    )

    return str(output_path)


# ============================================================
# EDUCATIONAL CONCEPT DIAGRAM
# ============================================================

def generate_diagram(topic):

    width = 1200
    height = 720

    image = Image.new(
        "RGB",
        (width, height),
        "#f5f8ff"
    )

    draw = ImageDraw.Draw(image)

    try:

        title_font = ImageFont.truetype(
            "DejaVuSans-Bold.ttf",
            42
        )

        box_font = ImageFont.truetype(
            "DejaVuSans.ttf",
            25
        )

        small_font = ImageFont.truetype(
            "DejaVuSans.ttf",
            19
        )

    except Exception:

        title_font = ImageFont.load_default()
        box_font = title_font
        small_font = title_font

    title = (topic or "Topic").strip()[:65]

    draw.text(
        (50, 35),
        f"{title}: concept overview",
        fill="#14213d",
        font=title_font
    )

    boxes = [
        (
            70, 170, 410, 315,
            "KEY IDEA",
            "What the topic means"
        ),
        (
            790, 170, 1130, 315,
            "STRUCTURE",
            "Main parts or components"
        ),
        (
            70, 470, 410, 615,
            "PROCESS",
            "How it works or changes"
        ),
        (
            790, 470, 1130, 615,
            "IMPORTANCE",
            "Why it matters"
        )
    ]

    connections = [
        (410, 242, 520, 325),
        (790, 242, 680, 325),
        (410, 542, 520, 390),
        (790, 542, 680, 390)
    ]

    for connection in connections:

        draw.line(
            connection,
            fill="#607d9b",
            width=6
        )

    draw.rounded_rectangle(
        (475, 275, 725, 425),
        radius=28,
        fill="#dceafe",
        outline="#285a9f",
        width=5
    )

    draw.multiline_text(
        (600, 350),
        textwrap.fill(title, width=17),
        fill="#14213d",
        font=box_font,
        anchor="mm",
        align="center",
        spacing=8
    )

    for x1, y1, x2, y2, heading, description in boxes:

        draw.rounded_rectangle(
            (x1, y1, x2, y2),
            radius=22,
            fill="white",
            outline="#8aa7c7",
            width=4
        )

        draw.text(
            (x1 + 22, y1 + 24),
            heading,
            fill="#174a7e",
            font=box_font
        )

        draw.multiline_text(
            (x1 + 22, y1 + 75),
            textwrap.fill(description, width=25),
            fill="#27364b",
            font=small_font,
            spacing=7
        )

    draw.text(
        (50, 675),
        "General concept map — not a precision scientific schematic.",
        fill="#555555",
        font=small_font
    )

    output_path = IMAGE_FOLDER / (
        f"alpha_diagram_{uuid.uuid4().hex}.png"
    )

    image.save(
        output_path,
        "PNG"
    )

    return str(output_path)


# ============================================================
# CLOUDFLARE FLUX IMAGE GENERATION
# ============================================================

def generate_image(prompt):

    if not CLOUDFLARE_API_TOKEN or not CLOUDFLARE_ACCOUNT_ID:

        raise RuntimeError(
            "Cloudflare image generation is not configured."
        )

    endpoint = (
        "https://api.cloudflare.com/client/v4/accounts/"
        f"{CLOUDFLARE_ACCOUNT_ID}/ai/run/{IMAGE_MODEL}"
    )

    response = requests.post(
        endpoint,
        headers={
            "Authorization": f"Bearer {CLOUDFLARE_API_TOKEN}",
            "Content-Type": "application/json"
        },
        json={
            "prompt": prompt.strip()
        },
        timeout=180
    )

    response.raise_for_status()

    content_type = response.headers.get(
        "Content-Type",
        ""
    ).lower()

    if "image" in content_type:

        image_bytes = response.content

    else:

        result = response.json()

        image_data = result.get(
            "result",
            {}
        ).get("image")

        if not image_data:
            raise RuntimeError(
                "Cloudflare did not return an image."
            )

        image_bytes = base64.b64decode(
            image_data
        )

    output_path = IMAGE_FOLDER / (
        f"alpha_flux_{uuid.uuid4().hex}.png"
    )

    output_path.write_bytes(
        image_bytes
    )

    return str(output_path)


# ============================================================
# INLINE VISUAL ANSWERS
# ============================================================

def build_inline_answer(message, answer):

    if not should_make_visuals(message):

        return answer, "No additional visuals needed."

    query = image_search_query(message)

    results = search_images(
        query,
        limit=3
    )

    paragraphs = [
        part.strip()
        for part in re.split(
            r"\n\s*\n",
            answer.strip()
        )
        if part.strip()
    ]

    if len(paragraphs) < 2:

        sentences = re.split(
            r"(?<=[.!?])\s+",
            answer.strip()
        )

        if len(sentences) >= 4:

            cut1 = max(
                1,
                len(sentences) // 3
            )

            cut2 = max(
                cut1 + 1,
                (2 * len(sentences)) // 3
            )

            paragraphs = [
                " ".join(sentences[:cut1]),
                " ".join(sentences[cut1:cut2]),
                " ".join(sentences[cut2:])
            ]

    content_parts = []
    downloaded = []

    for index, paragraph in enumerate(paragraphs):

        content_parts.append(paragraph)

        insert_image_here = (
            index == 0
            or (
                index == 2
                and len(results) > 1
            )
        )

        if not insert_image_here:
            continue

        result_index = len(downloaded)

        if result_index >= len(results):
            continue

        item = results[result_index]

        image_path = download_openverse_image(
            item
        )

        if not image_path:
            continue

        downloaded.append(image_path)

        content_parts.append(
            gr.Image(
                value=image_path,
                label=item["title"],
                show_label=True,
                container=False,
                height=300,
                interactive=False
            )
        )

        credit = (
            f"**Image credit:** {item['title']}  \n"
            f"Creator: {item['creator']}  \n"
            f"Licence: {item['license']}"
        )

        if item.get("source_url"):

            credit += (
                f"  \n[View original image]"
                f"({item['source_url']})"
            )

        if item.get("license_url"):

            credit += (
                f" · [Licence details]"
                f"({item['license_url']})"
            )

        content_parts.append(credit)

    # COLLAGE

    if len(downloaded) >= 2:

        collage_path = merge_three_images(
            downloaded[:3]
        )

        if collage_path:

            content_parts.append(
                "**Combined image comparison:**"
            )

            content_parts.append(
                gr.Image(
                    value=collage_path,
                    label="Combined image collage",
                    show_label=True,
                    container=False,
                    height=300,
                    interactive=False
                )
            )

    # AUTOMATIC EDUCATIONAL DIAGRAM

    if DIAGRAM_INTENT.search(message):

        diagram_path = generate_diagram(
            image_search_query(message)
        )

        content_parts.append(
            "**Educational concept overview:**"
        )

        content_parts.append(
            gr.Image(
                value=diagram_path,
                label="Educational concept diagram",
                show_label=True,
                container=False,
                height=300,
                interactive=False
            )
        )

    # FUTURISTIC AI IMAGE

    if should_generate_ai_image(message):

        try:

            flux_path = generate_image(
                "Create a clear, high-quality conceptual "
                "illustration for: "
                + message.strip()
                + ". Do not add text, labels, logos or watermarks."
            )

            content_parts.append(
                "**AI-generated conceptual illustration:**"
            )

            content_parts.append(
                gr.Image(
                    value=flux_path,
                    label="AI-generated illustration",
                    show_label=True,
                    container=False,
                    height=300,
                    interactive=False
                )
            )

        except Exception as error:

            logger.warning(
                "Optional FLUX image failed: %s",
                error
            )

            content_parts.append(
                "AI illustration was skipped because "
                "image generation was unavailable."
            )

    if not downloaded and len(content_parts) == len(paragraphs):

        return answer, (
            "Text answer ready. No suitable openly licensed "
            "images could be loaded."
        )

    return content_parts, (
        f"Visual answer ready. Embedded "
        f"{len(downloaded)} sourced image(s) "
        "inside the answer."
    )


# ============================================================
# MAGIC HOUR VIDEO GENERATION
# ============================================================

def magic_headers():

    if not MAGIC_HOUR_API_KEY:

        raise RuntimeError(
            "Magic Hour API key is not configured."
        )

    return {
        "Authorization": f"Bearer {MAGIC_HOUR_API_KEY}",
        "Content-Type": "application/json"
    }


def magic_request(method, endpoint, **kwargs):

    response = requests.request(
        method,
        MAGIC_HOUR_BASE_URL + endpoint,
        headers=magic_headers(),
        timeout=90,
        **kwargs
    )

    if not response.ok:

        try:

            data = response.json()

            message = data.get(
                "message",
                response.text[:500]
            )

        except Exception:

            message = response.text[:500]

        raise RuntimeError(
            f"Magic Hour HTTP {response.status_code}: {message}"
        )

    return response.json()


def magic_upload_image(image_path):

    if not image_path:
        return None

    extension = (
        Path(image_path)
        .suffix
        .lower()
        .replace(".", "")
    )

    if extension not in (
        "jpg",
        "jpeg",
        "png",
        "webp"
    ):
        extension = "png"

    result = magic_request(
        "POST",
        "/v1/files/upload-urls",
        json={
            "items": [
                {
                    "type": "image",
                    "extension": extension
                }
            ]
        }
    )

    items = result.get("items", [])

    if not items:

        raise RuntimeError(
            "Magic Hour did not return an upload URL."
        )

    upload_url = items[0]["upload_url"]
    file_path = items[0]["file_path"]

    content_type = (
        "image/jpeg"
        if extension in ("jpg", "jpeg")
        else f"image/{extension}"
    )

    with open(image_path, "rb") as file:

        upload_response = requests.put(
            upload_url,
            data=file,
            headers={
                "Content-Type": content_type
            },
            timeout=120
        )

    upload_response.raise_for_status()

    return file_path


def create_magic_video(
    prompt,
    seconds=5,
    mode="Text to Video",
    image_path=None,
    resolution=None
):

    if not prompt or not prompt.strip():

        raise RuntimeError(
            "Please enter a video prompt."
        )

    seconds = int(seconds)

    if seconds < 1 or seconds > 10:

        raise RuntimeError(
            "Choose a duration between 1 and 10 seconds."
        )

    resolution = (
        resolution
        or MAGIC_HOUR_VIDEO_RESOLUTION
    )

    payload = {
        "name": "Alpha AI Video",
        "end_seconds": seconds,
        "model": MAGIC_HOUR_VIDEO_MODEL,
        "resolution": resolution,
        "audio": False,
        "style": {
            "prompt": prompt.strip()
        }
    }

    if mode == "Image to Video":

        if not image_path:

            raise RuntimeError(
                "Upload an image for image-to-video generation."
            )

        payload["assets"] = {
            "image_file_path": magic_upload_image(
                image_path
            )
        }

        endpoint = "/v1/image-to-video"

    else:

        endpoint = "/v1/text-to-video"

    result = magic_request(
        "POST",
        endpoint,
        json=payload
    )

    project_id = (
        result.get("id")
        or result.get("project_id")
    )

    if not project_id:

        raise RuntimeError(
            "Magic Hour did not return a project ID."
        )

    return project_id


def save_video_project(owner, project_id):

    with get_db() as db:

        db.execute(
            """
            INSERT INTO video_projects
            (owner, project_id)
            VALUES (?, ?)
            """,
            (owner, project_id)
        )


def get_magic_video_status(project_id):

    if not project_id:

        raise RuntimeError(
            "Project ID is missing."
        )

    return magic_request(
        "GET",
        f"/v1/video-projects/{project_id}"
    )


def download_magic_video(video_url):

    if not video_url:

        raise RuntimeError(
            "Video download URL is missing."
        )

    response = requests.get(
        video_url,
        timeout=300,
        stream=True
    )

    response.raise_for_status()

    output_path = VIDEO_FOLDER / (
        f"alpha_video_{uuid.uuid4().hex}.mp4"
    )

    with open(output_path, "wb") as file:

        for chunk in response.iter_content(
            chunk_size=1024 * 1024
        ):

            if chunk:
                file.write(chunk)

    if (
        not output_path.exists()
        or output_path.stat().st_size == 0
    ):

        raise RuntimeError(
            "Downloaded video file is empty."
        )

    return str(output_path)


def wait_for_magic_video(
    project_id,
    max_attempts=90,
    interval=10
):

    for _ in range(max_attempts):

        project = get_magic_video_status(
            project_id
        )

        status = str(
            project.get("status", "unknown")
        ).lower()

        logger.info(
            "Magic Hour project status: %s",
            status
        )

        if status in (
            "complete",
            "completed"
        ):

            downloads = project.get(
                "downloads",
                []
            )

            if not downloads:

                raise RuntimeError(
                    "Video completed but no download was returned."
                )

            return download_magic_video(
                downloads[0].get("url")
            )

        if status in (
            "error",
            "canceled",
            "cancelled",
            "failed"
        ):

            raise RuntimeError(
                f"Video generation ended: {status}. "
                f"{project.get('error', '')}"
            )

        time.sleep(interval)

    raise TimeoutError(
        "Video is still rendering. Recover it later "
        f"with Project ID: {project_id}"
    )


def generate_video(
    prompt,
    seconds,
    mode,
    image_path,
    resolution,
    owner
):

    project_id = None

    try:

        yield (
            "Submitting your video request...",
            None,
            None,
            ""
        )

        project_id = create_magic_video(
            prompt,
            seconds,
            mode,
            image_path,
            resolution
        )

        save_video_project(
            owner,
            project_id
        )

        yield (
            "Magic Hour accepted your request. "
            "Waiting for the finished MP4...",
            None,
            None,
            project_id
        )

        video_path = wait_for_magic_video(
            project_id
        )

        yield (
            "Your video is ready!",
            video_path,
            video_path,
            project_id
        )

    except TimeoutError as error:

        yield (
            str(error),
            None,
            None,
            project_id or ""
        )

    except Exception as error:

        logger.exception(
            "Video generation failed"
        )

        yield (
            f"Video generation failed: {error}",
            None,
            None,
            project_id or ""
        )


def recover_video(project_id):

    try:

        if not project_id or not project_id.strip():

            raise RuntimeError(
                "Enter your existing Magic Hour project ID."
            )

        project = get_magic_video_status(
            project_id.strip()
        )

        status = str(
            project.get("status", "unknown")
        ).lower()

        if status in (
            "complete",
            "completed"
        ):

            downloads = project.get(
                "downloads",
                []
            )

            if not downloads:

                raise RuntimeError(
                    "Video is complete but no download is available."
                )

            path = download_magic_video(
                downloads[0].get("url")
            )

            return (
                "Video recovered successfully!",
                path,
                path
            )

        if status in (
            "queued",
            "rendering",
            "draft",
            "processing",
            "pending"
        ):

            return (
                f"Video is still processing. Status: {status}. "
                "Try again later with the same Project ID.",
                None,
                None
            )

        return (
            f"Project status: {status}. "
            f"Details: {project.get('error', '')}",
            None,
            None
        )

    except Exception as error:

        return (
            f"Could not recover video: {error}",
            None,
            None
        )


def estimate_magic_video(
    seconds,
    mode,
    resolution
):

    try:

        tool = (
            "image-to-video"
            if mode == "Image to Video"
            else "text-to-video"
        )

        result = magic_request(
            "GET",
            "/v1/estimate/video",
            params={
                "tool": tool,
                "model": MAGIC_HOUR_VIDEO_MODEL,
                "resolution": resolution,
                "end_seconds": int(seconds),
                "audio": False
            }
        )

        credits = result.get(
            "estimated_credits"
        )

        if credits is not None:

            return (
                f"Estimated cost: {credits} credits. "
                "Check your balance before generating."
            )

        return f"Estimate response: {result}"

    except Exception as error:

        return (
            f"Could not estimate credits: {error}"
        )


def check_magic_account():

    try:

        return str(
            magic_request(
                "GET",
                "/v1/account"
            )
        )

    except Exception as error:

        return (
            f"Could not check account: {error}"
        )


# ============================================================
# MAIN CHAT
# ============================================================

def chat_function(
    message,
    history,
    owner,
    conversation_id
):

    history = history or []

    if not message or not message.strip():

        yield (
            history,
            "",
            conversation_id,
            [],
            "Enter a message first."
        )

        return

    if not conversation_id:

        conversation_id = create_conversation(
            owner
        )

    previous_messages = load_messages(
        conversation_id
    )

    save_message(
        conversation_id,
        "user",
        message
    )

    history.append({
        "role": "user",
        "content": message
    })

    history.append({
        "role": "assistant",
        "content": ""
    })

    yield (
        history,
        "",
        conversation_id,
        [],
        "Alpha is thinking..."
    )

    answer = ""

    for partial_answer in stream_chat_response(
        previous_messages,
        message
    ):

        answer = partial_answer

        history[-1] = {
            "role": "assistant",
            "content": answer
        }

        yield (
            history,
            "",
            conversation_id,
            [],
            "Generating answer..."
        )

    if not answer:

        answer = "No response received."

        history[-1] = {
            "role": "assistant",
            "content": answer
        }

    save_message(
        conversation_id,
        "assistant",
        answer
    )

    # IMPORTANT:
    # Normal AI chat never generates videos.
    # Visuals are added only after text generation.

    if should_make_visuals(message):

        try:

            inline_content, visual_status = build_inline_answer(
                message,
                answer
            )

            history[-1] = gr.ChatMessage(
                role="assistant",
                content=inline_content
            )

            yield (
                history,
                "",
                conversation_id,
                [],
                visual_status
            )

        except Exception as error:

            logger.exception(
                "Inline visual generation failed"
            )

            history[-1] = {
                "role": "assistant",
                "content": answer
            }

            yield (
                history,
                "",
                conversation_id,
                [],
                "Text answer ready. Images unavailable."
            )

    else:

        yield (
            history,
            "",
            conversation_id,
            [],
            "Answer ready."
        )


# ============================================================
# CHAT HISTORY UI
# ============================================================

def refresh_conversations(owner):

    return gr.update(
        choices=get_conversations(owner)
    )


def new_chat(owner):

    conversation_id = create_conversation(
        owner
    )

    return (
        [],
        conversation_id,
        gr.update(
            choices=get_conversations(owner),
            value=conversation_id
        ),
        [],
        ""
    )


def select_chat(conversation_id):

    if not conversation_id:

        return (
            [],
            conversation_id,
            [],
            ""
        )

    return (
        load_messages(conversation_id),
        conversation_id,
        [],
        "Previous text conversation restored. "
        "Inline images are fetched again for new questions."
    )


def rename_chat(
    conversation_id,
    new_title,
    owner
):

    if not conversation_id:
        return gr.update()

    rename_conversation(
        conversation_id,
        new_title
    )

    return gr.update(
        choices=get_conversations(owner),
        value=conversation_id
    )


def remove_chat(
    conversation_id,
    owner
):

    if conversation_id:

        delete_conversation(
            conversation_id
        )

    return (
        [],
        None,
        gr.update(
            choices=get_conversations(owner),
            value=None
        ),
        [],
        ""
    )


# ============================================================
# CUSTOM CSS
# ============================================================

CUSTOM_CSS = """
.gradio-container {
    max-width: 1250px !important;
    margin: auto !important;
}

#alpha-title {
    text-align: center;
    font-size: 42px;
    font-weight: 800;
}

#alpha-subtitle {
    text-align: center;
    font-size: 17px;
    opacity: 0.8;
}

#chatbot {
    border-radius: 16px;
}

button {
    border-radius: 10px !important;
}
"""


# ============================================================
# ALPHA AI INTERFACE
# ============================================================

with gr.Blocks(
    title="Alpha AI - Think Beyond Limits"
) as demo:

    owner_state = gr.State(
        value=str(uuid.uuid4())
    )

    conversation_state = gr.State(
        value=None
    )

    gr.Markdown(
        "# ALPHA AI",
        elem_id="alpha-title"
    )

    gr.Markdown(
        "### THINK BEYOND LIMITS",
        elem_id="alpha-subtitle"
    )

    with gr.Tabs():

        # ----------------------------------------------------
        # AI CHAT
        # ----------------------------------------------------

        with gr.Tab("AI Chat"):

            chatbot = gr.Chatbot(
                label="Alpha Conversation",
                height=600,
                elem_id="chatbot",
                layout="panel"
            )

            message_box = gr.Textbox(
                label="Message Alpha AI",
                placeholder="Ask Alpha anything...",
                lines=2
            )

            with gr.Row():

                send_button = gr.Button(
                    "Send",
                    variant="primary"
                )

                clear_button = gr.Button(
                    "New Chat"
                )

            visual_gallery = gr.Gallery(
                label="Additional Visuals",
                columns=2,
                height="auto",
                object_fit="contain",
                allow_preview=True,
                visible=False
            )

            visual_status = gr.Textbox(
                label="Visual status",
                lines=2,
                interactive=False
            )

            with gr.Row():

                conversation_dropdown = gr.Dropdown(
                    label="Chat History",
                    choices=[],
                    interactive=True
                )

                refresh_button = gr.Button(
                    "Refresh History"
                )

            with gr.Row():

                rename_box = gr.Textbox(
                    label="New chat title"
                )

                rename_button = gr.Button(
                    "Rename Chat"
                )

                delete_button = gr.Button(
                    "Delete Chat",
                    variant="stop"
                )

            chat_inputs = [
                message_box,
                chatbot,
                owner_state,
                conversation_state
            ]

            chat_outputs = [
                chatbot,
                message_box,
                conversation_state,
                visual_gallery,
                visual_status
            ]

            send_button.click(
                chat_function,
                inputs=chat_inputs,
                outputs=chat_outputs,
                concurrency_limit=1,
                concurrency_id="alpha_chat"
            )

            message_box.submit(
                chat_function,
                inputs=chat_inputs,
                outputs=chat_outputs,
                concurrency_limit=1,
                concurrency_id="alpha_chat"
            )

            clear_button.click(
                new_chat,
                inputs=[owner_state],
                outputs=[
                    chatbot,
                    conversation_state,
                    conversation_dropdown,
                    visual_gallery,
                    visual_status
                ]
            )

            refresh_button.click(
                refresh_conversations,
                inputs=[owner_state],
                outputs=[conversation_dropdown]
            )

            conversation_dropdown.change(
                select_chat,
                inputs=[conversation_dropdown],
                outputs=[
                    chatbot,
                    conversation_state,
                    visual_gallery,
                    visual_status
                ]
            )

            rename_button.click(
                rename_chat,
                inputs=[
                    conversation_state,
                    rename_box,
                    owner_state
                ],
                outputs=[conversation_dropdown]
            )

            delete_button.click(
                remove_chat,
                inputs=[
                    conversation_state,
                    owner_state
                ],
                outputs=[
                    chatbot,
                    conversation_state,
                    conversation_dropdown,
                    visual_gallery,
                    visual_status
                ]
            )

        # ----------------------------------------------------
        # AI IMAGE GENERATOR
        # ----------------------------------------------------

        with gr.Tab("AI Image Generator"):

            gr.Markdown(
                "## Create Images with Alpha AI"
            )

            image_prompt = gr.Textbox(
                label="Image Prompt",
                placeholder="Describe the image you want...",
                lines=4
            )

            image_button = gr.Button(
                "Generate Image",
                variant="primary"
            )

            generated_image = gr.Image(
                label="Generated Image",
                type="filepath"
            )

            image_download = gr.File(
                label="Download Image"
            )

            def create_image_tab(prompt):

                if not prompt or not prompt.strip():

                    raise gr.Error(
                        "Enter an image prompt first."
                    )

                path = generate_image(
                    prompt
                )

                return path, path

            image_button.click(
                create_image_tab,
                inputs=[image_prompt],
                outputs=[
                    generated_image,
                    image_download
                ]
            )

        # ----------------------------------------------------
        # AI VIDEO GENERATOR
        # ----------------------------------------------------

        with gr.Tab("AI Video Generator"):

            gr.Markdown(
                "## Magic Hour Video Generation"
            )

            gr.Markdown(
                "Generate videos here. Normal AI Chat questions "
                "will not start video generation."
            )

            video_mode = gr.Radio(
                choices=[
                    "Text to Video",
                    "Image to Video"
                ],
                value="Text to Video",
                label="Generation Mode"
            )

            video_prompt = gr.Textbox(
                label="Video Prompt",
                placeholder=(
                    "A realistic animation of Jupiter rotating in space..."
                ),
                lines=4
            )

            video_image = gr.Image(
                label="Starting Image",
                type="filepath"
            )

            video_duration = gr.Slider(
                minimum=1,
                maximum=10,
                value=5,
                step=1,
                label="Video Duration (seconds)"
            )

            video_resolution = gr.Dropdown(
                choices=["480p"],
                value="480p",
                label="Resolution"
            )

            with gr.Row():

                estimate_button = gr.Button(
                    "Estimate Credits"
                )

                account_button = gr.Button(
                    "Check Magic Hour Account"
                )

            estimate_output = gr.Textbox(
                label="Estimated Cost",
                interactive=False
            )

            account_output = gr.Textbox(
                label="Magic Hour Account",
                interactive=False
            )

            generate_video_button = gr.Button(
                "Generate Video",
                variant="primary"
            )

            video_status = gr.Textbox(
                label="Generation Status",
                lines=4,
                interactive=False
            )

            project_id_output = gr.Textbox(
                label="Project ID (for recovery)",
                interactive=False
            )

            generated_video = gr.Video(
                label="Your Generated Video"
            )

            video_download = gr.File(
                label="Download Your Video"
            )

            estimate_button.click(
                estimate_magic_video,
                inputs=[
                    video_duration,
                    video_mode,
                    video_resolution
                ],
                outputs=[estimate_output]
            )

            account_button.click(
                check_magic_account,
                inputs=[],
                outputs=[account_output]
            )

            generate_video_button.click(
                generate_video,
                inputs=[
                    video_prompt,
                    video_duration,
                    video_mode,
                    video_image,
                    video_resolution,
                    owner_state
                ],
                outputs=[
                    video_status,
                    generated_video,
                    video_download,
                    project_id_output
                ],
                concurrency_limit=1,
                concurrency_id="alpha_video"
            )

        # ----------------------------------------------------
        # RECOVER VIDEO
        # ----------------------------------------------------

        with gr.Tab("Recover Video"):

            gr.Markdown(
                "## Recover an Existing Video\n\n"
                "Enter the original Magic Hour Project ID. "
                "This checks the existing project and does not "
                "create another video."
            )

            recovery_project_id = gr.Textbox(
                label="Existing Magic Hour Project ID",
                placeholder="Enter your project ID..."
            )

            recover_button = gr.Button(
                "Check and Recover Video",
                variant="primary"
            )

            recovery_status = gr.Textbox(
                label="Recovery Status",
                lines=4,
                interactive=False
            )

            recovered_video = gr.Video(
                label="Recovered Video"
            )

            recovered_download = gr.File(
                label="Download Recovered Video"
            )

            recover_button.click(
                recover_video,
                inputs=[recovery_project_id],
                outputs=[
                    recovery_status,
                    recovered_video,
                    recovered_download
                ],
                concurrency_limit=1,
                concurrency_id="alpha_video"
            )

        # ----------------------------------------------------
        # ABOUT ALPHA
        # ----------------------------------------------------

        with gr.Tab("About Alpha"):

            gr.Markdown(
                """
# About Alpha AI

**Alpha AI — THINK BEYOND LIMITS**

Alpha AI supports:

- General AI conversations
- Learning and education
- Mathematics and science
- Adaptive response lengths
- Inline openly licensed images
- Automatic educational concept diagrams
- Openverse image search
- Image creator and licence credits
- Collages made from up to three images
- Selective AI-generated illustrations
- Cloudflare FLUX image generation
- Magic Hour text-to-video generation
- Magic Hour image-to-video generation
- Video project recovery
- Video credit estimation
- Magic Hour account checking
- MP4 downloads
- Persistent SQLite conversation history

**Powered by:**

- Google Gemini
- Openverse
- Python
- Pillow
- Cloudflare Workers AI
- Magic Hour

Openverse images retain creator and licence information.

Concept diagrams are general concept maps, not
precision scientific schematics.
                """
            )


# ============================================================
# LAUNCH
# ============================================================

if __name__ == "__main__":

    demo.queue(
        default_concurrency_limit=2
    )

    demo.launch(
        server_name="0.0.0.0",
        server_port=PORT,
        show_error=True,
        theme=gr.themes.Soft(),
        css=CUSTOM_CSS
    )
