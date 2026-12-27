import os
import re
import ast
import math
import time
import uuid
import sqlite3
import logging
import tempfile
import io
import base64

from pathlib import Path
from urllib.parse import urlparse
from concurrent.futures import ThreadPoolExecutor, as_completed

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

MIN_OUTPUT_TOKENS = 500
NORMAL_OUTPUT_TOKENS = 2096
MAX_OUTPUT_TOKENS = 4096

MAX_GALLERY_IMAGES = 10
IMAGE_DOWNLOAD_WORKERS = 6
IMAGE_SEARCH_WORKERS = 8

REQUEST_TIMEOUT = 12


# ============================================================
# GEMINI
# ============================================================

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")

GEMINI_MODEL = os.getenv(
    "GEMINI_MODEL",
    "gemini-3.8-flash"
)

GEMINI_FAST_MODEL = os.getenv(
    "GEMINI_FAST_MODEL",
    "gemini-3.5-flash-lite"
)

GEMINI_BACKUP_MODEL = os.getenv(
    "GEMINI_BACKUP_MODEL",
    "gemini-3.5-flash-lite"
)

gemini_client = (
    genai.Client(api_key=GEMINI_API_KEY)
    if GEMINI_API_KEY else None
)


# ============================================================
# CLOUDFLARE
# ============================================================

CLOUDFLARE_API_TOKEN = os.getenv(
    "CLOUDFLARE_API_TOKEN", ""
)

CLOUDFLARE_ACCOUNT_ID = os.getenv(
    "CLOUDFLARE_ACCOUNT_ID", ""
)

IMAGE_MODEL = os.getenv(
    "IMAGE_MODEL",
    "@cf/black-forest-labs/flux-1-schnell"
)


# ============================================================
# MAGIC HOUR
# ============================================================

MAGIC_HOUR_API_KEY = os.getenv(
    "MAGIC_HOUR_API_KEY", ""
)

MAGIC_HOUR_BASE_URL = "https://api.magichour.ai"

MAGIC_HOUR_VIDEO_MODEL = os.getenv(
    "MAGIC_HOUR_VIDEO_MODEL",
    "ltx-2.5"
)

MAGIC_HOUR_VIDEO_RESOLUTION = os.getenv(
    "MAGIC_HOUR_VIDEO_RESOLUTION",
    "480p"
)


# ============================================================
# DATABASE AND STORAGE
# ============================================================

DATABASE_PATH = os.getenv(
    "DATABASE_PATH",
    "alpha_data/alpha.db"
)

IMAGE_FOLDER = (
    Path(tempfile.gettempdir()) / "alpha_visuals"
)

VIDEO_FOLDER = Path("/tmp/alpha_generated")

IMAGE_FOLDER.mkdir(parents=True, exist_ok=True)
VIDEO_FOLDER.mkdir(parents=True, exist_ok=True)

Path(DATABASE_PATH).parent.mkdir(
    parents=True,
    exist_ok=True
)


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

        db.execute("""
            CREATE INDEX IF NOT EXISTS idx_messages_conversation
            ON messages(conversation_id)
        """)

        db.execute("""
            CREATE INDEX IF NOT EXISTS idx_conversations_owner
            ON conversations(owner)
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
# FEATURE 1: UNIVERSAL SPELLING AND QUESTION CORRECTION
# ============================================================

def correct_user_question(message, history=None):

    original = (message or "").strip()

    if not original:
        return original

    if not gemini_client:
        return original

    history = history or []

    recent_context = []

    for item in history[-4:]:

        role = item.get("role", "")
        content = item.get("content", "")

        if isinstance(content, str) and content.strip():

            recent_context.append(
                f"{role}: {content[:500]}"
            )

    context_text = "\n".join(recent_context)

    correction_prompt = f"""
You are a universal spelling, grammar and language
normalization engine.

Your task is ONLY to correct and normalize the user's
message. Do NOT answer the question.

RULES:

1. Correct spelling mistakes in any language you can
   confidently identify.

2. Correct typing mistakes and obvious grammar errors.

3. Understand incorrectly spelled names, scientific
   terminology, countries, cities, planets, historical
   people and technical words.

4. Understand imperfect English and informal writing.

5. Preserve the user's original meaning and intention.

6. Do not add information that the user did not request.

7. Preserve numbers, equations, code, URLs and quoted text.

8. Do not translate the message unless translation
   is explicitly requested.

9. If the original wording is already correct,
   return it unchanged.

10. If a word is ambiguous, do not guess.
    Preserve the original wording.

11. Do not answer the user's question.

12. Return ONLY the corrected message.
    Do not include explanations or quotation marks.

Previous conversation context:
{context_text}

Original user message:
{original}
"""

    models = [
        GEMINI_FAST_MODEL,
        GEMINI_MODEL,
        GEMINI_BACKUP_MODEL
    ]

    seen = set()

    for model in models:

        if not model or model in seen:
            continue

        seen.add(model)

        try:

            response = gemini_client.models.generate_content(
                model=model,
                contents=correction_prompt,
                config=types.GenerateContentConfig(
                    temperature=0.0,
                    max_output_tokens=500
                )
            )

            corrected = (
                getattr(response, "text", "") or ""
            ).strip()

            corrected = corrected.strip('"').strip("'")

            if corrected:

                # Prevent unexpectedly long or malformed
                # model responses from replacing the input.

                if len(corrected) <= max(
                    len(original) * 3,
                    1000
                ):

                    logger.info(
                        "Question normalization completed."
                    )

                    return corrected

        except Exception as error:

            logger.warning(
                "Question correction failed on %s: %s",
                model,
                type(error).__name__
            )

    return original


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
    ast.UAdd: lambda a: +a
}


def calculate_expression(expression):

    try:

        tree = ast.parse(expression, mode="eval")

        def evaluate(node):

            if isinstance(node, ast.Expression):
                return evaluate(node.body)

            if isinstance(node, ast.Constant):

                if (
                    isinstance(node.value, (int, float))
                    and not isinstance(node.value, bool)
                ):
                    return node.value

                raise ValueError("Invalid number")

            if isinstance(node, ast.BinOp):

                operator_type = type(node.op)

                if operator_type not in ALLOWED_OPERATORS:
                    raise ValueError("Unsupported operator")

                left = evaluate(node.left)
                right = evaluate(node.right)

                if operator_type == ast.Pow:

                    if abs(right) > 100 or abs(left) > 100000:
                        raise ValueError("Exponent too large")

                result = ALLOWED_OPERATORS[operator_type](
                    left,
                    right
                )

                if isinstance(result, complex):
                    raise ValueError("Complex result")

                if abs(result) > 1e100:
                    raise ValueError("Result too large")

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
            raise ValueError("Invalid result")

        return str(result)

    except Exception:
        return None


# ============================================================
# RESPONSE TOKEN MANAGEMENT
# ============================================================

SHORT_REQUEST_WORDS = [
    "briefly",
    "short answer",
    "in one line",
    "one sentence",
    "quick answer",
    "keep it short",
    "very short"
]

LONG_REQUEST_WORDS = [
    "comprehensive",
    "deeply",
    "advanced",
    "step by step",
    "derive",
    "proof",
    "in detail",
    "analyze",
    "analyse",
    "research",
    "explain fully",
    "detailed explanation",
    "detailed answer",
    "complete guide",
    "in depth",
    "full explanation",
    "technical analysis",
    "everything about",
    "full code",
    "write full code",
    "complete code",
    "complete application",
    "full application",
    "entire code"
]


def get_token_limit(message):

    text = (message or "").lower().strip()

    if text in [
        "hi",
        "hello",
        "hey",
        "thanks",
        "thank you",
        "good morning",
        "good night"
    ]:
        return MIN_OUTPUT_TOKENS

    if any(word in text for word in SHORT_REQUEST_WORDS):
        return MIN_OUTPUT_TOKENS

    if any(word in text for word in LONG_REQUEST_WORDS):
        return MAX_OUTPUT_TOKENS

    if len(text.split()) > 45:
        return MAX_OUTPUT_TOKENS

    return NORMAL_OUTPUT_TOKENS


def is_complex_question(message):

    text = (message or "").lower()

    return (
        any(word in text for word in LONG_REQUEST_WORDS)
        or len(text.split()) > 45
    )


# ============================================================
# SUBJECT EXCLUSIONS
# ============================================================

MATH_EXCLUSION = re.compile(
    r"\b(math|maths|mathematics|algebra|calculus|"
    r"trigonometry|geometry|statistics|probability|"
    r"differentiation|integration|quadratic equation|"
    r"linear equation|arithmetic)\b",
    re.I
)

PHYSICS_EXCLUSION = re.compile(
    r"\b(physics|thermodynamics|electromagnetism|"
    r"electrostatics|kinematics|dynamics|rotational motion|"
    r"projectile motion|newton laws|laws of motion|"
    r"fluid mechanics|gravitation|work energy power|"
    r"current electricity|magnetic field|wave optics|"
    r"ray optics|simple harmonic motion|mechanics)\b",
    re.I
)

CHEMISTRY_EXCLUSION = re.compile(
    r"\b(chemistry|thermochemistry|chemical equilibrium|"
    r"chemical bonding|organic chemistry|inorganic chemistry|"
    r"physical chemistry|chemical kinetics|electrochemistry|"
    r"redox reaction|periodic properties|hydrocarbon|"
    r"iupac nomenclature|isomerism|buffer solution|"
    r"equilibrium constant|enthalpy)\b",
    re.I
)


def is_excluded_study_question(message):

    return bool(
        MATH_EXCLUSION.search(message or "")
        or PHYSICS_EXCLUSION.search(message or "")
        or CHEMISTRY_EXCLUSION.search(message or "")
    )


# ============================================================
# VISUAL TOPICS
# ============================================================

VISUAL_TOPICS = {

    "jupiter": ("photo", "Jupiter planet"),
    "saturn": ("photo", "Saturn planet"),
    "mars": ("photo", "Mars planet"),
    "earth": ("photo", "Earth planet"),
    "moon": ("photo", "Moon surface"),
    "sun": ("photo", "Sun astronomy"),

    "solar system": ("diagram", "Solar system planets diagram"),
    "black hole": ("photo", "Black hole astronomy"),
    "galaxy": ("photo", "Galaxy astronomy"),
    "nebula": ("photo", "Nebula astronomy"),
    "milky way": ("photo", "Milky Way galaxy"),

    "heart": ("diagram", "Human heart anatomy"),
    "human heart": ("diagram", "Human heart anatomy"),
    "brain": ("diagram", "Human brain anatomy"),
    "human brain": ("diagram", "Human brain anatomy"),
    "lungs": ("diagram", "Human lungs anatomy"),
    "human lungs": ("diagram", "Human lungs anatomy"),

    "photosynthesis": ("diagram", "Photosynthesis process"),
    "water cycle": ("diagram", "Water cycle"),
    "circulatory system": ("diagram", "Human circulatory system"),
    "respiratory system": ("diagram", "Human respiratory system"),
    "digestive system": ("diagram", "Human digestive system"),
    "nervous system": ("diagram", "Human nervous system"),

    "human cell": ("diagram", "Animal cell structure"),
    "animal cell": ("diagram", "Animal cell structure"),
    "plant cell": ("diagram", "Plant cell structure"),
    "dna": ("diagram", "DNA double helix"),
    "neuron": ("diagram", "Neuron structure"),
    "mitochondria": ("diagram", "Mitochondria structure"),
    "chloroplast": ("diagram", "Chloroplast structure"),

    "animal": ("photo", "Wild animals"),
    "animals": ("photo", "Wild animals"),
    "wildlife": ("photo", "Wildlife photography"),
    "bird": ("photo", "Bird wildlife"),
    "birds": ("photo", "Bird wildlife"),
    "tiger": ("photo", "Tiger wildlife"),
    "lion": ("photo", "Lion wildlife"),
    "elephant": ("photo", "Elephant wildlife"),
    "whale": ("photo", "Whale ocean"),
    "shark": ("photo", "Shark underwater"),
    "dog": ("photo", "Dog animal"),
    "cat": ("photo", "Cat animal"),

    "plant": ("photo", "Plants botanical"),
    "plants": ("photo", "Plants botanical"),
    "flower": ("photo", "Flowers botanical"),
    "flowers": ("photo", "Flowers botanical"),

    "dinosaur": ("photo", "Dinosaur scientific reconstruction"),
    "fossil": ("photo", "Fossil"),
    "ocean": ("photo", "Ocean underwater"),
    "ecosystem": ("photo", "Natural ecosystem"),
    "forest": ("photo", "Forest nature"),
    "desert": ("photo", "Desert landscape"),
    "mountain": ("photo", "Mountain landscape"),
    "waterfall": ("photo", "Waterfall"),
    "volcano": ("photo", "Volcano"),

    "artificial intelligence": ("photo", "Artificial intelligence"),
    "robot": ("photo", "Robot technology"),
    "computer": ("photo", "Computer technology"),
    "smartphone": ("photo", "Smartphone"),
    "internet": ("photo", "Internet network"),
    "satellite": ("photo", "Satellite in space"),
    "rocket": ("photo", "Rocket launch"),

    "lamborghini": ("photo", "Lamborghini car"),
    "bugatti": ("photo", "Bugatti car"),
    "rolls royce": ("photo", "Rolls Royce car"),
    "ferrari": ("photo", "Ferrari car"),
    "bmw": ("photo", "BMW car"),
    "airplane": ("photo", "Airplane"),
    "helicopter": ("photo", "Helicopter"),
    "ship": ("photo", "Ship"),

    "india": ("photo", "India landmarks"),
    "norway": ("photo", "Norway fjords"),
    "paris": ("photo", "Paris Eiffel Tower"),
    "london": ("photo", "London landmarks"),
    "new york": ("photo", "New York skyline"),

    "world war ii": ("photo", "World War II historical photographs"),
    "world war 2": ("photo", "World War II historical photographs"),
    "world war i": ("photo", "World War I historical photographs"),
    "ancient egypt": ("photo", "Ancient Egypt pyramids"),
    "roman empire": ("photo", "Roman Empire architecture"),
    "leonardo da vinci": ("photo", "Leonardo da Vinci portrait"),
    "albert einstein": ("photo", "Albert Einstein portrait")
}


# ============================================================
# TEXT NORMALIZATION AND TOPIC DETECTION
# ============================================================

def normalize_text(text):

    text = (text or "").lower()

    text = re.sub(
        r"[^a-z0-9\s-]",
        " ",
        text
    )

    return re.sub(r"\s+", " ", text).strip()


def detect_visual_topic(message):

    text = normalize_text(message)

    for topic in sorted(
        VISUAL_TOPICS,
        key=len,
        reverse=True
    ):

        if re.search(
            r"\b" + re.escape(topic) + r"\b",
            text
        ):
            return topic, VISUAL_TOPICS[topic]

    return None, None


def image_search_query(message):

    query = (message or "").strip()

    query = re.sub(
        r"^(please\s+)?(tell me about|what is|what are|"
        r"who is|who was|where is|explain|describe|"
        r"show me|find|search for|search|give me information about)\s+",
        "",
        query,
        flags=re.I
    )

    return query.strip(" ?.!,")[:160] or message[:160]


# ============================================================
# VISUAL CLASSIFICATION
# ============================================================

SEARCH_IMAGE_INTENT = re.compile(
    r"\b(find|search|show|display|get|give me)\b.{0,70}"
    r"\b(images?|photos?|pictures?)\b|"
    r"\b(images?|photos?|pictures?)\b.{0,70}"
    r"\b(of|for|about)\b",
    re.I
)

EXPLICIT_AI_IMAGE_INTENT = re.compile(
    r"\b(generate|create|draw|make)\b.{0,60}"
    r"\b(image|picture|illustration|artwork)\b",
    re.I
)


def classify_visual_request(message):

    text = (message or "").strip()

    if not text:
        return {"type": "none", "query": ""}

    if re.fullmatch(
        r"(hi|hello|hey|thanks|thank you|good morning|good night)[!. ]*",
        text,
        re.I
    ):
        return {"type": "none", "query": ""}

    if calculate_expression(text) is not None:
        return {"type": "none", "query": ""}

    if is_excluded_study_question(text):
        return {"type": "none", "query": ""}

    if EXPLICIT_AI_IMAGE_INTENT.search(text):
        return {"type": "none", "query": ""}

    topic, details = detect_visual_topic(text)

    if SEARCH_IMAGE_INTENT.search(text):

        return {
            "type": "photo",
            "query": image_search_query(text),
            "topic": topic or image_search_query(text)
        }

    if topic and details:

        visual_type, query = details

        return {
            "type": visual_type,
            "query": query,
            "topic": topic
        }

    if len(text.split()) <= 3:

        return {
            "type": "photo",
            "query": image_search_query(text),
            "topic": image_search_query(text)
        }

    return {"type": "none", "query": ""}


def should_make_visuals(message):

    return classify_visual_request(message)["type"] in (
        "photo",
        "diagram"
    )


# ============================================================
# IMAGE SEARCH QUERY EXPANSION
# ============================================================

BROAD_VISUAL_QUERIES = {

    "plant": [
        "plants botanical photography",
        "trees and shrubs",
        "herbs grasses ferns",
        "flowering plants",
        "aquatic plants"
    ],

    "plants": [
        "plants botanical photography",
        "trees and shrubs",
        "herbs grasses ferns",
        "flowering plants",
        "aquatic plants"
    ],

    "animal": [
        "wild mammals",
        "birds wildlife",
        "reptiles amphibians",
        "marine animals",
        "insects wildlife"
    ],

    "animals": [
        "wild mammals",
        "birds wildlife",
        "reptiles amphibians",
        "marine animals",
        "insects wildlife"
    ],

    "wildlife": [
        "wild mammals",
        "birds wildlife",
        "marine wildlife",
        "insects wildlife"
    ],

    "ocean": [
        "ocean underwater photography",
        "coral reefs marine life",
        "deep sea animals",
        "ocean waves coastline"
    ]
}


DIAGRAM_SEARCH_VARIANTS = {

    "heart": [
        "human heart labelled anatomy diagram",
        "heart chambers educational illustration",
        "heart aorta ventricles atria diagram"
    ],

    "human heart": [
        "human heart labelled anatomy diagram",
        "heart chambers educational illustration",
        "heart aorta ventricles atria diagram"
    ],

    "brain": [
        "human brain labelled anatomy diagram",
        "brain cerebrum cerebellum brainstem diagram"
    ],

    "lungs": [
        "human lungs labelled anatomy diagram",
        "respiratory system bronchi alveoli diagram"
    ],

    "photosynthesis": [
        "photosynthesis labelled educational diagram",
        "photosynthesis light reaction calvin cycle",
        "chloroplast photosynthesis diagram"
    ],

    "water cycle": [
        "water cycle labelled educational diagram",
        "evaporation condensation precipitation diagram"
    ],

    "solar system": [
        "solar system labelled planets educational diagram",
        "solar system planets orbit diagram"
    ],

    "plant cell": [
        "plant cell labelled educational diagram",
        "plant cell organelles structure"
    ],

    "animal cell": [
        "animal cell labelled educational diagram",
        "animal cell organelles structure"
    ],

    "dna": [
        "DNA double helix labelled diagram",
        "DNA structure base pairs diagram"
    ]
}


def build_multi_search_queries(
    query,
    topic=None,
    visual_type="photo"
):

    normalized_topic = normalize_text(topic or query)

    queries = []

    queries.extend(
        BROAD_VISUAL_QUERIES.get(
            normalized_topic,
            []
        )
    )

    if visual_type == "diagram":

        queries.extend(
            DIAGRAM_SEARCH_VARIANTS.get(
                normalized_topic,
                [
                    normalized_topic + " labelled diagram",
                    normalized_topic + " educational illustration"
                ]
            )
        )

    queries.append(query)

    unique = []
    seen = set()

    for item in queries:

        key = normalize_text(item)

        if key and key not in seen:

            seen.add(key)
            unique.append(item)

    return unique[:5]


# ============================================================
# IMAGE RELEVANCE
# ============================================================

TOPIC_SYNONYMS = {

    "heart": [
        "cardiac", "cardiovascular", "atria",
        "ventricles", "aorta", "valves"
    ],

    "brain": [
        "cerebrum", "cerebellum",
        "brainstem", "neuron", "anatomy"
    ],

    "lungs": [
        "bronchi", "bronchioles",
        "alveoli", "trachea", "respiratory"
    ],

    "solar system": [
        "planets", "sun", "mercury", "venus",
        "earth", "mars", "jupiter", "saturn",
        "uranus", "neptune", "astronomy"
    ],

    "photosynthesis": [
        "chloroplast", "chlorophyll",
        "glucose", "calvin cycle"
    ]
}


def get_item_text(item):

    parts = [
        item.get("title", ""),
        item.get("description", ""),
        item.get("creator", "")
    ]

    tags = item.get("tags", [])

    for tag in tags:

        if isinstance(tag, dict):
            parts.append(tag.get("name", ""))

        else:
            parts.append(str(tag))

    return normalize_text(" ".join(parts))


def score_image_relevance(
    item,
    query,
    visual_type,
    topic=None
):

    topic = normalize_text(topic or query)

    item_text = get_item_text(item)
    title = normalize_text(item.get("title", ""))

    if not item_text:
        return 0

    words = set(item_text.split())
    topic_words = set(topic.split())

    score = 0

    if topic and topic in item_text:
        score += 2

    matches = topic_words.intersection(words)

    score += len(matches) * 1.2

    if topic and topic in title:
        score += 1.5

    for synonym in TOPIC_SYNONYMS.get(topic, []):

        if synonym in item_text:
            score += 0.5

    if visual_type == "diagram":

        diagram_terms = {
            "diagram", "labelled", "labeled",
            "anatomy", "structure", "educational",
            "scientific", "illustration",
            "schematic", "chart"
        }

        if words.intersection(diagram_terms):
            score += 1.5

    return score


# ============================================================
# OPENVERSE IMAGE SEARCH
# ============================================================

OPENVERSE_API = "https://api.openverse.org/v1/images/"


def search_openverse_once(query, page_size=15):

    try:

        response = requests.get(
            OPENVERSE_API,
            params={
                "q": query[:180],
                "page_size": page_size,
                "mature": "false"
            },
            headers={
                "User-Agent": "AlphaAI/2.0"
            },
            timeout=REQUEST_TIMEOUT
        )

        response.raise_for_status()

        return response.json().get("results", [])

    except Exception as error:

        logger.warning(
            "Openverse search failed: %s",
            type(error).__name__
        )

        return []


# ============================================================
# WIKIMEDIA COMMONS SEARCH
# ============================================================

WIKIMEDIA_API = (
    "https://commons.wikimedia.org/w/api.php"
)


def search_wikimedia_once(query, limit=15):

    try:

        response = requests.get(
            WIKIMEDIA_API,
            params={
                "action": "query",
                "generator": "search",
                "gsrsearch": "filetype:bitmap " + query,
                "gsrlimit": limit,
                "gsrnamespace": 6,
                "prop": "imageinfo",
                "iiprop": "url|extmetadata",
                "iiurlwidth": 1000,
                "format": "json"
            },
            headers={
                "User-Agent": "AlphaAI/2.0"
            },
            timeout=REQUEST_TIMEOUT
        )

        response.raise_for_status()

        pages = response.json().get(
            "query", {}
        ).get("pages", {})

        results = []

        for page in pages.values():

            info = (page.get("imageinfo") or [{}])[0]

            image_url = (
                info.get("thumburl")
                or info.get("url")
            )

            if not image_url:
                continue

            metadata = info.get(
                "extmetadata", {}
            )

            def metadata_value(key):

                return (
                    metadata.get(key, {}).get("value", "")
                    if isinstance(metadata.get(key), dict)
                    else ""
                )

            results.append({

                "image_url": image_url,

                "title": page.get(
                    "title", "Wikimedia image"
                ),

                "description": metadata_value(
                    "ImageDescription"
                ),

                "creator": metadata_value(
                    "Artist"
                ) or "Creator not listed",

                "license": metadata_value(
                    "LicenseShortName"
                ) or "Check original licence",

                "license_url": metadata_value(
                    "LicenseUrl"
                ),

                "source_url": info.get(
                    "descriptionurl", ""
                ),

                "tags": [],

                "image_source": "Wikimedia Commons"
            })

        return results

    except Exception as error:

        logger.warning(
            "Wikimedia search failed: %s",
            type(error).__name__
        )

        return []


# ============================================================
# FEATURE 2: NASA IMAGE SEARCH
# ============================================================

NASA_API = "https://images-api.nasa.gov/search"


def search_nasa_once(query, limit=15):

    try:

        response = requests.get(
            NASA_API,
            params={
                "q": query[:180],
                "media_type": "image",
                "page_size": limit
            },
            headers={
                "User-Agent": "AlphaAI/2.0"
            },
            timeout=REQUEST_TIMEOUT
        )

        response.raise_for_status()

        data = response.json()

        collection = data.get(
            "collection", {}
        )

        items = collection.get(
            "items", []
        )

        results = []

        for item in items:

            metadata = (
                item.get("data") or [{}]
            )[0]

            links = item.get("links") or []

            image_url = None

            for link in links:

                if (
                    link.get("rel") == "preview"
                    and link.get("href")
                ):

                    image_url = link["href"]
                    break

            if not image_url:
                continue

            nasa_id = metadata.get(
                "nasa_id", ""
            )

            title = metadata.get(
                "title", "NASA image"
            )

            description = metadata.get(
                "description", ""
            )

            photographer = metadata.get(
                "photographer"
            ) or metadata.get(
                "center", "NASA"
            )

            source_url = (
                f"https://images.nasa.gov/details/{nasa_id}"
                if nasa_id else ""
            )

            results.append({

                "image_url": image_url,

                "title": title,

                "description": description,

                "creator": photographer,

                "license": (
                    "NASA media usage policy; "
                    "check item-specific restrictions"
                ),

                "license_url": (
                    "https://www.nasa.gov/nasa-brand-center/"
                    "images-and-media/"
                ),

                "source_url": source_url,

                "tags": [],

                "image_source": "NASA"
            })

        return results

    except Exception as error:

        logger.warning(
            "NASA search failed: %s",
            type(error).__name__
        )

        return []


# ============================================================
# NORMALIZE OPENVERSE RESULTS
# ============================================================

def normalize_openverse_result(item):

    return {

        "image_url": (
            item.get("thumbnail")
            or item.get("url")
        ),

        "title": item.get("title") or "Untitled image",

        "description": item.get("description") or "",

        "creator": item.get("creator") or "Creator not listed",

        "license": item.get("license") or "Licence not listed",

        "license_url": item.get("license_url") or "",

        "source_url": item.get("foreign_landing_url") or "",

        "tags": item.get("tags", []),

        "image_source": "Openverse"
    }


# ============================================================
# FAST MULTI-SOURCE IMAGE SEARCH
# ============================================================

def search_images(
    query,
    limit=MAX_GALLERY_IMAGES,
    visual_type="photo",
    topic=None
):

    topic = topic or query

    queries = build_multi_search_queries(
        query,
        topic,
        visual_type
    )

    all_results = []

    with ThreadPoolExecutor(
        max_workers=IMAGE_SEARCH_WORKERS
    ) as executor:

        futures = []

        for search_query in queries:

            futures.append(
                executor.submit(
                    search_openverse_once,
                    search_query,
                    15
                )
            )

            futures.append(
                executor.submit(
                    search_wikimedia_once,
                    search_query,
                    12
                )
            )

            futures.append(
                executor.submit(
                    search_nasa_once,
                    search_query,
                    12
                )
            )

        for future in as_completed(futures):

            try:

                results = future.result()

                for item in results:

                    if "image_url" in item:

                        all_results.append(item)

                    else:

                        all_results.append(
                            normalize_openverse_result(item)
                        )

            except Exception:
                continue

    usable = []
    seen = set()

    for item in all_results:

        image_url = item.get("image_url", "")

        if not image_url:
            continue

        parsed = urlparse(image_url)

        if parsed.scheme != "https":
            continue

        if image_url in seen:
            continue

        seen.add(image_url)

        score = score_image_relevance(
            item,
            query,
            visual_type,
            topic
        )

        minimum_score = (
            0.1 if visual_type == "diagram" else 0
        )

        if score < minimum_score:
            continue

        item["score"] = score

        usable.append(item)

    usable.sort(
        key=lambda item: item["score"],
        reverse=True
    )

    return usable[:limit]


def search_educational_diagram(topic, query=None):

    return search_images(
        query or topic,
        limit=MAX_GALLERY_IMAGES,
        visual_type="diagram",
        topic=topic
    )


# ============================================================
# IMAGE DOWNLOADING
# ============================================================

def download_openverse_image(item):

    try:

        image_url = item["image_url"]

        if urlparse(image_url).scheme != "https":
            return None

        response = requests.get(
            image_url,
            headers={
                "User-Agent": "AlphaAI/2.0"
            },
            timeout=20,
            stream=True
        )

        response.raise_for_status()

        content_type = response.headers.get(
            "Content-Type", ""
        ).lower()

        if not content_type.startswith("image/"):
            return None

        content = bytearray()

        for chunk in response.iter_content(
            chunk_size=65536
        ):

            if not chunk:
                continue

            content.extend(chunk)

            if len(content) > 12 * 1024 * 1024:
                return None

        if not content:
            return None

        path = IMAGE_FOLDER / (
            f"alpha_image_{uuid.uuid4().hex}.jpg"
        )

        with Image.open(
            io.BytesIO(content)
        ) as source:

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
            "Image download failed: %s",
            type(error).__name__
        )

        return None


def download_multiple_images(results):

    if not results:
        return []

    downloaded = []

    with ThreadPoolExecutor(
        max_workers=IMAGE_DOWNLOAD_WORKERS
    ) as executor:

        paths = list(
            executor.map(
                download_openverse_image,
                results
            )
        )

    for item, path in zip(results, paths):

        if not path:
            continue

        caption = " | ".join([
            item.get("title", "Image"),
            item.get("creator", "Creator not listed"),
            item.get("license", "Licence not listed"),
            item.get("image_source", "Image source")
        ])

        if item.get("source_url"):
            caption += "\nSource: " + item["source_url"]

        if item.get("license_url"):
            caption += "\nLicence: " + item["license_url"]

        downloaded.append((path, caption))

    return downloaded


# ============================================================
# INLINE IMAGE ANSWER
# ============================================================

def create_inline_image_markdown(results, maximum=2):

    blocks = []

    for item in results[:maximum]:

        image_url = item.get("image_url")

        if not image_url:
            continue

        title = re.sub(
            r"[\[\]\n\r]",
            "",
            item.get("title", "Related image")
        )[:100]

        source = item.get("source_url", "")
        license_name = item.get("license", "")
        creator = item.get("creator", "")
        image_source = item.get("image_source", "")

        block = (
            f"\n\n![{title}]({image_url})\n\n"
            f"*{title} — {creator} — "
            f"{license_name} — {image_source}*"
        )

        if source:
            block += f" · [Original source]({source})"

        if item.get("license_url"):
            block += (
                f" · [Licence information]"
                f"({item['license_url']})"
            )

        blocks.append(block)

    return "\n\n".join(blocks)


def insert_inline_visuals(answer, results):

    if not answer or not results:
        return answer

    inline = create_inline_image_markdown(
        results,
        maximum=2
    )

    if not inline:
        return answer

    paragraphs = answer.split("\n\n", 1)

    if len(paragraphs) == 2:

        return (
            paragraphs[0]
            + inline
            + "\n\n"
            + paragraphs[1]
        )

    return answer + inline


def build_inline_answer(message, answer):

    classification = classify_visual_request(message)

    visual_type = classification["type"]

    if visual_type == "none":
        return [], answer, "No additional visuals needed."

    query = classification.get("query", "")
    topic = classification.get("topic", query)

    if visual_type == "diagram":

        results = search_educational_diagram(
            topic,
            query
        )

        label = "educational diagrams"

    else:

        results = search_images(
            query,
            limit=MAX_GALLERY_IMAGES,
            visual_type="photo",
            topic=topic
        )

        label = "related images"

    if not results:

        return [], answer, "No matching images found."

    gallery = download_multiple_images(results)

    updated_answer = insert_inline_visuals(
        answer,
        results
    )

    return (
        gallery,
        updated_answer,
        f"Found {len(gallery)} downloadable {label}."
    )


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
            "Authorization": (
                f"Bearer {CLOUDFLARE_API_TOKEN}"
            ),
            "Content-Type": "application/json"
        },
        json={
            "prompt": prompt.strip()
        },
        timeout=180
    )

    response.raise_for_status()

    content_type = response.headers.get(
        "Content-Type", ""
    ).lower()

    if "image" in content_type:

        image_bytes = response.content

    else:

        result = response.json()

        image_data = result.get(
            "result", {}
        ).get("image")

        if not image_data:
            raise RuntimeError(
                "Cloudflare did not return an image."
            )

        image_bytes = base64.b64decode(image_data)

    output_path = IMAGE_FOLDER / (
        f"alpha_flux_{uuid.uuid4().hex}.png"
    )

    output_path.write_bytes(image_bytes)

    return str(output_path)


# ============================================================
# MERGE UP TO THREE IMAGES
# ============================================================

def merge_three_images(
    image_paths,
    output_path=None
):

    paths = [
        path
        for path in image_paths
        if path and Path(path).exists()
    ][:3]

    if len(paths) < 2:

        raise ValueError(
            "Upload at least two images to merge."
        )

    canvas_width = 1500
    canvas_height = 520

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
            22
        )

    except Exception:

        font = ImageFont.load_default()

    for index, path in enumerate(paths):

        try:

            with Image.open(path) as source:

                image = ImageOps.fit(
                    source.convert("RGB"),
                    (panel_width - 20, 430)
                )

            x = index * panel_width + 10

            canvas.paste(image, (x, 10))

            draw.text(
                (x + 5, 460),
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
        quality=90
    )

    return str(output_path)


def merge_images_tab(image1, image2, image3):

    paths = [
        image1,
        image2,
        image3
    ]

    output = merge_three_images(paths)

    return output, output


# ============================================================
# GEMINI CHAT ENGINE
# ============================================================

SYSTEM_INSTRUCTION = """
You are Alpha AI, an advanced and helpful AI assistant.

Your tagline is THINK BEYOND LIMITS.

ANSWER QUALITY:
- Give accurate and useful answers.
- Explain concepts clearly.
- Use headings when appropriate.
- Include examples when useful.
- Explain technical topics step by step.
- Follow the requested answer length.
- Avoid unnecessary repetition.
- Keep simple questions reasonably concise.

EDUCATION:
- Explain scientific topics accurately.
- Include important terminology.
- Distinguish facts from theories.
- Use equations when helpful.

CODING:
- Provide complete code when requested.
- Do not pretend code has been tested or deployed.
- Explain required configuration.

EMOJIS:
- Use Unicode emojis naturally.
- Do not put emojis in every sentence.
- Use relevant science, space and technology emojis.
- Use country flag emojis where appropriate.
- Do not replace technical information with emojis.

IDENTITY:
You are Alpha AI, not another AI assistant.

VISUALS:
The application may insert relevant real images after
the text response. Do not claim to have generated them.

QUESTION CORRECTION:
The user's question may already have been normalized
to correct spelling and grammar. Answer the corrected
question while preserving the user's original intention.
"""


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

    for item in history[-8:]:

        role = item.get("role")
        content = item.get("content", "")

        if not isinstance(content, str):
            continue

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

    if is_complex_question(message):

        model_order = [
            GEMINI_MODEL,
            GEMINI_FAST_MODEL,
            GEMINI_BACKUP_MODEL
        ]

    else:

        model_order = [
            GEMINI_FAST_MODEL,
            GEMINI_MODEL,
            GEMINI_BACKUP_MODEL
        ]

    unique_models = []

    for model in model_order:

        if model and model not in unique_models:
            unique_models.append(model)

    token_limit = get_token_limit(message)

    for model in unique_models:

        pieces = []

        try:

            config = types.GenerateContentConfig(
                max_output_tokens=token_limit,
                temperature=0.3,
                system_instruction=SYSTEM_INSTRUCTION
            )

            if model == GEMINI_FAST_MODEL:

                try:

                    config = types.GenerateContentConfig(
                        max_output_tokens=token_limit,
                        temperature=0.3,
                        system_instruction=SYSTEM_INSTRUCTION,
                        thinking_config=types.ThinkingConfig(
                            thinking_level="LOW"
                        )
                    )

                except Exception:
                    pass

            logger.info(
                "Gemini model: %s",
                model
            )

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

        except Exception as error:

            logger.warning(
                "Gemini model %s failed: %s",
                model,
                type(error).__name__
            )

            if pieces:
                yield "".join(pieces)
                return

    yield (
        "Alpha AI could not generate a response. "
        "Please try again later."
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
        "Authorization": (
            f"Bearer {MAGIC_HOUR_API_KEY}"
        ),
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
        "jpg", "jpeg", "png", "webp"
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
        raise RuntimeError("Project ID is missing.")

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
            "Magic Hour status: %s",
            status
        )

        if status in ("complete", "completed"):

            downloads = project.get("downloads", [])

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

        if status in ("complete", "completed"):

            downloads = project.get("downloads", [])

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

        credits = result.get("estimated_credits")

        if credits is not None:

            return (
                f"Estimated cost: {credits} credits. "
                "Check your balance before generating."
            )

        return f"Estimate response: {result}"

    except Exception as error:

        return f"Could not estimate credits: {error}"


def check_magic_account():

    try:

        return str(
            magic_request(
                "GET",
                "/v1/account"
            )
        )

    except Exception as error:

        return f"Could not check account: {error}"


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

        conversation_id = create_conversation(owner)

    previous_messages = load_messages(
        conversation_id
    )

    # Store the original question for chat history.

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
        "Alpha is checking your question..."
    )

    # ========================================================
    # UNIVERSAL QUESTION CORRECTION
    # ========================================================

    understood_message = correct_user_question(
        message,
        previous_messages
    )

    if not understood_message:
        understood_message = message

    logger.info(
        "Original question received and normalized."
    )

    # ========================================================
    # GENERATE ANSWER USING CORRECTED QUESTION
    # ========================================================

    answer = ""

    for partial_answer in stream_chat_response(
        previous_messages,
        understood_message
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

    # ========================================================
    # IMAGE SEARCH USING CORRECTED QUESTION
    # ========================================================

    gallery_items = []
    visual_status = "Answer ready."

    if should_make_visuals(understood_message):

        try:

            (
                gallery_items,
                answer,
                visual_status
            ) = build_inline_answer(
                understood_message,
                answer
            )

        except Exception:

            logger.exception(
                "Visual search failed"
            )

            visual_status = (
                "Text answer ready. Images unavailable."
            )

    # ========================================================
    # SAVE FINAL RESPONSE
    # ========================================================

    history[-1] = {
        "role": "assistant",
        "content": answer
    }

    save_message(
        conversation_id,
        "assistant",
        answer
    )

    yield (
        history,
        "",
        conversation_id,
        gallery_items,
        visual_status
    )


# ============================================================
# CHAT HISTORY UI
# ============================================================

def refresh_conversations(owner):

    return gr.update(
        choices=get_conversations(owner)
    )


def new_chat(owner):

    conversation_id = create_conversation(owner)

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
        "Previous text conversation restored."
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
        delete_conversation(conversation_id)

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
    font-family:
        "Noto Color Emoji",
        "Apple Color Emoji",
        "Segoe UI Emoji",
        sans-serif;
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

#chatbot,
#chatbot * {
    font-family:
        "Noto Color Emoji",
        "Apple Color Emoji",
        "Segoe UI Emoji",
        sans-serif;
}

button {
    border-radius: 10px !important;
}

#visual-gallery {
    border-radius: 14px;
}
"""


# ============================================================
# ALPHA AI INTERFACE
# ============================================================

with gr.Blocks(
    title="Alpha AI - Think Beyond Limits",
    css=CUSTOM_CSS,
    theme=gr.themes.Soft()
) as demo:

    owner_state = gr.State(
        value=str(uuid.uuid4())
    )

    conversation_state = gr.State(
        value=None
    )

    gr.Markdown(
        "# 🚀 ALPHA AI",
        elem_id="alpha-title"
    )

    gr.Markdown(
        "### 🌍 THINK BEYOND LIMITS",
        elem_id="alpha-subtitle"
    )

    with gr.Tabs():

        # ====================================================
        # AI CHAT
        # ====================================================

        with gr.Tab("💬 AI Chat"):

            chatbot = gr.Chatbot(
                label="Alpha Conversation",
                height=600,
                elem_id="chatbot",
                layout="panel"
            )

            message_box = gr.Textbox(
                label="Message Alpha AI",
                placeholder="Ask Alpha anything... 🚀",
                lines=2
            )

            with gr.Row():

                send_button = gr.Button(
                    "🚀 Send",
                    variant="primary"
                )

                clear_button = gr.Button(
                    "➕ New Chat"
                )

            visual_gallery = gr.Gallery(
                label="🌍 Images found by Alpha",
                columns=2,
                height="auto",
                object_fit="contain",
                allow_preview=True,
                visible=True,
                elem_id="visual-gallery"
            )

            visual_status = gr.Textbox(
                label="Image Search Status",
                lines=2,
                interactive=False
            )

            with gr.Row():

                conversation_dropdown = gr.Dropdown(
                    label="📚 Chat History",
                    choices=[],
                    interactive=True
                )

                refresh_button = gr.Button(
                    "🔄 Refresh History"
                )

            with gr.Row():

                rename_box = gr.Textbox(
                    label="New chat title"
                )

                rename_button = gr.Button(
                    "✏️ Rename Chat"
                )

                delete_button = gr.Button(
                    "🗑️ Delete Chat",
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

        # ====================================================
        # AI IMAGE GENERATOR
        # ====================================================

        with gr.Tab("🎨 AI Image Generator"):

            gr.Markdown(
                "## 🎨 Create Images with Alpha AI"
            )

            image_prompt = gr.Textbox(
                label="Image Prompt",
                placeholder="Describe the image you want...",
                lines=4
            )

            image_button = gr.Button(
                "✨ Generate Image",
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

                path = generate_image(prompt)

                return path, path

            image_button.click(
                create_image_tab,
                inputs=[image_prompt],
                outputs=[
                    generated_image,
                    image_download
                ]
            )

        # ====================================================
        # IMAGE SEARCH AND MERGE
        # ====================================================

        with gr.Tab("🖼️ Image Search & Merge"):

            gr.Markdown(
                """
## 🖼️ Image Search and Image Merger

Search real images through:

- Openverse
- Wikimedia Commons
- NASA Images API

You can also combine up to three images.
"""
            )

            manual_search = gr.Textbox(
                label="Search images",
                placeholder="Example: Jupiter, human heart, plants..."
            )

            manual_search_button = gr.Button(
                "🔍 Search Images",
                variant="primary"
            )

            manual_gallery = gr.Gallery(
                label="Search Results",
                columns=2,
                height="auto",
                allow_preview=True
            )

            manual_search_status = gr.Textbox(
                label="Search Status",
                interactive=False
            )

            def manual_image_search(query):

                if not query or not query.strip():

                    return [], "Enter a search topic."

                # Correct spelling before searching all sources.

                corrected_query = correct_user_question(
                    query
                )

                if not corrected_query:
                    corrected_query = query

                results = search_images(
                    corrected_query,
                    limit=MAX_GALLERY_IMAGES,
                    topic=corrected_query
                )

                gallery = download_multiple_images(
                    results
                )

                return (
                    gallery,
                    (
                        f"Search: {corrected_query}\n"
                        f"Found {len(gallery)} downloadable images "
                        "from Openverse, Wikimedia and NASA."
                    )
                )

            manual_search_button.click(
                manual_image_search,
                inputs=[manual_search],
                outputs=[
                    manual_gallery,
                    manual_search_status
                ]
            )

            gr.Markdown("### 🧩 Combine up to three images")

            with gr.Row():

                merge_image_1 = gr.Image(
                    label="Image 1",
                    type="filepath"
                )

                merge_image_2 = gr.Image(
                    label="Image 2",
                    type="filepath"
                )

                merge_image_3 = gr.Image(
                    label="Image 3",
                    type="filepath"
                )

            merge_button = gr.Button(
                "🧩 Merge Images",
                variant="primary"
            )

            merged_image = gr.Image(
                label="Merged Image",
                type="filepath"
            )

            merged_download = gr.File(
                label="Download Merged Image"
            )

            merge_button.click(
                merge_images_tab,
                inputs=[
                    merge_image_1,
                    merge_image_2,
                    merge_image_3
                ],
                outputs=[
                    merged_image,
                    merged_download
                ]
            )

        # ====================================================
        # AI VIDEO GENERATOR
        # ====================================================

        with gr.Tab("🎬 AI Video Generator"):

            gr.Markdown(
                """
## 🎬 Magic Hour Video Generation

Generate videos here. Normal AI Chat questions
will not start video generation.
"""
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
                placeholder="Describe your video...",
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
                    "💳 Estimate Credits"
                )

                account_button = gr.Button(
                    "👤 Check Magic Hour Account"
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
                "🎬 Generate Video",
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

        # ====================================================
        # RECOVER VIDEO
        # ====================================================

        with gr.Tab("♻️ Recover Video"):

            gr.Markdown(
                """
## ♻️ Recover an Existing Video

Enter the original Magic Hour Project ID.
This checks the existing project and does not
create another video.
"""
            )

            recovery_project_id = gr.Textbox(
                label="Existing Magic Hour Project ID",
                placeholder="Enter your project ID..."
            )

            recover_button = gr.Button(
                "🔄 Check and Recover Video",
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

        # ====================================================
        # ABOUT ALPHA
        # ====================================================

        with gr.Tab("ℹ️ About Alpha"):

            gr.Markdown(
                """
# 🚀 About Alpha AI

**Alpha AI — THINK BEYOND LIMITS**

### 🧠 Artificial Intelligence
- Gemini AI conversations
- Fast model routing
- Adaptive response lengths
- Streaming responses
- Universal spelling correction
- Grammar and typing correction
- Unicode emoji support
- Conversation history

### 📚 Education
- Mathematics and science
- Educational explanations
- Scientific diagrams
- Biology images
- Educational image search

### 🌍 Real Image Search
- Openverse image search
- Wikimedia Commons search
- NASA Images API search
- Three-source image search
- Multi-query search
- Concurrent search
- Image relevance ranking
- Educational diagram search
- Creator attribution
- Licence information
- Inline images in AI Chat

### 🎨 Image Generation
- Cloudflare FLUX image generation

### 🧩 Image Editing
- Combine up to three images
- Download merged images

### 🎬 Video Generation
- Magic Hour text-to-video
- Magic Hour image-to-video
- Video recovery
- Credit estimation
- Account checking
- MP4 downloads

### 💬 Chat History
- SQLite conversation storage
- Create conversations
- Restore conversations
- Rename conversations
- Delete conversations

### ⚙️ Technologies
- Google Gemini
- Openverse
- Wikimedia Commons
- NASA Images API
- Python
- Pillow
- Cloudflare Workers AI
- Magic Hour
- Gradio

**THINK BEYOND LIMITS. 🌌**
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
        show_error=True
    )
