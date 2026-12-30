import os
import re
import ast
import math
import time
import uuid
import json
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
# ALPHA AI — THINK BEYOND LIMITS
# Image search: Unsplash + Pixabay + Wikimedia + Openverse + NASA
# ============================================================

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("alpha_ai")

APP_NAME = "Alpha AI"
PORT = int(os.getenv("PORT", "10000"))
REQUEST_TIMEOUT = 12

MIN_OUTPUT_TOKENS = 500
NORMAL_OUTPUT_TOKENS = 2096
MAX_OUTPUT_TOKENS = 4096

MAX_GALLERY_IMAGES = 10
IMAGE_DOWNLOAD_WORKERS = 6
IMAGE_SEARCH_WORKERS = 12

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
GEMINI_FAST_MODEL = os.getenv("GEMINI_FAST_MODEL", "gemini-3.5-flash-lite")
GEMINI_BACKUP_MODEL = os.getenv("GEMINI_BACKUP_MODEL", "gemini-3.5-flash-lite")
gemini_client = genai.Client(api_key=GEMINI_API_KEY) if GEMINI_API_KEY else None

CLOUDFLARE_API_TOKEN = os.getenv("CLOUDFLARE_API_TOKEN", "")
CLOUDFLARE_ACCOUNT_ID = os.getenv("CLOUDFLARE_ACCOUNT_ID", "")
IMAGE_MODEL = os.getenv("IMAGE_MODEL", "@cf/black-forest-labs/flux-1-schnell")

MAGIC_HOUR_API_KEY = os.getenv("MAGIC_HOUR_API_KEY", "")
MAGIC_HOUR_BASE_URL = "https://api.magichour.ai"
MAGIC_HOUR_VIDEO_MODEL = os.getenv("MAGIC_HOUR_VIDEO_MODEL", "ltx-2.5")
MAGIC_HOUR_VIDEO_RESOLUTION = os.getenv("MAGIC_HOUR_VIDEO_RESOLUTION", "480p")

# Optional keys: Alpha still works with Wikimedia and Openverse if these are blank.
UNSPLASH_ACCESS_KEY = os.getenv("UNSPLASH_ACCESS_KEY", "").strip()
PIXABAY_API_KEY = os.getenv("PIXABAY_API_KEY", "").strip()

DATABASE_PATH = os.getenv("DATABASE_PATH", "alpha_data/alpha.db")
IMAGE_FOLDER = Path(tempfile.gettempdir()) / "alpha_visuals"
VIDEO_FOLDER = Path("/tmp/alpha_generated")
IMAGE_FOLDER.mkdir(parents=True, exist_ok=True)
VIDEO_FOLDER.mkdir(parents=True, exist_ok=True)
Path(DATABASE_PATH).parent.mkdir(parents=True, exist_ok=True)


# ============================================================
# DATABASE AND CONVERSATIONS
# ============================================================

def get_db():
    connection = sqlite3.connect(DATABASE_PATH, timeout=30)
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
        db.execute("CREATE INDEX IF NOT EXISTS idx_messages_conversation ON messages(conversation_id)")
        db.execute("CREATE INDEX IF NOT EXISTS idx_conversations_owner ON conversations(owner)")


initialize_database()


def create_conversation(owner):
    conversation_id = str(uuid.uuid4())
    with get_db() as db:
        db.execute(
            "INSERT INTO conversations (id, owner, title) VALUES (?, ?, ?)",
            (conversation_id, owner, "New conversation")
        )
    return conversation_id


def get_conversations(owner):
    with get_db() as db:
        rows = db.execute(
            "SELECT id, title FROM conversations WHERE owner = ? ORDER BY created_at DESC",
            (owner,)
        ).fetchall()
    return [(row["title"], row["id"]) for row in rows]


def save_message(conversation_id, role, content):
    with get_db() as db:
        db.execute(
            "INSERT INTO messages (conversation_id, role, content) VALUES (?, ?, ?)",
            (conversation_id, role, content)
        )


def load_messages(conversation_id):
    with get_db() as db:
        rows = db.execute(
            "SELECT role, content FROM messages WHERE conversation_id = ? ORDER BY id",
            (conversation_id,)
        ).fetchall()
    return [{"role": row["role"], "content": row["content"]} for row in rows]


def rename_conversation(conversation_id, title):
    with get_db() as db:
        db.execute(
            "UPDATE conversations SET title = ? WHERE id = ?",
            (title[:80], conversation_id)
        )


def delete_conversation(conversation_id):
    with get_db() as db:
        db.execute("DELETE FROM messages WHERE conversation_id = ?", (conversation_id,))
        db.execute("DELETE FROM conversations WHERE id = ?", (conversation_id,))


# ============================================================
# QUESTION CORRECTION
# ============================================================

def correct_user_question(message, history=None):
    original = (message or "").strip()
    if not original or not gemini_client:
        return original

    context = []
    for item in (history or [])[-4:]:
        role = item.get("role", "")
        content = item.get("content", "")
        if isinstance(content, str) and content.strip():
            context.append(f"{role}: {content[:500]}")

    prompt = f"""
You are a spelling, grammar and language normalization engine.
Correct obvious spelling, typing and grammar errors while preserving
the user's exact meaning. Preserve numbers, equations, code and URLs.
Do not answer, translate, or add information. If uncertain, keep original.
Return only the corrected message.

Recent context:
{chr(10).join(context)}

Original message:
{original}
"""
    for model in dict.fromkeys([GEMINI_FAST_MODEL, GEMINI_MODEL, GEMINI_BACKUP_MODEL]):
        if not model:
            continue
        try:
            response = gemini_client.models.generate_content(
                model=model,
                contents=prompt,
                config=types.GenerateContentConfig(temperature=0.0, max_output_tokens=500)
            )
            corrected = (getattr(response, "text", "") or "").strip().strip('"').strip("'")
            if corrected and len(corrected) <= max(len(original) * 3, 1000):
                return corrected
        except Exception as error:
            logger.warning("Question correction failed (%s): %s", model, type(error).__name__)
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
                if isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
                    return node.value
                raise ValueError("Invalid number")
            if isinstance(node, ast.BinOp):
                op = type(node.op)
                if op not in ALLOWED_OPERATORS:
                    raise ValueError("Unsupported operator")
                left, right = evaluate(node.left), evaluate(node.right)
                if op == ast.Pow and (abs(right) > 100 or abs(left) > 100000):
                    raise ValueError("Exponent too large")
                result = ALLOWED_OPERATORS[op](left, right)
                if isinstance(result, complex) or abs(result) > 1e100:
                    raise ValueError("Invalid result")
                return result
            if isinstance(node, ast.UnaryOp):
                op = type(node.op)
                if op not in ALLOWED_OPERATORS:
                    raise ValueError("Unsupported operator")
                return ALLOWED_OPERATORS[op](evaluate(node.operand))
            raise ValueError("Invalid expression")

        result = evaluate(tree)
        if not math.isfinite(float(result)):
            return None
        return str(result)
    except Exception:
        return None


# ============================================================
# RESPONSE LENGTH AND VISUAL TOPIC RULES
# ============================================================

SHORT_REQUEST_WORDS = [
    "briefly", "short answer", "in one line", "one sentence",
    "quick answer", "keep it short", "very short"
]
LONG_REQUEST_WORDS = [
    "comprehensive", "deeply", "advanced", "step by step", "derive",
    "proof", "in detail", "analyze", "analyse", "research",
    "explain fully", "detailed explanation", "detailed answer",
    "complete guide", "in depth", "full explanation",
    "technical analysis", "everything about", "full code",
    "write full code", "complete code", "complete application",
    "full application", "entire code"
]


def get_token_limit(message):
    text = (message or "").lower().strip()
    if text in ["hi", "hello", "hey", "thanks", "thank you", "good morning", "good night"]:
        return MIN_OUTPUT_TOKENS
    if any(word in text for word in SHORT_REQUEST_WORDS):
        return MIN_OUTPUT_TOKENS
    if any(word in text for word in LONG_REQUEST_WORDS) or len(text.split()) > 45:
        return MAX_OUTPUT_TOKENS
    return NORMAL_OUTPUT_TOKENS


def is_complex_question(message):
    text = (message or "").lower()
    return any(word in text for word in LONG_REQUEST_WORDS) or len(text.split()) > 45


MATH_EXCLUSION = re.compile(
    r"\b(math|maths|mathematics|algebra|calculus|trigonometry|geometry|statistics|"
    r"probability|differentiation|integration|quadratic equation|linear equation|arithmetic)\b", re.I
)
PHYSICS_EXCLUSION = re.compile(
    r"\b(physics|thermodynamics|electromagnetism|electrostatics|kinematics|dynamics|"
    r"rotational motion|projectile motion|newton laws|laws of motion|fluid mechanics|"
    r"gravitation|work energy power|current electricity|magnetic field|wave optics|"
    r"ray optics|simple harmonic motion|mechanics)\b", re.I
)
CHEMISTRY_EXCLUSION = re.compile(
    r"\b(chemistry|thermochemistry|chemical equilibrium|chemical bonding|organic chemistry|"
    r"inorganic chemistry|physical chemistry|chemical kinetics|electrochemistry|redox reaction|"
    r"periodic properties|hydrocarbon|iupac nomenclature|isomerism|buffer solution|"
    r"equilibrium constant|enthalpy)\b", re.I
)


def is_excluded_study_question(message):
    return bool(
        MATH_EXCLUSION.search(message or "")
        or PHYSICS_EXCLUSION.search(message or "")
        or CHEMISTRY_EXCLUSION.search(message or "")
    )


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
    "plant": ("photo", "ordinary green plants growing in soil on Earth, garden, daylight"),
    "plants": ("photo", "ordinary green plants growing in soil on Earth, garden, daylight"),
    "flower": ("photo", "Flowers growing outdoors on Earth"),
    "flowers": ("photo", "Flowers growing outdoors on Earth"),
    "dinosaur": ("photo", "Dinosaur scientific reconstruction"),
    "fossil": ("photo", "Fossil"),
    "ocean": ("photo", "Ocean underwater"),
    "ecosystem": ("photo", "Natural ecosystem on Earth"),
    "forest": ("photo", "Forest nature on Earth"),
    "desert": ("photo", "Desert landscape on Earth"),
    "mountain": ("photo", "Mountain landscape on Earth"),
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


def normalize_text(text):
    text = (text or "").lower()
    text = re.sub(r"[^a-z0-9\s-]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def detect_visual_topic(message):
    text = normalize_text(message)
    for topic in sorted(VISUAL_TOPICS, key=len, reverse=True):
        if re.search(r"\b" + re.escape(topic) + r"\b", text):
            return topic, VISUAL_TOPICS[topic]
    return None, None


SEARCH_IMAGE_INTENT = re.compile(
    r"\b(find|search|show|display|get|give me)\b.{0,70}\b(images?|photos?|pictures?)\b|"
    r"\b(images?|photos?|pictures?)\b.{0,70}\b(of|for|about)\b", re.I
)
EXPLICIT_AI_IMAGE_INTENT = re.compile(
    r"\b(generate|create|draw|make)\b.{0,60}\b(image|picture|illustration|artwork)\b", re.I
)


def image_search_query(message):
    query = (message or "").strip()
    query = re.sub(
        r"^(please\s+)?(tell me about|what is|what are|who is|who was|where is|"
        r"explain|describe|show me|find|search for|search|give me information about)\s+",
        "", query, flags=re.I
    )
    return query.strip(" ?.!,")[:160] or (message or "")[:160]


# ============================================================
# INTELLIGENT VISUAL CLASSIFICATION
# ============================================================

def parse_json_object(text):
    if not text:
        return None
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.I)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        data = json.loads(cleaned)
        return data if isinstance(data, dict) else None
    except Exception:
        match = re.search(r"\{.*\}", cleaned, flags=re.S)
        if not match:
            return None
        try:
            data = json.loads(match.group(0))
            return data if isinstance(data, dict) else None
        except Exception:
            return None


def classify_visual_request_rules(message):
    text = (message or "").strip()
    if not text:
        return {"type": "none", "query": "", "topic": ""}
    if re.fullmatch(r"(hi|hello|hey|thanks|thank you|good morning|good night)[!. ]*", text, re.I):
        return {"type": "none", "query": "", "topic": ""}
    if calculate_expression(text) is not None or is_excluded_study_question(text):
        return {"type": "none", "query": "", "topic": ""}
    if EXPLICIT_AI_IMAGE_INTENT.search(text):
        return {"type": "none", "query": "", "topic": ""}

    topic, details = detect_visual_topic(text)
    if SEARCH_IMAGE_INTENT.search(text):
        query = image_search_query(text)
        return {"type": "photo", "query": query, "topic": topic or query}
    if topic and details:
        visual_type, query = details
        return {"type": visual_type, "query": query, "topic": topic}
    if len(text.split()) <= 3:
        query = image_search_query(text)
        return {"type": "photo", "query": query, "topic": query}
    return {"type": "none", "query": "", "topic": ""}


def classify_visual_request(message, history=None):
    text = (message or "").strip()
    if not text:
        return {"type": "none", "query": "", "topic": ""}
    if calculate_expression(text) is not None or is_excluded_study_question(text):
        return {"type": "none", "query": "", "topic": ""}
    if EXPLICIT_AI_IMAGE_INTENT.search(text):
        return {"type": "none", "query": "", "topic": ""}

    fallback = classify_visual_request_rules(text)
    if not gemini_client:
        return fallback

    # Protect ordinary "plants" from being interpreted as space plants.
    # Space imagery is only selected when the user explicitly mentions space.
    normalized = normalize_text(text)
    if normalized in ("plant", "plants", "show me plants", "show plants", "what are plants"):
        return {
            "type": "photo",
            "query": "ordinary terrestrial plants growing in soil outdoors on Earth, garden plants, trees and flowers, natural daylight",
            "topic": "plants"
        }

    context_lines = []
    for item in (history or [])[-3:]:
        role = item.get("role", "")
        content = item.get("content", "")
        if isinstance(content, str) and content.strip():
            context_lines.append(f"{role}: {content[:250]}")

    prompt = f"""
You are Alpha AI's visual relevance classifier.
Return ONLY JSON with keys type, query, topic:
{{"type":"photo"|"diagram"|"none","query":"precise search query","topic":"main subject"}}

Rules:
- photo: real-world subjects, animals, ordinary plants, places, objects,
  vehicles, landmarks, historical people, space photographs, products.
- diagram: anatomy, biology structures, processes, systems, labelled
  educational illustrations, engineering layouts.
- none: greetings, abstract questions, writing, code, calculations,
  pure mathematics, or questions where images add no value.
- IMPORTANT: The word "plant" or "plants" by itself means ordinary plants
  growing on Earth in soil, gardens, fields, forests or pots.
- Only search for plants in space if the user explicitly says space,
  spacecraft, space station, microgravity or extraterrestrial.
- Never add space, planets, astronauts or spacecraft to ordinary plant queries.
- For ordinary animals, objects, people and nature, assume Earth unless
  the user explicitly asks for a different environment.
- Make a specific search query. If uncertain, choose none.
- JSON only, no Markdown.

Recent context:
{chr(10).join(context_lines)}

User question:
{text}
"""
    for model in dict.fromkeys([GEMINI_FAST_MODEL, GEMINI_MODEL]):
        try:
            response = gemini_client.models.generate_content(
                model=model,
                contents=prompt,
                config=types.GenerateContentConfig(temperature=0.0, max_output_tokens=180)
            )
            data = parse_json_object(getattr(response, "text", "") or "")
            if not data:
                continue
            visual_type = str(data.get("type", "none")).lower().strip()
            if visual_type not in ("photo", "diagram", "none"):
                continue
            query = str(data.get("query", "") or "").strip()[:180]
            topic = str(data.get("topic", "") or "").strip()[:100]
            if visual_type == "none" or not query:
                return {"type": "none", "query": "", "topic": topic}
            return {"type": visual_type, "query": query, "topic": topic or query}
        except Exception as error:
            logger.warning("Gemini visual classification failed (%s)", type(error).__name__)
    return fallback


def should_make_visuals(message, history=None):
    return classify_visual_request(message, history)["type"] in ("photo", "diagram")


# ============================================================
# IMAGE SEARCH QUERY EXPANSION AND RELEVANCE
# ============================================================

BROAD_VISUAL_QUERIES = {
    "plant": [
        "ordinary green plants growing in soil on Earth",
        "garden plants trees shrubs flowers outdoors",
        "potted plants and flowering plants natural daylight"
    ],
    "plants": [
        "ordinary green plants growing in soil on Earth",
        "garden plants trees shrubs flowers outdoors",
        "potted plants and flowering plants natural daylight"
    ],
    "animal": ["wild mammals", "birds wildlife", "marine animals"],
    "animals": ["wild mammals", "birds wildlife", "marine animals"],
    "wildlife": ["wild mammals", "birds wildlife", "marine wildlife"],
    "ocean": ["ocean underwater photography", "coral reefs marine life", "deep sea animals"]
}

DIAGRAM_SEARCH_VARIANTS = {
    "heart": ["human heart labelled anatomy diagram", "heart chambers educational illustration"],
    "human heart": ["human heart labelled anatomy diagram", "heart chambers educational illustration"],
    "brain": ["human brain labelled anatomy diagram", "brain cerebrum cerebellum brainstem diagram"],
    "lungs": ["human lungs labelled anatomy diagram", "respiratory system bronchi alveoli diagram"],
    "photosynthesis": ["photosynthesis labelled educational diagram", "chloroplast photosynthesis diagram"],
    "water cycle": ["water cycle labelled educational diagram", "evaporation condensation precipitation diagram"],
    "solar system": ["solar system labelled planets educational diagram", "solar system planets orbit diagram"],
    "plant cell": ["plant cell labelled educational diagram", "plant cell organelles structure"],
    "animal cell": ["animal cell labelled educational diagram", "animal cell organelles structure"],
    "dna": ["DNA double helix labelled diagram", "DNA structure base pairs diagram"]
}


def build_multi_search_queries(query, topic=None, visual_type="photo"):
    normalized_topic = normalize_text(topic or query)
    queries = list(BROAD_VISUAL_QUERIES.get(normalized_topic, []))
    if visual_type == "diagram":
        queries.extend(DIAGRAM_SEARCH_VARIANTS.get(
            normalized_topic,
            [normalized_topic + " labelled educational diagram", normalized_topic + " scientific illustration"]
        ))
    queries.append(query)
    unique, seen = [], set()
    for item in queries:
        key = normalize_text(item)
        if key and key not in seen:
            seen.add(key)
            unique.append(item)
    return unique[:5]


TOPIC_SYNONYMS = {
    "heart": ["cardiac", "cardiovascular", "atria", "ventricles", "aorta", "valves"],
    "brain": ["cerebrum", "cerebellum", "brainstem", "neuron", "anatomy"],
    "lungs": ["bronchi", "bronchioles", "alveoli", "trachea", "respiratory"],
    "solar system": ["planets", "sun", "mercury", "venus", "earth", "mars", "jupiter", "saturn", "astronomy"],
    "photosynthesis": ["chloroplast", "chlorophyll", "glucose", "calvin cycle"]
}


def get_item_text(item):
    parts = [item.get("title", ""), item.get("description", ""), item.get("creator", "")]
    for tag in item.get("tags", []) or []:
        parts.append(tag.get("name", "") if isinstance(tag, dict) else str(tag))
    return normalize_text(" ".join(parts))


def score_image_relevance(item, query, visual_type, topic=None):
    subject = normalize_text(topic or query)
    item_text = get_item_text(item)
    title = normalize_text(item.get("title", ""))
    if not item_text:
        return 0.0

    words = set(item_text.split())
    subject_words = set(subject.split())
    score = 0.0
    if subject and subject in item_text:
        score += 2.5
    score += len(subject_words.intersection(words)) * 1.2
    if subject and subject in title:
        score += 1.5
    for synonym in TOPIC_SYNONYMS.get(subject, []):
        if synonym in item_text:
            score += 0.5
    if visual_type == "diagram":
        diagram_terms = {
            "diagram", "labelled", "labeled", "anatomy", "structure",
            "educational", "scientific", "illustration", "schematic", "chart"
        }
        if words.intersection(diagram_terms):
            score += 1.5

    # Ordinary plants must not be mixed with space-grown plants.
    if subject in ("plant", "plants"):
        forbidden = {"space", "astronaut", "iss", "microgravity", "spacecraft", "space station"}
        if words.intersection(forbidden):
            return 0.0
        if words.intersection({"garden", "soil", "outdoor", "outdoors", "tree", "trees", "flower", "flowers", "leaf", "leaves", "field", "earth"}):
            score += 2.0
    return score


# ============================================================
# IMAGE PROVIDER ADAPTERS
# ============================================================

OPENVERSE_API = "https://api.openverse.org/v1/images/"
WIKIMEDIA_API = "https://commons.wikimedia.org/w/api.php"
NASA_API = "https://images-api.nasa.gov/search"
UNSPLASH_API = "https://api.unsplash.com/search/photos"
PIXABAY_API = "https://pixabay.com/api/"


def standard_image_item(image_url, title, description="", creator="Creator not listed",
                        license_name="Check original licence", license_url="",
                        source_url="", tags=None, image_source="Unknown"):
    return {
        "image_url": image_url,
        "title": title or "Untitled image",
        "description": description or "",
        "creator": creator or "Creator not listed",
        "license": license_name or "Check original licence",
        "license_url": license_url or "",
        "source_url": source_url or "",
        "tags": tags or [],
        "image_source": image_source
    }


def search_openverse_once(query, page_size=15):
    try:
        response = requests.get(
            OPENVERSE_API,
            params={"q": query[:180], "page_size": page_size, "mature": "false"},
            headers={"User-Agent": "AlphaAI/3.0 (image search)"},
            timeout=REQUEST_TIMEOUT
        )
        response.raise_for_status()
        results = []
        for item in response.json().get("results", []):
            results.append(standard_image_item(
                item.get("thumbnail") or item.get("url"),
                item.get("title"),
                item.get("description"),
                item.get("creator"),
                item.get("license"),
                item.get("license_url"),
                item.get("foreign_landing_url"),
                item.get("tags", []),
                "Openverse"
            ))
        return results
    except Exception as error:
        logger.warning("Openverse search failed: %s", type(error).__name__)
        return []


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
            headers={"User-Agent": "AlphaAI/3.0 (contact: support@alphaai.example)"},
            timeout=REQUEST_TIMEOUT
        )
        response.raise_for_status()
        pages = response.json().get("query", {}).get("pages", {})
        results = []
        for page in pages.values():
            info = (page.get("imageinfo") or [{}])[0]
            image_url = info.get("thumburl") or info.get("url")
            if not image_url:
                continue
            metadata = info.get("extmetadata", {})

            def meta(key):
                value = metadata.get(key, {})
                return value.get("value", "") if isinstance(value, dict) else ""

            results.append(standard_image_item(
                image_url,
                page.get("title", "Wikimedia image"),
                meta("ImageDescription"),
                meta("Artist") or "Creator not listed",
                meta("LicenseShortName") or "Check original licence",
                meta("LicenseUrl"),
                info.get("descriptionurl", ""),
                [],
                "Wikimedia Commons"
            ))
        return results
    except Exception as error:
        logger.warning("Wikimedia search failed: %s", type(error).__name__)
        return []


def search_nasa_once(query, limit=15):
    try:
        response = requests.get(
            NASA_API,
            params={"q": query[:180], "media_type": "image", "page_size": limit},
            headers={"User-Agent": "AlphaAI/3.0"},
            timeout=REQUEST_TIMEOUT
        )
        response.raise_for_status()
        items = response.json().get("collection", {}).get("items", [])
        results = []
        for item in items:
            metadata = (item.get("data") or [{}])[0]
            links = item.get("links") or []
            image_url = next(
                (link.get("href") for link in links if link.get("rel") == "preview" and link.get("href")),
                None
            )
            if not image_url:
                continue
            nasa_id = metadata.get("nasa_id", "")
            results.append(standard_image_item(
                image_url,
                metadata.get("title", "NASA image"),
                metadata.get("description", ""),
                metadata.get("photographer") or metadata.get("center", "NASA"),
                "NASA media usage policy; check item-specific restrictions",
                "https://www.nasa.gov/nasa-brand-center/images-and-media/",
                f"https://images.nasa.gov/details/{nasa_id}" if nasa_id else "",
                [],
                "NASA"
            ))
        return results
    except Exception as error:
        logger.warning("NASA search failed: %s", type(error).__name__)
        return []


def search_unsplash_once(query, limit=12):
    """Unsplash API. Requires UNSPLASH_ACCESS_KEY; results link back to Unsplash."""
    if not UNSPLASH_ACCESS_KEY:
        return []
    try:
        response = requests.get(
            UNSPLASH_API,
            params={"query": query[:180], "per_page": limit, "orientation": "landscape"},
            headers={"Authorization": f"Client-ID {UNSPLASH_ACCESS_KEY}"},
            timeout=REQUEST_TIMEOUT
        )
        response.raise_for_status()
        results = []
        for item in response.json().get("results", []):
            urls = item.get("urls") or {}
            user = item.get("user") or {}
            links = item.get("links") or {}
            image_url = urls.get("regular") or urls.get("small") or urls.get("full")
            if not image_url:
                continue
            results.append(standard_image_item(
                image_url,
                item.get("alt_description") or item.get("description") or "Unsplash photograph",
                item.get("description") or "",
                user.get("name") or "Unsplash contributor",
                "Unsplash License",
                "https://unsplash.com/license",
                links.get("html") or "https://unsplash.com/",
                [],
                "Unsplash"
            ))
        return results
    except Exception as error:
        logger.warning("Unsplash search failed: %s", type(error).__name__)
        return []


def search_pixabay_once(query, limit=15):
    """Pixabay API. Requires PIXABAY_API_KEY; results link back to Pixabay."""
    if not PIXABAY_API_KEY:
        return []
    try:
        response = requests.get(
            PIXABAY_API,
            params={
                "key": PIXABAY_API_KEY,
                "q": query[:100],
                "image_type": "all",
                "safesearch": "true",
                "per_page": limit,
                "order": "popular"
            },
            headers={"User-Agent": "AlphaAI/3.0"},
            timeout=REQUEST_TIMEOUT
        )
        response.raise_for_status()
        results = []
        for item in response.json().get("hits", []):
            image_url = item.get("largeImageURL") or item.get("webformatURL")
            if not image_url:
                continue
            results.append(standard_image_item(
                image_url,
                item.get("tags") or "Pixabay image",
                item.get("tags") or "",
                item.get("user") or "Pixabay contributor",
                "Pixabay Content License; check current terms",
                "https://pixabay.com/service/license-summary/",
                item.get("pageURL") or "https://pixabay.com/",
                item.get("tags", "").split(","),
                "Pixabay"
            ))
        return results
    except Exception as error:
        logger.warning("Pixabay search failed: %s", type(error).__name__)
        return []


def canonical_image_url(url):
    try:
        parsed = urlparse(url)
        return (parsed.netloc.lower(), parsed.path.rstrip("/"))
    except Exception:
        return url


# ============================================================
# MULTI-SOURCE IMAGE SEARCH
# ============================================================

def search_images(query, limit=MAX_GALLERY_IMAGES, visual_type="photo", topic=None):
    topic = topic or query
    queries = build_multi_search_queries(query, topic, visual_type)
    all_results = []

    with ThreadPoolExecutor(max_workers=IMAGE_SEARCH_WORKERS) as executor:
        futures = []
        for search_query in queries:
            futures.append(executor.submit(search_openverse_once, search_query, 15))
            futures.append(executor.submit(search_wikimedia_once, search_query, 12))
            futures.append(executor.submit(search_nasa_once, search_query, 12))
            futures.append(executor.submit(search_unsplash_once, search_query, 12))
            futures.append(executor.submit(search_pixabay_once, search_query, 15))

        for future in as_completed(futures):
            try:
                all_results.extend(future.result())
            except Exception:
                continue

    usable, seen_urls, seen_titles = [], set(), set()
    for item in all_results:
        image_url = item.get("image_url", "")
        if not image_url or urlparse(image_url).scheme != "https":
            continue
        canonical = canonical_image_url(image_url)
        title_key = normalize_text(item.get("title", ""))
        if canonical in seen_urls or (title_key and title_key in seen_titles):
            continue

        score = score_image_relevance(item, query, visual_type, topic)
        minimum_score = 1.0 if visual_type == "diagram" else 0.8
        if score < minimum_score:
            continue

        seen_urls.add(canonical)
        if title_key:
            seen_titles.add(title_key)
        item["score"] = score
        usable.append(item)

    usable.sort(key=lambda item: item["score"], reverse=True)
    return usable[:limit]


def search_educational_diagram(topic, query=None):
    return search_images(query or topic, limit=MAX_GALLERY_IMAGES, visual_type="diagram", topic=topic)


# ============================================================
# IMAGE DOWNLOADS AND ATTRIBUTION
# ============================================================

def download_openverse_image(item):
    try:
        image_url = item["image_url"]
        if urlparse(image_url).scheme != "https":
            return None
        response = requests.get(
            image_url,
            headers={"User-Agent": "AlphaAI/3.0"},
            timeout=20,
            stream=True
        )
        response.raise_for_status()
        content_type = response.headers.get("Content-Type", "").lower()
        if not content_type.startswith("image/"):
            return None

        content = bytearray()
        for chunk in response.iter_content(chunk_size=65536):
            if chunk:
                content.extend(chunk)
                if len(content) > 12 * 1024 * 1024:
                    return None
        if not content:
            return None

        path = IMAGE_FOLDER / f"alpha_image_{uuid.uuid4().hex}.jpg"
        with Image.open(io.BytesIO(content)) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
            image.thumbnail((1100, 800))
            image.save(path, "JPEG", quality=88, optimize=True)
        return str(path)
    except Exception as error:
        logger.info("Image download failed: %s", type(error).__name__)
        return None


def download_multiple_images(results):
    if not results:
        return []
    with ThreadPoolExecutor(max_workers=IMAGE_DOWNLOAD_WORKERS) as executor:
        paths = list(executor.map(download_openverse_image, results))

    downloaded = []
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


def create_inline_image_markdown(results, maximum=2):
    blocks = []
    for item in results[:maximum]:
        image_url = item.get("image_url")
        if not image_url:
            continue
        title = re.sub(r"[\[\]\n\r]", "", item.get("title", "Related image"))[:100]
        source = item.get("source_url", "")
        license_name = item.get("license", "")
        creator = item.get("creator", "")
        image_source = item.get("image_source", "")
        block = (
            f"\n\n![{title}]({image_url})\n\n"
            f"*{title} — {creator} — {license_name} — {image_source}*"
        )
        if source:
            block += f" · [Original source]({source})"
        if item.get("license_url"):
            block += f" · [Licence information]({item['license_url']})"
        blocks.append(block)
    return "\n\n".join(blocks)


def insert_inline_visuals(answer, results):
    if not answer or not results:
        return answer
    inline = create_inline_image_markdown(results, maximum=2)
    if not inline:
        return answer
    paragraphs = answer.split("\n\n", 1)
    if len(paragraphs) == 2:
        return paragraphs[0] + inline + "\n\n" + paragraphs[1]
    return answer + inline


def build_inline_answer(message, answer, classification=None, history=None):
    classification = classification or classify_visual_request(message, history)
    visual_type = classification.get("type", "none")
    if visual_type == "none":
        return [], answer, "No additional visuals needed."

    query = classification.get("query", "")
    topic = classification.get("topic", query)
    if not query:
        return [], answer, "No image search query was selected."

    if visual_type == "diagram":
        results = search_educational_diagram(topic, query)
        label = "educational diagrams"
    else:
        results = search_images(query, limit=MAX_GALLERY_IMAGES, visual_type="photo", topic=topic)
        label = "related images"

    if not results:
        return [], answer, "No matching images found. Check provider API keys if needed."

    gallery = download_multiple_images(results)
    updated_answer = insert_inline_visuals(answer, results)
    return gallery, updated_answer, f"Found {len(gallery)} downloadable {label}."


# ============================================================
# CLOUDFLARE FLUX IMAGE GENERATION
# ============================================================

def generate_image(prompt):
    if not CLOUDFLARE_API_TOKEN or not CLOUDFLARE_ACCOUNT_ID:
        raise RuntimeError("Cloudflare image generation is not configured.")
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
        json={"prompt": prompt.strip()},
        timeout=180
    )
    response.raise_for_status()
    content_type = response.headers.get("Content-Type", "").lower()
    if "image" in content_type:
        image_bytes = response.content
    else:
        result = response.json()
        image_data = result.get("result", {}).get("image")
        if not image_data:
            raise RuntimeError("Cloudflare did not return an image.")
        image_bytes = base64.b64decode(image_data)
    output_path = IMAGE_FOLDER / f"alpha_flux_{uuid.uuid4().hex}.png"
    output_path.write_bytes(image_bytes)
    return str(output_path)


# ============================================================
# MERGE UP TO THREE IMAGES
# ============================================================

def merge_three_images(image_paths, output_path=None):
    paths = [path for path in image_paths if path and Path(path).exists()][:3]
    if len(paths) < 2:
        raise ValueError("Upload at least two images to merge.")
    canvas_width, canvas_height = 1500, 520
    panel_width = canvas_width // len(paths)
    canvas = Image.new("RGB", (canvas_width, canvas_height), "white")
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 22)
    except Exception:
        font = ImageFont.load_default()
    for index, path in enumerate(paths):
        try:
            with Image.open(path) as source:
                image = ImageOps.fit(source.convert("RGB"), (panel_width - 20, 430))
            x = index * panel_width + 10
            canvas.paste(image, (x, 10))
            draw.text((x + 5, 460), f"Image {index + 1}", fill="black", font=font)
        except Exception:
            continue
    output_path = output_path or (IMAGE_FOLDER / f"alpha_collage_{uuid.uuid4().hex}.jpg")
    canvas.save(output_path, "JPEG", quality=90)
    return str(output_path)


def merge_images_tab(image1, image2, image3):
    output = merge_three_images([image1, image2, image3])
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
- Use Unicode emojis naturally, not in every sentence.
- Use relevant science, space and technology emojis.
- Use country flag emojis where appropriate.
- Do not replace technical information with emojis.

IDENTITY:
You are Alpha AI, not another AI assistant.

VISUALS:
The application may insert relevant real images after the text response.
Do not claim to have generated them.

QUESTION CORRECTION:
The user's question may already have been normalized to correct
spelling and grammar. Answer the corrected question while preserving
the user's original intention.
"""


def stream_chat_response(history, message):
    if not gemini_client:
        yield "Gemini API key is not configured."
        return
    calculator_result = calculate_expression(message.strip())
    if calculator_result is not None:
        yield f"**Answer:** {calculator_result}"
        return

    contents = []
    for item in (history or [])[-8:]:
        role = item.get("role")
        content = item.get("content", "")
        if not isinstance(content, str):
            continue
        if role == "user":
            contents.append(types.Content(role="user", parts=[types.Part(text=content)]))
        elif role == "assistant":
            contents.append(types.Content(role="model", parts=[types.Part(text=content)]))
    contents.append(types.Content(role="user", parts=[types.Part(text=message)]))

    if is_complex_question(message):
        model_order = [GEMINI_MODEL, GEMINI_FAST_MODEL, GEMINI_BACKUP_MODEL]
    else:
        model_order = [GEMINI_FAST_MODEL, GEMINI_MODEL, GEMINI_BACKUP_MODEL]
    unique_models = list(dict.fromkeys([m for m in model_order if m]))
    token_limit = get_token_limit(message)

    for model in unique_models:
        pieces = []
        try:
            config_kwargs = {
                "max_output_tokens": token_limit,
                "temperature": 0.3,
                "system_instruction": SYSTEM_INSTRUCTION
            }
            if model == GEMINI_FAST_MODEL:
                try:
                    config_kwargs["thinking_config"] = types.ThinkingConfig(thinking_level="LOW")
                except Exception:
                    pass
            config = types.GenerateContentConfig(**config_kwargs)
            logger.info("Gemini model: %s", model)
            for chunk in gemini_client.models.generate_content_stream(
                model=model, contents=contents, config=config
            ):
                chunk_text = getattr(chunk, "text", None)
                if chunk_text:
                    pieces.append(chunk_text)
                    yield "".join(pieces)
            if pieces:
                return
        except Exception as error:
            logger.warning("Gemini model %s failed: %s", model, type(error).__name__)
            if pieces:
                yield "".join(pieces)
                return
    yield "Alpha AI could not generate a response. Please try again later."


# ============================================================
# MAGIC HOUR VIDEO GENERATION
# ============================================================

def magic_headers():
    if not MAGIC_HOUR_API_KEY:
        raise RuntimeError("Magic Hour API key is not configured.")
    return {"Authorization": f"Bearer {MAGIC_HOUR_API_KEY}", "Content-Type": "application/json"}


def magic_request(method, endpoint, **kwargs):
    response = requests.request(
        method, MAGIC_HOUR_BASE_URL + endpoint,
        headers=magic_headers(), timeout=90, **kwargs
    )
    if not response.ok:
        try:
            data = response.json()
            message = data.get("message", response.text[:500])
        except Exception:
            message = response.text[:500]
        raise RuntimeError(f"Magic Hour HTTP {response.status_code}: {message}")
    return response.json()


def magic_upload_image(image_path):
    if not image_path:
        return None
    extension = Path(image_path).suffix.lower().replace(".", "")
    if extension not in ("jpg", "jpeg", "png", "webp"):
        extension = "png"
    result = magic_request(
        "POST", "/v1/files/upload-urls",
        json={"items": [{"type": "image", "extension": extension}]}
    )
    items = result.get("items", [])
    if not items:
        raise RuntimeError("Magic Hour did not return an upload URL.")
    upload_url, file_path = items[0]["upload_url"], items[0]["file_path"]
    content_type = "image/jpeg" if extension in ("jpg", "jpeg") else f"image/{extension}"
    with open(image_path, "rb") as file:
        upload_response = requests.put(
            upload_url, data=file, headers={"Content-Type": content_type}, timeout=120
        )
    upload_response.raise_for_status()
    return file_path


def create_magic_video(prompt, seconds=5, mode="Text to Video", image_path=None, resolution=None):
    if not prompt or not prompt.strip():
        raise RuntimeError("Please enter a video prompt.")
    seconds = int(seconds)
    if seconds < 1 or seconds > 10:
        raise RuntimeError("Choose a duration between 1 and 10 seconds.")
    resolution = resolution or MAGIC_HOUR_VIDEO_RESOLUTION
    payload = {
        "name": "Alpha AI Video",
        "end_seconds": seconds,
        "model": MAGIC_HOUR_VIDEO_MODEL,
        "resolution": resolution,
        "audio": False,
        "style": {"prompt": prompt.strip()}
    }
    if mode == "Image to Video":
        if not image_path:
            raise RuntimeError("Upload an image for image-to-video generation.")
        payload["assets"] = {"image_file_path": magic_upload_image(image_path)}
        endpoint = "/v1/image-to-video"
    else:
        endpoint = "/v1/text-to-video"
    result = magic_request("POST", endpoint, json=payload)
    project_id = result.get("id") or result.get("project_id")
    if not project_id:
        raise RuntimeError("Magic Hour did not return a project ID.")
    return project_id


def save_video_project(owner, project_id):
    with get_db() as db:
        db.execute(
            "INSERT INTO video_projects (owner, project_id) VALUES (?, ?)",
            (owner, project_id)
        )


def get_magic_video_status(project_id):
    if not project_id:
        raise RuntimeError("Project ID is missing.")
    return magic_request("GET", f"/v1/video-projects/{project_id}")


def download_magic_video(video_url):
    if not video_url:
        raise RuntimeError("Video download URL is missing.")
    response = requests.get(video_url, timeout=300, stream=True)
    response.raise_for_status()
    output_path = VIDEO_FOLDER / f"alpha_video_{uuid.uuid4().hex}.mp4"
    with open(output_path, "wb") as file:
        for chunk in response.iter_content(chunk_size=1024 * 1024):
            if chunk:
                file.write(chunk)
    if not output_path.exists() or output_path.stat().st_size == 0:
        raise RuntimeError("Downloaded video file is empty.")
    return str(output_path)


def wait_for_magic_video(project_id, max_attempts=90, interval=10):
    for _ in range(max_attempts):
        project = get_magic_video_status(project_id)
        status = str(project.get("status", "unknown")).lower()
        logger.info("Magic Hour status: %s", status)
        if status in ("complete", "completed"):
            downloads = project.get("downloads", [])
            if not downloads:
                raise RuntimeError("Video completed but no download was returned.")
            return download_magic_video(downloads[0].get("url"))
        if status in ("error", "canceled", "cancelled", "failed"):
            raise RuntimeError(f"Video generation ended: {status}. {project.get('error', '')}")
        time.sleep(interval)
    raise TimeoutError(
        "Video is still rendering. Recover it later with Project ID: " + str(project_id)
    )


def generate_video(prompt, seconds, mode, image_path, resolution, owner):
    project_id = None
    try:
        yield "Submitting your video request...", None, None, ""
        project_id = create_magic_video(prompt, seconds, mode, image_path, resolution)
        save_video_project(owner, project_id)
        yield "Magic Hour accepted your request. Waiting for the finished MP4...", None, None, project_id
        video_path = wait_for_magic_video(project_id)
        yield "Your video is ready!", video_path, video_path, project_id
    except TimeoutError as error:
        yield str(error), None, None, project_id or ""
    except Exception as error:
        logger.exception("Video generation failed")
        yield f"Video generation failed: {error}", None, None, project_id or ""


def recover_video(project_id):
    try:
        if not project_id or not project_id.strip():
            raise RuntimeError("Enter your existing Magic Hour project ID.")
        project = get_magic_video_status(project_id.strip())
        status = str(project.get("status", "unknown")).lower()
        if status in ("complete", "completed"):
            downloads = project.get("downloads", [])
            if not downloads:
                raise RuntimeError("Video is complete but no download is available.")
            path = download_magic_video(downloads[0].get("url"))
            return "Video recovered successfully!", path, path
        if status in ("queued", "rendering", "draft", "processing", "pending"):
            return f"Video is still processing. Status: {status}. Try again later with the same Project ID.", None, None
        return f"Project status: {status}. Details: {project.get('error', '')}", None, None
    except Exception as error:
        return f"Could not recover video: {error}", None, None


def estimate_magic_video(seconds, mode, resolution):
    try:
        tool = "image-to-video" if mode == "Image to Video" else "text-to-video"
        result = magic_request(
            "GET", "/v1/estimate/video",
            params={
                "tool": tool, "model": MAGIC_HOUR_VIDEO_MODEL,
                "resolution": resolution, "end_seconds": int(seconds), "audio": False
            }
        )
        credits = result.get("estimated_credits")
        if credits is not None:
            return f"Estimated cost: {credits} credits. Check your balance before generating."
        return f"Estimate response: {result}"
    except Exception as error:
        return f"Could not estimate credits: {error}"


def check_magic_account():
    try:
        return str(magic_request("GET", "/v1/account"))
    except Exception as error:
        return f"Could not check account: {error}"


# ============================================================
# MAIN CHAT
# ============================================================

def chat_function(message, history, owner, conversation_id):
    history = history or []
    if not message or not message.strip():
        yield history, "", conversation_id, [], "Enter a message first."
        return
    if not conversation_id:
        conversation_id = create_conversation(owner)

    previous_messages = load_messages(conversation_id)
    save_message(conversation_id, "user", message)
    history.append({"role": "user", "content": message})
    history.append({"role": "assistant", "content": ""})
    yield history, "", conversation_id, [], "Alpha is checking your question..."

    understood_message = correct_user_question(message, previous_messages) or message
    logger.info("Original question received and normalized.")

    classification_pool = ThreadPoolExecutor(max_workers=1)
    classification_future = classification_pool.submit(
        classify_visual_request, understood_message, previous_messages
    )

    answer = ""
    for partial_answer in stream_chat_response(previous_messages, understood_message):
        answer = partial_answer
        history[-1] = {"role": "assistant", "content": answer}
        yield history, "", conversation_id, [], "Generating answer..."

    if not answer:
        answer = "No response received."

    gallery_items, visual_status = [], "Answer ready."
    try:
        classification = classification_future.result(timeout=35)
        if classification.get("type") in ("photo", "diagram"):
            gallery_items, answer, visual_status = build_inline_answer(
                understood_message, answer, classification=classification, history=previous_messages
            )
        else:
            visual_status = "No additional visuals needed."
    except Exception:
        logger.exception("Visual classification or search failed")
        visual_status = "Text answer ready. Images unavailable."
    finally:
        classification_pool.shutdown(wait=False, cancel_futures=True)

    history[-1] = {"role": "assistant", "content": answer}
    save_message(conversation_id, "assistant", answer)
    yield history, "", conversation_id, gallery_items, visual_status


# ============================================================
# CHAT HISTORY UI HELPERS
# ============================================================

def refresh_conversations(owner):
    return gr.update(choices=get_conversations(owner))


def new_chat(owner):
    conversation_id = create_conversation(owner)
    return [], conversation_id, gr.update(choices=get_conversations(owner), value=conversation_id), [], ""


def select_chat(conversation_id):
    if not conversation_id:
        return [], conversation_id, [], ""
    return load_messages(conversation_id), conversation_id, [], "Previous text conversation restored."


def rename_chat(conversation_id, new_title, owner):
    if not conversation_id:
        return gr.update()
    rename_conversation(conversation_id, new_title)
    return gr.update(choices=get_conversations(owner), value=conversation_id)


def remove_chat(conversation_id, owner):
    if conversation_id:
        delete_conversation(conversation_id)
    return [], None, gr.update(choices=get_conversations(owner), value=None), [], ""


# ============================================================
# MANUAL IMAGE SEARCH
# ============================================================

def manual_image_search(query):
    if not query or not query.strip():
        return [], "Enter a search topic."
    corrected_query = correct_user_question(query) or query
    topic, details = detect_visual_topic(corrected_query)
    # Apply Earth-default semantics for ordinary plant searches.
    if normalize_text(corrected_query) in ("plant", "plants", "show me plants", "show plants"):
        corrected_query = "ordinary green plants growing in soil outdoors on Earth, garden plants, trees and flowers"
        topic = "plants"
    results = search_images(corrected_query, limit=MAX_GALLERY_IMAGES, topic=topic or corrected_query)
    gallery = download_multiple_images(results)
    sources = sorted({item[1].split(" | ")[-1].split("\n")[0] for item in gallery})
    source_text = ", ".join(sources) if sources else "No providers returned downloadable results"
    key_note = []
    if not UNSPLASH_ACCESS_KEY:
        key_note.append("Unsplash key not configured")
    if not PIXABAY_API_KEY:
        key_note.append("Pixabay key not configured")
    note = ("; " + "; ".join(key_note)) if key_note else ""
    return (
        gallery,
        f"Search: {corrected_query}\nFound {len(gallery)} downloadable images. Sources: {source_text}{note}"
    )


# ============================================================
# CUSTOM CSS
# ============================================================

CUSTOM_CSS = """
.gradio-container {
    max-width: 1250px !important;
    margin: auto !important;
    font-family: "Noto Color Emoji", "Apple Color Emoji", "Segoe UI Emoji", sans-serif;
}
#alpha-title { text-align: center; font-size: 42px; font-weight: 800; }
#alpha-subtitle { text-align: center; font-size: 17px; opacity: 0.8; }
#chatbot { border-radius: 16px; }
#chatbot, #chatbot * {
    font-family: "Noto Color Emoji", "Apple Color Emoji", "Segoe UI Emoji", sans-serif;
}
button { border-radius: 10px !important; }
#visual-gallery { border-radius: 14px; }
"""


# ============================================================
# ALPHA AI INTERFACE
# ============================================================

with gr.Blocks(
    title="Alpha AI - Think Beyond Limits",
    css=CUSTOM_CSS,
    theme=gr.themes.Soft()
) as demo:
    owner_state = gr.State(value=str(uuid.uuid4()))
    conversation_state = gr.State(value=None)

    gr.Markdown("# 🚀 ALPHA AI", elem_id="alpha-title")
    gr.Markdown("### 🌍 THINK BEYOND LIMITS", elem_id="alpha-subtitle")

    with gr.Tabs():
        with gr.Tab("💬 AI Chat"):
            chatbot = gr.Chatbot(label="Alpha Conversation", height=600, elem_id="chatbot", layout="panel")
            message_box = gr.Textbox(label="Message Alpha AI", placeholder="Ask Alpha anything... 🚀", lines=2)
            with gr.Row():
                send_button = gr.Button("🚀 Send", variant="primary")
                clear_button = gr.Button("➕ New Chat")
            visual_gallery = gr.Gallery(
                label="🌍 Images found by Alpha", columns=2, height="auto",
                object_fit="contain", allow_preview=True, visible=True, elem_id="visual-gallery"
            )
            visual_status = gr.Textbox(label="Image Search Status", lines=2, interactive=False)
            with gr.Row():
                conversation_dropdown = gr.Dropdown(label="📚 Chat History", choices=[], interactive=True)
                refresh_button = gr.Button("🔄 Refresh History")
            with gr.Row():
                rename_box = gr.Textbox(label="New chat title")
                rename_button = gr.Button("✏️ Rename Chat")
                delete_button = gr.Button("🗑️ Delete Chat", variant="stop")

            chat_inputs = [message_box, chatbot, owner_state, conversation_state]
            chat_outputs = [chatbot, message_box, conversation_state, visual_gallery, visual_status]
            send_button.click(
                chat_function, inputs=chat_inputs, outputs=chat_outputs,
                concurrency_limit=1, concurrency_id="alpha_chat"
            )
            message_box.submit(
                chat_function, inputs=chat_inputs, outputs=chat_outputs,
                concurrency_limit=1, concurrency_id="alpha_chat"
            )
            clear_button.click(
                new_chat, inputs=[owner_state],
                outputs=[chatbot, conversation_state, conversation_dropdown, visual_gallery, visual_status]
            )
            refresh_button.click(refresh_conversations, inputs=[owner_state], outputs=[conversation_dropdown])
            conversation_dropdown.change(
                select_chat, inputs=[conversation_dropdown],
                outputs=[chatbot, conversation_state, visual_gallery, visual_status]
            )
            rename_button.click(
                rename_chat, inputs=[conversation_state, rename_box, owner_state],
                outputs=[conversation_dropdown]
            )
            delete_button.click(
                remove_chat, inputs=[conversation_state, owner_state],
                outputs=[chatbot, conversation_state, conversation_dropdown, visual_gallery, visual_status]
            )

        with gr.Tab("🎨 AI Image Generator"):
            gr.Markdown("## 🎨 Create Images with Alpha AI")
            image_prompt = gr.Textbox(label="Image Prompt", placeholder="Describe the image you want...", lines=4)
            image_button = gr.Button("✨ Generate Image", variant="primary")
            generated_image = gr.Image(label="Generated Image", type="filepath")
            image_download = gr.File(label="Download Image")

            def create_image_tab(prompt):
                if not prompt or not prompt.strip():
                    raise gr.Error("Enter an image prompt first.")
                path = generate_image(prompt)
                return path, path

            image_button.click(create_image_tab, inputs=[image_prompt], outputs=[generated_image, image_download])

        with gr.Tab("🖼️ Image Search & Merge"):
            gr.Markdown("""
## 🖼️ Image Search and Image Merger

Search real images through:
- Unsplash (requires `UNSPLASH_ACCESS_KEY`)
- Pixabay (requires `PIXABAY_API_KEY`)
- Wikimedia Commons
- Openverse
- NASA Images API (best for space and astronomy images)

You can also combine up to three images.
""")
            manual_search = gr.Textbox(label="Search images", placeholder="Example: Jupiter, human heart, plants...")
            manual_search_button = gr.Button("🔍 Search Images", variant="primary")
            manual_gallery = gr.Gallery(label="Search Results", columns=2, height="auto", allow_preview=True)
            manual_search_status = gr.Textbox(label="Search Status", interactive=False)
            manual_search_button.click(
                manual_image_search, inputs=[manual_search],
                outputs=[manual_gallery, manual_search_status]
            )

            gr.Markdown("### 🧩 Combine up to three images")
            with gr.Row():
                merge_image_1 = gr.Image(label="Image 1", type="filepath")
                merge_image_2 = gr.Image(label="Image 2", type="filepath")
                merge_image_3 = gr.Image(label="Image 3", type="filepath")
            merge_button = gr.Button("🧩 Merge Images", variant="primary")
            merged_image = gr.Image(label="Merged Image", type="filepath")
            merged_download = gr.File(label="Download Merged Image")
            merge_button.click(
                merge_images_tab,
                inputs=[merge_image_1, merge_image_2, merge_image_3],
                outputs=[merged_image, merged_download]
            )

        with gr.Tab("🎬 AI Video Generator"):
            gr.Markdown("""
## 🎬 Magic Hour Video Generation

Generate videos here. Normal AI Chat questions will not start video generation.
""")
            video_mode = gr.Radio(
                choices=["Text to Video", "Image to Video"],
                value="Text to Video", label="Generation Mode"
            )
            video_prompt = gr.Textbox(label="Video Prompt", placeholder="Describe your video...", lines=4)
            video_image = gr.Image(label="Starting Image", type="filepath")
            video_duration = gr.Slider(minimum=1, maximum=10, value=5, step=1, label="Video Duration (seconds)")
            video_resolution = gr.Dropdown(choices=["480p"], value="480p", label="Resolution")
            with gr.Row():
                estimate_button = gr.Button("💳 Estimate Credits")
                account_button = gr.Button("👤 Check Magic Hour Account")
            estimate_output = gr.Textbox(label="Estimated Cost", interactive=False)
            account_output = gr.Textbox(label="Magic Hour Account", interactive=False)
            generate_video_button = gr.Button("🎬 Generate Video", variant="primary")
            video_status = gr.Textbox(label="Generation Status", lines=4, interactive=False)
            project_id_output = gr.Textbox(label="Project ID (for recovery)", interactive=False)
            generated_video = gr.Video(label="Your Generated Video")
            video_download = gr.File(label="Download Your Video")
            estimate_button.click(
                estimate_magic_video, inputs=[video_duration, video_mode, video_resolution],
                outputs=[estimate_output]
            )
            account_button.click(check_magic_account, inputs=[], outputs=[account_output])
            generate_video_button.click(
                generate_video,
                inputs=[video_prompt, video_duration, video_mode, video_image, video_resolution, owner_state],
                outputs=[video_status, generated_video, video_download, project_id_output],
                concurrency_limit=1, concurrency_id="alpha_video"
            )

        with gr.Tab("♻️ Recover Video"):
            gr.Markdown("""
## ♻️ Recover an Existing Video

Enter the original Magic Hour Project ID. This checks the existing project
and does not create another video.
""")
            recovery_project_id = gr.Textbox(label="Existing Magic Hour Project ID", placeholder="Enter your project ID...")
            recover_button = gr.Button("🔄 Check and Recover Video", variant="primary")
            recovery_status = gr.Textbox(label="Recovery Status", lines=4, interactive=False)
            recovered_video = gr.Video(label="Recovered Video")
            recovered_download = gr.File(label="Download Recovered Video")
            recover_button.click(
                recover_video, inputs=[recovery_project_id],
                outputs=[recovery_status, recovered_video, recovered_download],
                concurrency_limit=1, concurrency_id="alpha_video"
            )

        with gr.Tab("ℹ️ About Alpha"):
            gr.Markdown("""
# 🚀 About Alpha AI

**Alpha AI — THINK BEYOND LIMITS**

### 🧠 Artificial Intelligence
- Gemini AI conversations and fast model routing
- Adaptive response lengths and streaming responses
- Universal spelling and grammar correction
- Unicode emoji and country flag support
- SQLite conversation history

### 🌍 Intelligent Visual Detection
- Gemini-powered visual classification
- Automatic photo versus diagram selection
- Earth-default meaning for ordinary plants
- No automatic video generation from chat

### 🌍 Real Image Search
- Unsplash API (optional access key)
- Pixabay API (optional API key)
- Wikimedia Commons
- Openverse
- NASA Images API
- Multi-query concurrent search and relevance ranking
- Duplicate filtering, attribution and licence information
- Inline images in AI Chat

### 🎨 Image Generation and Editing
- Cloudflare FLUX image generation
- Combine up to three images

### 🎬 Video Generation
- Magic Hour text-to-video and image-to-video
- Video recovery, credit estimation and account checking
- MP4 downloads

### ⚙️ Technologies
- Google Gemini, Unsplash, Pixabay, Wikimedia Commons,
  Openverse, NASA Images API, Cloudflare Workers AI,
  Magic Hour, Python, Pillow and Gradio

**THINK BEYOND LIMITS. 🌌**
""")


# ============================================================
# LAUNCH
# ============================================================

if __name__ == "__main__":
    demo.queue(default_concurrency_limit=2)
    demo.launch(server_name="0.0.0.0", server_port=PORT, show_error=True)
