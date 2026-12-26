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
from concurrent.futures import ThreadPoolExecutor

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


# ============================================================
# GEMINI CONFIGURATION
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


# ============================================================
# CLOUDFLARE
# ============================================================

CLOUDFLARE_API_TOKEN = os.getenv(
    "CLOUDFLARE_API_TOKEN",
    ""
)

CLOUDFLARE_ACCOUNT_ID = os.getenv(
    "CLOUDFLARE_ACCOUNT_ID",
    ""
)

IMAGE_MODEL = os.getenv(
    "IMAGE_MODEL",
    "@cf/black-forest-labs/flux-1-schnell"
)


# ============================================================
# MAGIC HOUR
# ============================================================

MAGIC_HOUR_API_KEY = os.getenv(
    "MAGIC_HOUR_API_KEY",
    ""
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
# DATABASE
# ============================================================

DATABASE_PATH = os.getenv(
    "DATABASE_PATH",
    "alpha_data/alpha.db"
)


# ============================================================
# OPENVERSE
# ============================================================

OPENVERSE_API = "https://api.openverse.org/v1/images/"


# ============================================================
# STORAGE
# ============================================================

IMAGE_FOLDER = (
    Path(tempfile.gettempdir()) / "alpha_visuals"
)

IMAGE_FOLDER.mkdir(
    parents=True,
    exist_ok=True
)

VIDEO_FOLDER = Path("/tmp/alpha_generated")

VIDEO_FOLDER.mkdir(
    parents=True,
    exist_ok=True
)

Path(DATABASE_PATH).parent.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# GEMINI CLIENT
# ============================================================

gemini_client = (
    genai.Client(api_key=GEMINI_API_KEY)
    if GEMINI_API_KEY
    else None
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
            (
                conversation_id,
                owner,
                "New conversation"
            )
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
            (
                conversation_id,
                role,
                content
            )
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
            (
                title[:80],
                conversation_id
            )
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

        tree = ast.parse(
            expression,
            mode="eval"
        )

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
                    raise ValueError("Complex result")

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
# ADAPTIVE RESPONSE TOKEN MANAGEMENT
# ============================================================

SHORT_REQUEST_WORDS = [
    "briefly",
    "short answer",
    "in one line",
    "one sentence",
    "quick answer",
    "summarize briefly",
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
    "compare in detail",
    "analyze",
    "analyse",
    "research",
    "explain fully",
    "detailed explanation",
    "detailed answer",
    "complete guide",
    "in depth",
    "full explanation",
    "long explanation",
    "technical analysis",
    "everything about",
    "explain everything",
    "full code",
    "write full code",
    "complete code",
    "complete application",
    "full application",
    "entire code"
]


def get_token_limit(message):

    text = (message or "").lower().strip()

    greetings = [
        "hi",
        "hello",
        "hey",
        "thanks",
        "thank you",
        "good morning",
        "good night"
    ]

    if text in greetings:
        return MIN_OUTPUT_TOKENS

    if any(
        word in text
        for word in SHORT_REQUEST_WORDS
    ):
        return MIN_OUTPUT_TOKENS

    if any(
        word in text
        for word in LONG_REQUEST_WORDS
    ):
        return MAX_OUTPUT_TOKENS

    if len(text.split()) > 45:
        return MAX_OUTPUT_TOKENS

    return NORMAL_OUTPUT_TOKENS


# ============================================================
# COMPLEX QUESTION DETECTION
# ============================================================

COMPLEX_QUESTION_WORDS = LONG_REQUEST_WORDS


def is_complex_question(message):

    text = (message or "").lower()

    return (
        any(
            word in text
            for word in COMPLEX_QUESTION_WORDS
        )
        or len(text.split()) > 45
    )


# ============================================================
# VISUAL INTENT
# ============================================================

NON_VISUAL_INTENT = re.compile(
    r"^\s*(hi|hello|hey|thanks|thank you|"
    r"good morning|good night)\s*[!.?]*$",
    re.IGNORECASE
)

SEARCH_IMAGE_INTENT = re.compile(
    r"\b(find|search|show|display|get|"
    r"show me|give me)\b.{0,70}"
    r"\b(images?|photos?|pictures?)\b|"
    r"\b(images?|photos?|pictures?)\b.{0,70}"
    r"\b(of|for|about)\b",
    re.IGNORECASE
)

EXPLICIT_AI_IMAGE_INTENT = re.compile(
    r"\b(generate|create|draw|make)\b.{0,60}"
    r"\b(image|picture|illustration|artwork)\b",
    re.IGNORECASE
)


# ============================================================
# SUBJECT EXCLUSIONS
# ============================================================

MATH_EXCLUSION = re.compile(
    r"\b("
    r"mathematics|maths|math|algebra|calculus|"
    r"trigonometry|geometry|statistics|probability|"
    r"differentiation|integration|quadratic equation|"
    r"linear equation|arithmetic|permutation|combination"
    r")\b",
    re.IGNORECASE
)

PHYSICS_EXCLUSION = re.compile(
    r"\b("
    r"physics|thermodynamics|electromagnetism|"
    r"electrostatics|kinematics|dynamics|"
    r"rotational motion|projectile motion|"
    r"newton laws|newton's laws|"
    r"laws of motion|fluid mechanics|"
    r"gravitation|work energy power|"
    r"current electricity|magnetic field|"
    r"wave optics|ray optics|"
    r"simple harmonic motion|"
    r"semiconductors|mechanics"
    r")\b",
    re.IGNORECASE
)

CHEMISTRY_EXCLUSION = re.compile(
    r"\b("
    r"chemistry|thermochemistry|"
    r"chemical equilibrium|chemical bonding|"
    r"organic chemistry|inorganic chemistry|"
    r"physical chemistry|chemical kinetics|"
    r"electrochemistry|redox reaction|"
    r"periodic properties|"
    r"molecular orbital theory|"
    r"chemical reaction|chemical reactions|"
    r"hydrocarbon|hydrocarbons|"
    r"iupac nomenclature|"
    r"isomerism|buffer solution|"
    r"equilibrium constant|"
    r"enthalpy|enthalpy change"
    r")\b",
    re.IGNORECASE
)


def is_excluded_study_question(message):

    text = (message or "").strip()

    return bool(
        MATH_EXCLUSION.search(text)
        or PHYSICS_EXCLUSION.search(text)
        or CHEMISTRY_EXCLUSION.search(text)
    )


# ============================================================
# VISUAL TOPICS
# ============================================================

VISUAL_TOPICS = {

    # SPACE

    "jupiter": ("photo", "Jupiter planet NASA photograph"),
    "saturn": ("photo", "Saturn planet NASA photograph"),
    "mars": ("photo", "Mars planet NASA photograph"),
    "earth": ("photo", "Earth planet NASA photograph"),
    "moon": ("photo", "Moon surface NASA photograph"),
    "sun": ("photo", "Sun NASA photograph"),

    "solar system": (
        "diagram",
        "Solar system educational labelled diagram"
    ),

    "black hole": (
        "photo",
        "Black hole scientific astronomy illustration"
    ),

    "galaxy": ("photo", "Galaxy astronomy photograph"),
    "nebula": ("photo", "Nebula space photograph"),
    "milky way": ("photo", "Milky Way galaxy photograph"),

    # BIOLOGY

    "human heart": (
        "diagram",
        "Human heart anatomy labelled educational diagram"
    ),

    "heart": (
        "diagram",
        "Human heart anatomy labelled educational diagram"
    ),

    "human brain": (
        "diagram",
        "Human brain anatomy labelled diagram"
    ),

    "brain": (
        "diagram",
        "Human brain anatomy labelled diagram"
    ),

    "human lungs": (
        "diagram",
        "Human lungs anatomy labelled diagram"
    ),

    "lungs": (
        "diagram",
        "Human lungs anatomy labelled diagram"
    ),

    "photosynthesis": (
        "diagram",
        "Photosynthesis educational process diagram"
    ),

    "water cycle": (
        "diagram",
        "Water cycle labelled educational diagram"
    ),

    "circulatory system": (
        "diagram",
        "Human circulatory system labelled diagram"
    ),

    "respiratory system": (
        "diagram",
        "Human respiratory system labelled diagram"
    ),

    "digestive system": (
        "diagram",
        "Human digestive system labelled diagram"
    ),

    "nervous system": (
        "diagram",
        "Human nervous system labelled diagram"
    ),

    "human cell": (
        "diagram",
        "Animal cell labelled educational diagram"
    ),

    "animal cell": (
        "diagram",
        "Animal cell labelled educational diagram"
    ),

    "plant cell": (
        "diagram",
        "Plant cell labelled educational diagram"
    ),

    "dna": (
        "diagram",
        "DNA double helix labelled scientific diagram"
    ),

    "neuron": (
        "diagram",
        "Neuron structure labelled diagram"
    ),

    "mitochondria": (
        "diagram",
        "Mitochondria labelled biology diagram"
    ),

    "chloroplast": (
        "diagram",
        "Chloroplast labelled biology diagram"
    ),

    "animal": ("photo", "Animals wildlife mammals birds reptiles nature"),
    "animals": ("photo", "Animals wildlife mammals birds reptiles nature"),
    "wildlife": ("photo", "Wildlife animals nature photography"),
    "bird": ("photo", "Bird wildlife photography"),
    "birds": ("photo", "Bird wildlife photography"),
    "tiger": ("photo", "Tiger wildlife photograph"),
    "lion": ("photo", "Lion wildlife photograph"),
    "elephant": ("photo", "Elephant wildlife photograph"),
    "whale": ("photo", "Whale ocean wildlife photograph"),
    "shark": ("photo", "Shark underwater wildlife photograph"),
    "dog": ("photo", "Dog animal photograph"),
    "cat": ("photo", "Cat animal photograph"),

    # These queries are intentionally broad.
    # The multi-query search function expands them.

    "plant": ("photo", "plant"),
    "plants": ("photo", "plants"),

    "flower": ("photo", "Flower botanical photograph"),
    "flowers": ("photo", "Flowers botanical photography"),

    # NATURE

    "dinosaur": (
        "photo",
        "Dinosaur scientific reconstruction illustration"
    ),

    "fossil": ("photo", "Fossil photograph"),
    "ocean": ("photo", "Ocean underwater photograph"),
    "ecosystem": ("photo", "Natural ecosystem wildlife photograph"),
    "forest": ("photo", "Forest nature photography"),
    "desert": ("photo", "Desert landscape photograph"),
    "mountain": ("photo", "Mountain landscape photography"),
    "waterfall": ("photo", "Waterfall nature photography"),
    "volcano": ("photo", "Volcano eruption photograph"),

    # TECHNOLOGY

    "artificial intelligence": (
        "photo",
        "Artificial intelligence technology illustration"
    ),

    "robot": ("photo", "Humanoid robot photograph"),
    "computer": ("photo", "Computer technology photograph"),
    "smartphone": ("photo", "Smartphone technology photograph"),
    "internet": ("photo", "Internet technology network illustration"),
    "satellite": ("photo", "Satellite in space photograph"),
    "rocket": ("photo", "Rocket launch photograph"),

    # VEHICLES

    "lamborghini": ("photo", "Lamborghini sports car photograph"),
    "bugatti": ("photo", "Bugatti sports car photograph"),
    "rolls royce": ("photo", "Rolls Royce luxury car photograph"),
    "ferrari": ("photo", "Ferrari sports car photograph"),
    "bmw": ("photo", "BMW car photograph"),
    "airplane": ("photo", "Airplane aviation photograph"),
    "helicopter": ("photo", "Helicopter aviation photograph"),
    "ship": ("photo", "Ship ocean photograph"),

    # PLACES

    "india": ("photo", "India landmarks landscape photography"),
    "norway": ("photo", "Norway landscape fjords photography"),
    "paris": ("photo", "Paris Eiffel Tower city photograph"),
    "london": ("photo", "London city landmark photograph"),
    "new york": ("photo", "New York City skyline photograph"),
    "earthquake": ("photo", "Earthquake geological photography"),

    # HISTORY

    "world war ii": (
        "photo",
        "World War II historical archive photographs"
    ),

    "world war 2": (
        "photo",
        "World War II historical archive photographs"
    ),

    "world war i": (
        "photo",
        "World War I historical archive photographs"
    ),

    "ancient egypt": (
        "photo",
        "Ancient Egypt pyramids historical photography"
    ),

    "roman empire": (
        "photo",
        "Roman Empire historical architecture photographs"
    ),

    "leonardo da vinci": (
        "photo",
        "Leonardo da Vinci historical portrait"
    ),

    "albert einstein": (
        "photo",
        "Albert Einstein historical portrait"
    )
}


# ============================================================
# TEXT NORMALIZATION
# ============================================================

def normalize_text(text):

    text = (text or "").lower()

    text = re.sub(
        r"[^a-z0-9\s-]",
        " ",
        text
    )

    return re.sub(
        r"\s+",
        " ",
        text
    ).strip()


# ============================================================
# TOPIC DETECTION
# ============================================================

def detect_visual_topic(message):

    text = normalize_text(message)

    topics = sorted(
        VISUAL_TOPICS.keys(),
        key=len,
        reverse=True
    )

    for topic in topics:

        if re.search(
            r"\b" + re.escape(topic) + r"\b",
            text
        ):

            return topic, VISUAL_TOPICS[topic]

    return None, None


# ============================================================
# IMAGE SEARCH QUERY
# ============================================================

def image_search_query(message):

    query = (message or "").strip()

    query = re.sub(
        r"^(please\s+)?(tell me about|"
        r"what is|what are|who is|who was|"
        r"where is|where was|"
        r"explain|describe|show me|"
        r"find|search for|search|"
        r"give me information about)\s+",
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
# SMART VISUAL CLASSIFICATION
# ============================================================

def classify_visual_request(message):

    text = (message or "").strip()

    if not text:

        return {
            "type": "none",
            "query": ""
        }

    if NON_VISUAL_INTENT.match(text):

        return {
            "type": "none",
            "query": ""
        }

    if calculate_expression(text) is not None:

        return {
            "type": "none",
            "query": ""
        }

    if is_excluded_study_question(text):

        return {
            "type": "none",
            "query": ""
        }

    if EXPLICIT_AI_IMAGE_INTENT.search(text):

        return {
            "type": "none",
            "query": ""
        }

    if SEARCH_IMAGE_INTENT.search(text):

        topic, details = detect_visual_topic(text)

        return {
            "type": "photo",
            "query": image_search_query(text),
            "topic": topic or image_search_query(text)
        }

    topic, details = detect_visual_topic(text)

    if topic and details:

        visual_type, query = details

        return {
            "type": visual_type,
            "query": query,
            "topic": topic
        }

    return {
        "type": "photo",
        "query": image_search_query(text),
        "topic": image_search_query(text)
    }


def should_make_visuals(message):

    return classify_visual_request(
        message
    )["type"] in ("photo", "diagram")


# ============================================================
# NEW FEATURE 1:
# SMART MULTI-QUERY SEARCH
# ============================================================

BROAD_VISUAL_QUERIES = {

    "plant": [
        "plants botanical photography",
        "trees and shrubs nature photography",
        "herbs and grasses plants",
        "ferns and mosses plants",
        "flowering plants botanical photography",
        "houseplants indoor plants",
        "succulent plants cactus",
        "aquatic plants underwater",
        "tropical plants rainforest",
        "medicinal plants botanical photography"
    ],

    "plants": [
        "plants botanical photography",
        "trees and shrubs nature photography",
        "herbs and grasses plants",
        "ferns and mosses plants",
        "flowering plants botanical photography",
        "houseplants indoor plants",
        "succulent plants cactus",
        "aquatic plants underwater",
        "tropical plants rainforest",
        "medicinal plants botanical photography"
    ],

    "animal": [
        "wild mammals wildlife photography",
        "birds wildlife photography",
        "reptiles wildlife photography",
        "amphibians nature photography",
        "marine animals underwater photography",
        "insects macro photography",
        "wildlife animals in nature"
    ],

    "animals": [
        "wild mammals wildlife photography",
        "birds wildlife photography",
        "reptiles wildlife photography",
        "amphibians nature photography",
        "marine animals underwater photography",
        "insects macro photography",
        "wildlife animals in nature"
    ],

    "wildlife": [
        "wild mammals wildlife photography",
        "birds wildlife photography",
        "reptiles wildlife photography",
        "marine wildlife photography",
        "insects wildlife photography",
        "wildlife in natural habitats"
    ],

    "forest": [
        "tropical rainforest photography",
        "temperate forest photography",
        "coniferous forest photography",
        "boreal forest photography",
        "woodland nature photography",
        "forest canopy photography"
    ],

    "ocean": [
        "ocean underwater photography",
        "coral reefs marine life",
        "deep sea animals",
        "ocean waves coastline",
        "underwater plants and animals",
        "marine ecosystems"
    ],

    "bird": [
        "wild birds photography",
        "birds of prey photography",
        "water birds photography",
        "tropical birds photography",
        "songbirds nature photography"
    ],

    "birds": [
        "wild birds photography",
        "birds of prey photography",
        "water birds photography",
        "tropical birds photography",
        "songbirds nature photography"
    ]
}


def build_multi_search_queries(query, topic=None, visual_type="photo"):

    normalized_topic = normalize_text(
        topic or query
    )

    queries = []

    # First: use predefined broad-category queries.

    if normalized_topic in BROAD_VISUAL_QUERIES:

        queries.extend(
            BROAD_VISUAL_QUERIES[normalized_topic]
        )

    # Second: add the detected topic's normal query.

    if query:

        queries.append(query)

    # Third: add a topic-focused query.

    if normalized_topic:

        queries.append(
            normalized_topic + " photography"
        )

    # Fourth: add diagram-specific query variations.

    if visual_type == "diagram":

        queries.extend([
            normalized_topic + " labelled diagram",
            normalized_topic + " labeled educational illustration",
            normalized_topic + " scientific structure diagram"
        ])

    # Remove duplicate queries.

    unique = []
    seen = set()

    for item in queries:

        item = item.strip()

        key = normalize_text(item)

        if not key or key in seen:
            continue

        seen.add(key)
        unique.append(item)

    return unique[:10]


# ============================================================
# NEW FEATURE 2:
# SEMANTIC IMAGE RELEVANCE
# ============================================================

TOPIC_SYNONYMS = {

    "plant": [
        "plants",
        "vegetation",
        "flora",
        "botanical",
        "tree",
        "trees",
        "shrub",
        "shrubs",
        "herb",
        "herbs",
        "grass",
        "grasses",
        "fern",
        "ferns",
        "moss",
        "mosses",
        "succulent",
        "cactus",
        "flower",
        "flowers",
        "leaves",
        "leaf"
    ],

    "plants": [
        "plant",
        "vegetation",
        "flora",
        "botanical",
        "tree",
        "trees",
        "shrub",
        "shrubs",
        "herb",
        "herbs",
        "grass",
        "grasses",
        "fern",
        "ferns",
        "moss",
        "succulent",
        "cactus",
        "flower",
        "flowers"
    ],

    "animal": [
        "animals",
        "wildlife",
        "fauna",
        "mammal",
        "mammals",
        "bird",
        "birds",
        "reptile",
        "reptiles",
        "amphibian",
        "fish",
        "insect",
        "insects",
        "marine life"
    ],

    "animals": [
        "animal",
        "wildlife",
        "fauna",
        "mammals",
        "birds",
        "reptiles",
        "amphibians",
        "fish",
        "insects",
        "marine life"
    ],

    "heart": [
        "human heart",
        "cardiac",
        "cardiovascular",
        "atria",
        "ventricles",
        "aorta",
        "valves",
        "blood circulation"
    ],

    "human heart": [
        "heart",
        "cardiac",
        "cardiovascular",
        "atria",
        "ventricles",
        "aorta",
        "valves",
        "blood circulation"
    ],

    "brain": [
        "human brain",
        "cerebrum",
        "cerebellum",
        "brainstem",
        "neuron",
        "nervous system",
        "anatomy"
    ],

    "lungs": [
        "human lungs",
        "respiratory system",
        "bronchi",
        "bronchioles",
        "alveoli",
        "trachea",
        "pulmonary"
    ],

    "photosynthesis": [
        "chloroplast",
        "chlorophyll",
        "light reaction",
        "calvin cycle",
        "carbon dioxide",
        "glucose",
        "plant biology"
    ],

    "water cycle": [
        "hydrological cycle",
        "evaporation",
        "condensation",
        "precipitation",
        "collection",
        "water circulation"
    ],

    "dna": [
        "double helix",
        "deoxyribonucleic acid",
        "nucleotide",
        "genetics",
        "chromosome",
        "base pairs"
    ],

    "solar system": [
        "planets",
        "sun",
        "mercury",
        "venus",
        "earth",
        "mars",
        "jupiter",
        "saturn",
        "uranus",
        "neptune",
        "astronomy"
    ]
}


def get_topic_terms(topic):

    normalized = normalize_text(topic)

    terms = {normalized}

    terms.update(
        normalized.split()
    )

    for key, synonyms in TOPIC_SYNONYMS.items():

        if normalized == key:

            terms.update(synonyms)

    # Handle singular/plural variations.

    if normalized.endswith("s") and len(normalized) > 3:

        terms.add(normalized[:-1])

    else:

        terms.add(normalized + "s")

    return {
        normalize_text(term)
        for term in terms
        if normalize_text(term)
    }


def score_image_relevance(
    item,
    query,
    visual_type,
    topic=None
):

    topic = normalize_text(
        topic or query
    )

    query_text = normalize_text(query)

    item_text = get_item_text(item)

    if not item_text:
        return 0.0

    item_words = set(
        item_text.split()
    )

    topic_terms = get_topic_terms(topic)

    score = 0.0

    # Exact topic phrase.

    if topic and topic in item_text:

        score += 2.0

    # Topic term coverage.

    matched_terms = [
        term
        for term in topic_terms
        if term in item_text
    ]

    if matched_terms:

        score += min(
            len(matched_terms) * 0.35,
            2.0
        )

    # Core topic word coverage.

    core_words = set(
        topic.split()
    )

    core_matches = core_words.intersection(
        item_words
    )

    if core_words:

        score += (
            len(core_matches)
            / len(core_words)
        ) * 1.5

    # Query phrase relevance.

    if query_text and query_text in item_text:

        score += 0.5

    # Title relevance gets extra weight.

    title = normalize_text(
        item.get("title", "")
    )

    if topic and topic in title:

        score += 1.0

    title_words = set(
        title.split()
    )

    if core_words.intersection(title_words):

        score += 0.5

    # Metadata signals.

    tags = item.get("tags", [])

    tag_text = normalize_text(
        " ".join(
            tag.get("name", "")
            if isinstance(tag, dict)
            else str(tag)
            for tag in tags
        )
    )

    if topic and topic in tag_text:

        score += 0.8

    if any(
        term in tag_text
        for term in topic_terms
    ):

        score += 0.5

    # Diagram-specific relevance.

    if visual_type == "diagram":

        diagram_terms = {
            "diagram",
            "labelled",
            "labeled",
            "anatomy",
            "structure",
            "educational",
            "scientific",
            "illustration",
            "chart",
            "schematic",
            "biology",
            "medical",
            "anatomical",
            "process",
            "cross section",
            "cross-section"
        }

        if item_words.intersection(diagram_terms):

            score += 1.5

        # Prefer labelled educational diagrams.

        if (
            "labelled" in item_text
            or "labeled" in item_text
        ):

            score += 0.7

        if (
            "anatomy" in item_text
            or "anatomical" in item_text
        ):

            score += 0.5

    return score


# ============================================================
# OPENVERSE RESULT PROCESSING
# ============================================================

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

        elif isinstance(tag, str):
            parts.append(tag)

    return normalize_text(
        " ".join(parts)
    )


def search_openverse_once(query, page_size=20):

    try:

        response = requests.get(
            OPENVERSE_API,
            params={
                "q": query[:180],
                "page_size": page_size,
                "mature": "false"
            },
            headers={
                "User-Agent": "AlphaAI/1.0"
            },
            timeout=12
        )

        response.raise_for_status()

        return response.json().get(
            "results",
            []
        )

    except Exception as error:

        logger.warning(
            "Openverse query failed (%s): %s",
            query,
            type(error).__name__
        )

        return []


# ============================================================
# MULTI-QUERY IMAGE SEARCH
# ============================================================

def search_images(
    query,
    limit=MAX_GALLERY_IMAGES,
    visual_type="photo",
    topic=None
):

    try:

        limit = min(
            max(int(limit), 1),
            MAX_GALLERY_IMAGES
        )

        topic = topic or query

        queries = build_multi_search_queries(
            query,
            topic,
            visual_type
        )

        all_results = []

        # Search multiple queries.

        for search_query in queries:

            results = search_openverse_once(
                search_query,
                page_size=20
            )

            all_results.extend(results)

        usable = []

        seen_urls = set()

        for item in all_results:

            image_url = (
                item.get("thumbnail")
                or item.get("url")
            )

            if not image_url:
                continue

            parsed = urlparse(image_url)

            if parsed.scheme != "https":
                continue

            if image_url in seen_urls:
                continue

            seen_urls.add(image_url)

            score = score_image_relevance(
                item,
                query,
                visual_type,
                topic
            )

            # Do not use overly strict thresholds.
            # Useful images may have sparse metadata.

            minimum_score = (
                0.25
                if visual_type == "diagram"
                else 0.10
            )

            if score < minimum_score:
                continue

            usable.append({
                "image_url": image_url,
                "title": item.get("title") or "Untitled image",
                "description": item.get("description") or "",
                "creator": item.get("creator") or "Creator not listed",
                "license": item.get("license") or "Licence not listed",
                "license_url": item.get("license_url") or "",
                "source_url": item.get("foreign_landing_url") or "",
                "score": score
            })

        usable.sort(
            key=lambda item: item["score"],
            reverse=True
        )

        return usable[:limit]

    except Exception as error:

        logger.exception(
            "Openverse multi-query search failed: %s",
            error
        )

        return []


# ============================================================
# NEW FEATURE 3:
# IMPROVED EDUCATIONAL DIAGRAM SEARCH
# ============================================================

DIAGRAM_SEARCH_VARIANTS = {

    "heart": [
        "human heart labelled anatomy diagram",
        "human heart chambers educational illustration",
        "heart structure aorta ventricles atria diagram",
        "human cardiovascular anatomy diagram"
    ],

    "human heart": [
        "human heart labelled anatomy diagram",
        "human heart chambers educational illustration",
        "heart structure aorta ventricles atria diagram",
        "human cardiovascular anatomy diagram"
    ],

    "brain": [
        "human brain labelled anatomy diagram",
        "brain cerebrum cerebellum brainstem diagram",
        "human brain structure educational illustration"
    ],

    "human brain": [
        "human brain labelled anatomy diagram",
        "brain cerebrum cerebellum brainstem diagram",
        "human brain structure educational illustration"
    ],

    "lungs": [
        "human lungs labelled anatomy diagram",
        "respiratory system lungs bronchi alveoli diagram",
        "human lungs structure educational illustration"
    ],

    "human lungs": [
        "human lungs labelled anatomy diagram",
        "respiratory system lungs bronchi alveoli diagram",
        "human lungs structure educational illustration"
    ],

    "photosynthesis": [
        "photosynthesis labelled educational diagram",
        "photosynthesis light reaction calvin cycle diagram",
        "photosynthesis process in plants illustration",
        "chloroplast photosynthesis scientific diagram"
    ],

    "water cycle": [
        "water cycle labelled educational diagram",
        "hydrological cycle evaporation condensation precipitation",
        "water cycle science illustration"
    ],

    "circulatory system": [
        "human circulatory system labelled diagram",
        "blood circulation anatomy educational illustration",
        "human cardiovascular system diagram"
    ],

    "respiratory system": [
        "human respiratory system labelled diagram",
        "lungs bronchi alveoli respiratory anatomy",
        "respiration process educational illustration"
    ],

    "digestive system": [
        "human digestive system labelled diagram",
        "digestive tract anatomy educational illustration",
        "stomach intestines liver pancreas diagram"
    ],

    "nervous system": [
        "human nervous system labelled diagram",
        "central peripheral nervous system illustration",
        "brain spinal cord nerves anatomy diagram"
    ],

    "plant cell": [
        "plant cell labelled educational diagram",
        "plant cell organelles structure diagram",
        "plant cell anatomy illustration"
    ],

    "animal cell": [
        "animal cell labelled educational diagram",
        "animal cell organelles structure diagram",
        "animal cell anatomy illustration"
    ],

    "human cell": [
        "animal cell labelled educational diagram",
        "human cell organelles structure diagram",
        "eukaryotic cell educational illustration"
    ],

    "dna": [
        "DNA double helix labelled diagram",
        "DNA structure base pairs educational illustration",
        "DNA molecule scientific diagram"
    ],

    "neuron": [
        "neuron labelled structure diagram",
        "nerve cell anatomy educational illustration",
        "neuron dendrites axon cell body diagram"
    ],

    "mitochondria": [
        "mitochondria labelled biology diagram",
        "mitochondrion structure educational illustration",
        "mitochondria inner outer membrane diagram"
    ],

    "chloroplast": [
        "chloroplast labelled biology diagram",
        "chloroplast structure educational illustration",
        "chloroplast thylakoid stroma diagram"
    ],

    "solar system": [
        "solar system labelled planets educational diagram",
        "solar system astronomy illustration",
        "solar system planets orbit diagram"
    ]
}


def search_educational_diagram(topic, query=None):

    normalized_topic = normalize_text(
        topic
    )

    # Use topic-specific variants when available.

    queries = DIAGRAM_SEARCH_VARIANTS.get(
        normalized_topic,
        []
    )

    if not queries:

        queries = [
            normalized_topic + " labelled diagram",
            normalized_topic + " labeled educational illustration",
            normalized_topic + " anatomy structure diagram",
            normalized_topic + " scientific educational chart"
        ]

    if query:

        queries.append(query)

    results_by_url = {}

    for search_query in queries:

        results = search_openverse_once(
            search_query,
            page_size=20
        )

        for item in results:

            image_url = (
                item.get("thumbnail")
                or item.get("url")
            )

            if not image_url:
                continue

            parsed = urlparse(image_url)

            if parsed.scheme != "https":
                continue

            score = score_image_relevance(
                item,
                search_query,
                "diagram",
                normalized_topic
            )

            # Preserve useful results with sparse metadata.

            minimum_score = 0.15

            if score < minimum_score:
                continue

            if image_url in results_by_url:

                results_by_url[image_url]["score"] = max(
                    results_by_url[image_url]["score"],
                    score
                )

                continue

            results_by_url[image_url] = {
                "image_url": image_url,
                "title": item.get("title") or "Educational diagram",
                "description": item.get("description") or "",
                "creator": item.get("creator") or "Creator not listed",
                "license": item.get("license") or "Licence not listed",
                "license_url": item.get("license_url") or "",
                "source_url": item.get("foreign_landing_url") or "",
                "score": score
            }

    results = list(
        results_by_url.values()
    )

    results.sort(
        key=lambda item: item["score"],
        reverse=True
    )

    return results[:MAX_GALLERY_IMAGES]


# ============================================================
# IMAGE DOWNLOADING
# ============================================================

def download_openverse_image(item):

    try:

        parsed = urlparse(
            item["image_url"]
        )

        if parsed.scheme != "https":
            return None

        response = requests.get(
            item["image_url"],
            headers={
                "User-Agent": "AlphaAI/1.0"
            },
            timeout=8,
            stream=True
        )

        response.raise_for_status()

        content_type = response.headers.get(
            "Content-Type",
            ""
        ).lower()

        if not content_type.startswith("image/"):
            return None

        content = bytearray()

        max_size = 12 * 1024 * 1024

        for chunk in response.iter_content(
            chunk_size=64 * 1024
        ):

            if not chunk:
                continue

            content.extend(chunk)

            if len(content) > max_size:
                return None

        if not content:
            return None

        path = IMAGE_FOLDER / (
            f"openverse_{uuid.uuid4().hex}.jpg"
        )

        with Image.open(
            io.BytesIO(content)
        ) as source:

            image = ImageOps.exif_transpose(
                source
            ).convert("RGB")

            image.thumbnail(
                (1100, 800)
            )

            image.save(
                path,
                "JPEG",
                quality=88,
                optimize=True
            )

        return str(path)

    except Exception as error:

        logger.info(
            "Image unavailable: %s",
            error
        )

        return None


# ============================================================
# DOWNLOAD MULTIPLE IMAGES SIMULTANEOUSLY
# ============================================================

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

        caption_parts = [
            item.get("title", "Image"),
            item.get("creator", "Creator not listed"),
            item.get("license", "Licence not listed")
        ]

        caption = " | ".join(
            part
            for part in caption_parts
            if part
        )

        source_url = item.get("source_url")

        if source_url:
            caption += f"\nSource: {source_url}"

        license_url = item.get("license_url")

        if license_url:
            caption += f"\nLicence: {license_url}"

        downloaded.append(
            (path, caption)
        )

    return downloaded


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
# IMAGE ATTRIBUTION
# ============================================================

def create_image_credit(item):

    title = item.get(
        "title",
        "Untitled image"
    )

    creator = item.get(
        "creator",
        "Creator not listed"
    )

    license_name = item.get(
        "license",
        "Licence not listed"
    )

    credit = (
        f"*{title} · {creator} · {license_name}*"
    )

    source_url = item.get("source_url")
    license_url = item.get("license_url")

    if source_url:
        credit += f" · [Source]({source_url})"

    if license_url:
        credit += f" · [Licence]({license_url})"

    return credit


# ============================================================
# MULTIPLE IMAGE GALLERY
# ============================================================

def build_inline_answer(message, answer):

    classification = classify_visual_request(
        message
    )

    visual_type = classification["type"]

    if visual_type == "none":

        return (
            [],
            "No additional visuals needed."
        )

    query = classification.get(
        "query",
        ""
    )

    topic = classification.get(
        "topic",
        query
    )

    if not query:

        return (
            [],
            "No image-search query was available."
        )

    if visual_type == "diagram":

        # Pass the normalized topic separately from
        # the expanded query.

        results = search_educational_diagram(
            topic,
            query
        )

        visual_label = "educational diagrams"

    else:

        results = search_images(
            query,
            limit=MAX_GALLERY_IMAGES,
            visual_type="photo",
            topic=topic
        )

        visual_label = "related images"

    if not results:

        return (
            [],
            "Text answer ready. No relevant images were found."
        )

    gallery_items = download_multiple_images(
        results
    )

    if not gallery_items:

        return (
            [],
            "Text answer ready. Images could not be downloaded."
        )

    count = len(gallery_items)

    return (
        gallery_items,
        f"Found {count} relevant {visual_label}."
    )


# ============================================================
# GEMINI CHAT ENGINE
# HIGH TOKEN + EMOJI SUPPORT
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

    visual_request = should_make_visuals(message)

    instruction = """
You are Alpha AI, an advanced and helpful AI assistant.

Your tagline is THINK BEYOND LIMITS.

================================================
ANSWER QUALITY
================================================

- Give detailed, informative and useful answers.
- Do not unnecessarily shorten explanations.
- Explain important concepts clearly.
- Use headings and subheadings when appropriate.
- Include examples when they improve understanding.
- Explain technical topics step by step.
- For educational questions, provide thorough explanations.
- For science questions, explain the underlying principles.
- For coding questions, provide complete code when requested.
- Avoid repeating the same information.
- Keep simple questions reasonably concise.
- Follow the user's requested answer length.

================================================
RESPONSE LENGTH
================================================

- Normal questions: provide a useful, detailed answer.
- Detailed questions: provide a comprehensive explanation.
- Requests for long answers: use the available output-token budget.
- Never deliberately give an incomplete answer just to be short.
- Do not add unnecessary paragraphs just to make an answer longer.

================================================
UNIVERSAL EMOJI SUPPORT
================================================

Use Unicode emojis naturally in your answers.

Examples:

General:
😀 😃 😎 🤔 💡 🎯

Science:
🔬 🧪 🧬 🧠 ⚛️

Space:
🚀 🌍 🌕 🪐 ☀️ 🌌

Technology:
💻 🤖 📱 ⚙️ 🔋

Nature:
🌳 🌱 🌊 🐅 🦋

Education:
📚 ✏️ 🎓 📝

Business:
💼 📈 📊 💰

Flags:
🇮🇳 🇳🇴 🇺🇸 🇬🇧 🇯🇵 🇦🇷 🇫🇷

Rules:
- Use relevant emojis naturally.
- Do not put emojis in every sentence.
- Use country flag emojis when discussing countries.
- Use science emojis when discussing scientific topics.
- Use suitable emojis in headings and lists when helpful.
- Support the full range of standard Unicode emojis.
- Do not replace important technical information with emojis.
- Never invent an emoji or a country flag.

================================================
EDUCATION
================================================

- Explain scientific topics accurately.
- Explain processes in logical order.
- Include important terminology.
- Distinguish scientific facts from theories.
- Use equations and examples where useful.

================================================
CODING
================================================

- When complete code is requested, provide complete code.
- Avoid leaving out important functions.
- Explain important configuration requirements.
- Do not pretend that code has been tested or deployed.

================================================
VISUALS
================================================

- The application may search for relevant images
  after the text answer.
- Do not claim that you personally generated or displayed an image.
- Do not invent image links.

================================================
IDENTITY
================================================

You are Alpha AI, not another AI assistant.
"""

    if visual_request:

        instruction += """
This question may receive relevant photographs
or educational diagrams after your answer.

Write the explanation naturally.
"""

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

            if model == GEMINI_FAST_MODEL:

                config = types.GenerateContentConfig(
                    max_output_tokens=token_limit,
                    temperature=0.3,
                    system_instruction=instruction,
                    thinking_config=types.ThinkingConfig(
                        thinking_level="LOW"
                    )
                )

            else:

                config = types.GenerateContentConfig(
                    max_output_tokens=token_limit,
                    temperature=0.3,
                    system_instruction=instruction
                )

            logger.info(
                "Trying Gemini model: %s | Token limit: %s",
                model,
                token_limit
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

                logger.info(
                    "Gemini response completed using %s",
                    model
                )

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

            continue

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

    items = result.get(
        "items",
        []
    )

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
            (
                owner,
                project_id
            )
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
        "Alpha Fast Engine is starting..."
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

    # Image search only happens after the text answer.
    # Normal chat never starts video generation.

    if should_make_visuals(message):

        try:

            gallery_items, visual_status = build_inline_answer(
                message,
                answer
            )

            yield (
                history,
                "",
                conversation_id,
                gallery_items,
                visual_status
            )

        except Exception:

            logger.exception(
                "Image search failed"
            )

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
        "Images are fetched again for new questions."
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
# EMOJI FONT SUPPORT
# ============================================================

CUSTOM_CSS = """
.gradio-container {
    max-width: 1250px !important;
    margin: auto !important;
    font-family:
        "Noto Color Emoji",
        "Apple Color Emoji",
        "Segoe UI Emoji",
        "Android Emoji",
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

        # ====================================================
        # AI VIDEO GENERATOR
        # ====================================================

        with gr.Tab("🎬 AI Video Generator"):

            gr.Markdown(
                "## 🎬 Magic Hour Video Generation"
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
                "## ♻️ Recover an Existing Video\n\n"
                "Enter the original Magic Hour Project ID. "
                "This checks the existing project and does not "
                "create another video."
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

Alpha AI supports:

### 🧠 Artificial Intelligence
- General AI conversations
- Fast-response model routing
- Low-thinking fast model configuration
- Adaptive response lengths
- 500 minimum output-token allowance
- 2,096 normal output-token allowance
- 4,096 maximum output-token allowance
- Streaming text responses
- Longer detailed explanations
- Universal Unicode emoji support
- Country flag emoji support

### 📚 Education
- Mathematics and science
- Detailed explanations
- Step-by-step answers
- Educational diagrams
- Biology photographs and diagrams

### 🌍 Visual Search
- Automatic visual selection
- Smart multi-query image search
- Semantic image relevance ranking
- Improved educational diagram search
- Up to 10 image results per search
- Historical and geographical photographs
- Space and astronomy photographs
- Animal and wildlife photographs
- Technology and vehicle photographs
- Relevant openly licensed photographs
- Creator and licence attribution
- Multiple-image gallery

### 🎨 Image Generation
- Cloudflare FLUX image generation

### 🎬 Video Generation
- Magic Hour text-to-video generation
- Magic Hour image-to-video generation
- Video project recovery
- Video credit estimation
- Magic Hour account checking
- MP4 downloads

### 💬 Chat History
- Persistent SQLite conversation history
- Create conversations
- Restore previous conversations
- Rename conversations
- Delete conversations

Mathematics, physics and chemistry study questions
remain text-only.

Normal AI Chat does not automatically generate
AI images or videos.

**Powered by:**

- Google Gemini
- Openverse
- Python
- Pillow
- Cloudflare Workers AI
- Magic Hour

Openverse images retain their creator and licence
information.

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
