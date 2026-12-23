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

MAX_OUTPUT_TOKENS = int(
    os.environ.get("MAX_OUTPUT_TOKENS", "1200")
)

CHAT_HISTORY_LIMIT = 30
REQUEST_TIMEOUT = 120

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
        client = genai.Client(
            api_key=GEMINI_API_KEY
        )
        logger.info("Gemini client initialized successfully.")

    except Exception:
        logger.exception("Gemini initialization failed.")

else:
    logger.warning("GEMINI_API_KEY is missing.")


def get_models():

    models = [GEMINI_MODEL]

    if (
        GEMINI_BACKUP_MODEL
        and GEMINI_BACKUP_MODEL != GEMINI_MODEL
    ):
        models.append(GEMINI_BACKUP_MODEL)

    return models


# ============================================================
# DATABASE
# ============================================================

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
            CREATE INDEX IF NOT EXISTS
            conversation_owner_index
            ON conversations(owner_id)
        """)

        db.execute("""
            CREATE INDEX IF NOT EXISTS
            message_conversation_index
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
            (
                conversation_id,
                owner_id,
                title,
                now,
                now
            )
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
            SELECT id, title
            FROM conversations
            WHERE owner_id = ?
            ORDER BY updated_at DESC
            """,
            (owner_id,)
        ).fetchall()

        return [
            (row["title"], row["id"])
            for row in rows
        ]

    finally:
        db.close()


def valid_conversation(owner_id, conversation_id):

    if not owner_id or not conversation_id:
        return False

    db = get_db()

    try:

        row = db.execute(
            """
            SELECT id
            FROM conversations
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
            (
                conversation_id,
                role,
                content,
                now
            )
        )

        db.execute(
            """
            UPDATE conversations
            SET updated_at = ?
            WHERE id = ?
            """,
            (
                now,
                conversation_id
            )
        )

        db.commit()

    finally:
        db.close()


def get_messages(conversation_id):

    db = get_db()

    try:

        rows = db.execute(
            """
            SELECT role, content
            FROM messages
            WHERE conversation_id = ?
            ORDER BY id ASC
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

    finally:
        db.close()


def load_conversation(owner_id, conversation_id):

    if not valid_conversation(
        owner_id,
        conversation_id
    ):
        return []

    return get_messages(conversation_id)


def rename_conversation(
    owner_id,
    conversation_id,
    new_title
):

    new_title = (new_title or "").strip()[:60]

    if not new_title:
        return

    db = get_db()

    try:

        db.execute(
            """
            UPDATE conversations
            SET title = ?
            WHERE id = ? AND owner_id = ?
            """,
            (
                new_title,
                conversation_id,
                owner_id
            )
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
            (
                conversation_id,
                owner_id
            )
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

        if isinstance(node.value, (int, float)):
            return node.value

    if isinstance(node, ast.UnaryOp):

        if type(node.op) in _ALLOWED_OPERATORS:

            return _ALLOWED_OPERATORS[type(node.op)](
                safe_math_node(node.operand)
            )

    if isinstance(node, ast.BinOp):

        if type(node.op) in _ALLOWED_OPERATORS:

            left = safe_math_node(node.left)
            right = safe_math_node(node.right)

            if isinstance(node.op, ast.Pow):

                if abs(right) > 10 or abs(left) > 100000:
                    raise ValueError("Exponent too large.")

            result = _ALLOWED_OPERATORS[type(node.op)](
                left,
                right
            )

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

    if not re.fullmatch(
        r"[\d\s.+\-*/()%]+",
        text
    ):
        return None

    try:

        result = safe_math_node(
            ast.parse(text, mode="eval")
        )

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
                parts=[
                    types.Part.from_text(
                        text=str(content)
                    )
                ]
            )
        )

    parts = [
        types.Part.from_text(
            text=message or ""
        )
    ]

    if image_path:

        with open(image_path, "rb") as file:
            image_bytes = file.read()

        if len(image_bytes) > 15 * 1024 * 1024:
            raise ValueError(
                "Image is too large. Maximum size is 15 MB."
            )

        with Image.open(image_path) as image:
            mime = Image.MIME.get(
                image.format,
                "image/png"
            )

        parts.append(
            types.Part.from_bytes(
                data=image_bytes,
                mime_type=mime
            )
        )

    contents.append(
        types.Content(
            role="user",
            parts=parts
        )
    )

    return contents


# ============================================================
# GEMINI RESPONSE GENERATION
# ============================================================

def generate_chat_response(
    history,
    message,
    image_path=None
):

    if not client:

        raise RuntimeError(
            "Gemini API is not configured. "
            "Check GEMINI_API_KEY in Render."
        )

    numerical = bool(
        re.search(
            r"\b(calculate|compute|solve|equation|"
            r"derivative|integral|velocity|acceleration|"
            r"force|energy|pressure|molarity|percentage)\b",
            (message or "").lower()
        )
    )

    prompt = SYSTEM_PROMPT

    if numerical:
        prompt += "\n\n" + NUMERICAL_PROMPT

    contents = make_contents(
        history,
        message,
        image_path
    )

    last_error = None

    for model_name in get_models():

        chunks = []

        try:

            logger.info(
                "Alpha using model: %s",
                model_name
            )

            logger.info(
                "Alpha received: %r",
                message
            )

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

                chunk_text = getattr(
                    chunk,
                    "text",
                    None
                )

                if chunk_text:

                    chunks.append(chunk_text)

                    yield "".join(chunks)

            if chunks:

                logger.info(
                    "Alpha generated %d characters.",
                    len("".join(chunks))
                )

                return

            raise RuntimeError(
                "Gemini returned an empty response."
            )

        except Exception as exc:

            last_error = exc

            logger.exception(
                "Model %s failed.",
                model_name
            )

            if chunks:

                raise RuntimeError(
                    "The response stream stopped unexpectedly."
                ) from exc

    raise RuntimeError(
        "Alpha could not generate a response: "
        + str(last_error)[:300]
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

        messages = load_conversation(
            owner_id,
            active_id
        )

    else:

        active_id = create_conversation(owner_id)

        conversations = get_conversations(owner_id)

        messages = []

    return (
        owner_id,
        gr.update(
            choices=conversations,
            value=active_id
        ),
        messages,
        active_id
    )


def create_new_chat(owner_id):

    if not owner_id:
        owner_id = str(uuid.uuid4())

    conversation_id = create_conversation(
        owner_id
    )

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

    messages = load_conversation(
        owner_id,
        conversation_id
    )

    return messages, conversation_id


def rename_chat_action(
    owner_id,
    conversation_id,
    title
):

    if conversation_id:

        rename_conversation(
            owner_id,
            conversation_id,
            title
        )

    return gr.update(
        choices=get_conversations(owner_id),
        value=conversation_id
    )


def delete_chat_action(owner_id, conversation_id):

    if conversation_id:

        delete_conversation(
            owner_id,
            conversation_id
        )

    conversations = get_conversations(owner_id)

    if conversations:

        new_id = conversations[0][1]

        messages = load_conversation(
            owner_id,
            new_id
        )

    else:

        new_id = create_conversation(owner_id)

        conversations = get_conversations(owner_id)

        messages = []

    return (
        messages,
        new_id,
        gr.update(
            choices=conversations,
            value=new_id
        )
    )


# ============================================================
# CHAT SUBMISSION
# ============================================================

def chat_submit(
    message,
    image_path,
    owner_id,
    conversation_id
):

    message = (message or "").strip()

    if not message and not image_path:

        yield (
            [],
            "",
            None,
            conversation_id,
            gr.update()
        )

        return

    if not owner_id:
        owner_id = str(uuid.uuid4())

    if not valid_conversation(
        owner_id,
        conversation_id
    ):

        conversation_id = create_conversation(
            owner_id
        )

    display_message = (
        message or "Please describe this image."
    )

    if image_path:
        display_message += "\n\n📎 Image attached"

    save_message(
        conversation_id,
        "user",
        display_message
    )

    history = get_messages(
        conversation_id
    )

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

    quick = (
        quick_calculation(message)
        if message and not image_path
        else None
    )

    if quick:

        save_message(
            conversation_id,
            "assistant",
            quick
        )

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
                {
                    "role": "assistant",
                    "content": partial
                }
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

            raise RuntimeError(
                "Alpha received an empty answer."
            )

        save_message(
            conversation_id,
            "assistant",
            final_answer
        )

    except Exception as exc:

        logger.exception(
            "Chat request failed."
        )

        error_message = (
            "⚠️ Alpha encountered an error:\n\n"
            + str(exc)[:500]
        )

        save_message(
            conversation_id,
            "assistant",
            error_message
        )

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
        raise gr.Error(
            "Please enter an image description."
        )

    if len(prompt) > 1800:
        raise gr.Error(
            "Image prompt must be under 1,800 characters."
        )

    if not (
        CLOUDFLARE_API_TOKEN
        and CLOUDFLARE_ACCOUNT_ID
    ):
        raise gr.Error(
            "Configure Cloudflare API credentials in Render."
        )

    url = (
        "https://api.cloudflare.com/client/v4/accounts/"
        f"{CLOUDFLARE_ACCOUNT_ID}/ai/run/{IMAGE_MODEL}"
    )

    try:

        response = requests.post(
            url,
            headers={
                "Authorization":
                    f"Bearer {CLOUDFLARE_API_TOKEN}",
                "Content-Type":
                    "application/json"
            },
            json={
                "prompt": prompt,
                "steps": int(steps)
            },
            timeout=REQUEST_TIMEOUT
        )

        response.raise_for_status()

        content_type = response.headers.get(
            "content-type",
            ""
        )

        if "application/json" in content_type:

            payload = response.json()

            result = payload.get(
                "result",
                payload
            )

            encoded = (
                result.get("image")
                or result.get("data")
            )

            if not encoded:

                raise RuntimeError(
                    str(
                        payload.get("errors")
                        or "No image returned."
                    )
                )

            if isinstance(encoded, list):
                image_bytes = bytes(encoded)

            else:
                image_bytes = base64.b64decode(
                    encoded
                )

        else:

            image_bytes = response.content

        if not image_bytes:
            raise RuntimeError("Empty image returned.")

        output_dir = (
            Path(tempfile.gettempdir())
            / "alpha_generated"
        )

        output_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        output = output_dir / (
            f"alpha_{time.time_ns()}.png"
        )

        output.write_bytes(
            image_bytes
        )

        return str(output), str(output)

    except Exception as exc:

        logger.exception(
            "Image generation failed."
        )

        raise gr.Error(
            f"Image generation failed: {exc}"
        ) from exc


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

with gr.Blocks(
    title="Alpha AI — Think Beyond Limits"
) as demo:

    # BrowserState has been removed.
    # This uses ordinary Gradio session state instead.
    # The owner ID is retained during the current session.

    browser_owner = gr.State(
        value=str(uuid.uuid4())
    )

    active_chat = gr.State(None)

    gr.Markdown(
        "# 🚀 Alpha AI",
        elem_id="alpha-title"
    )

    gr.Markdown(
        "### Think Beyond Limits",
        elem_id="alpha-subtitle"
    )

    with gr.Tabs():

        # ====================================================
        # CHAT TAB
        # ====================================================

        with gr.Tab("💬 Chat"):

            with gr.Row():

                with gr.Column(scale=1):

                    gr.Markdown(
                        "### 💬 Your conversations"
                    )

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

                    rename_btn = gr.Button(
                        "✏️ Rename Chat"
                    )

                    delete_btn = gr.Button(
                        "🗑️ Delete Chat",
                        variant="stop"
                    )

                with gr.Column(scale=3):

                    chatbot = gr.Chatbot(
                        label="Alpha conversation",
                        height=540,
                        type="messages",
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

                    send_btn = gr.Button(
                        "🚀 Send",
                        variant="primary"
                    )

        # ====================================================
        # IMAGE GENERATION TAB
        # ====================================================

        with gr.Tab("🎨 Generate Image"):

            gr.Markdown(
                "Create images using Cloudflare FLUX."
            )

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

            image_file = gr.File(
                label="Download image"
            )

            image_btn.click(
                generate_image,
                inputs=[
                    image_prompt,
                    image_steps
                ],
                outputs=[
                    generated_image,
                    image_file
                ]
            )

    # ========================================================
    # INITIALIZE APP
    # ========================================================

    demo.load(
        initialize_app,
        inputs=[
            browser_owner
        ],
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
        inputs=[
            browser_owner
        ],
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
        inputs=[
            browser_owner,
            chat_selector
        ],
        outputs=[
            chatbot,
            active_chat
        ]
    )

    # ========================================================
    # RENAME CHAT
    # ========================================================

    rename_btn.click(
        rename_chat_action,
        inputs=[
            browser_owner,
            active_chat,
            rename_box
        ],
        outputs=[
            chat_selector
        ]
    )

    # ========================================================
    # DELETE CHAT
    # ========================================================

    delete_btn.click(
        delete_chat_action,
        inputs=[
            browser_owner,
            active_chat
        ],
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

    gr.Markdown(
        "🔐 Alpha AI · Think Beyond Limits"
    )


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
