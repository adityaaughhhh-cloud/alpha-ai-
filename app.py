import os
import re
import ast
import math
import time
import uuid
import sqlite3
import logging
import tempfile
import base64

from pathlib import Path

import gradio as gr
import requests

from google import genai
from google.genai import types


# ============================================================
# ALPHA AI
# THINK BEYOND LIMITS
# ============================================================

logging.basicConfig(level=logging.INFO)

logger = logging.getLogger("alpha_ai")

APP_NAME = "Alpha AI"
APP_VERSION = "2.1"

PORT = int(os.getenv("PORT", "10000"))


# ============================================================
# ENVIRONMENT VARIABLES
# ============================================================

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")

GEMINI_MODEL = os.getenv(
    "GEMINI_MODEL",
    "gemini-3.8-flash"
)

GEMINI_BACKUP_MODEL = os.getenv(
    "GEMINI_BACKUP_MODEL",
    "gemini-3.5-flash-lite"
)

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

DATABASE_PATH = os.getenv(
    "DATABASE_PATH",
    "alpha_data/alpha.db"
)

MAX_OUTPUT_TOKENS = int(
    os.getenv("MAX_OUTPUT_TOKENS", "4096")
)


# ============================================================
# STORAGE
# ============================================================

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
# API CLIENTS
# ============================================================

gemini_client = None

if GEMINI_API_KEY:

    gemini_client = genai.Client(
        api_key=GEMINI_API_KEY
    )


# ============================================================
# VIDEO REQUEST DETECTION
# ============================================================

VIDEO_INTENT = re.compile(
    r"\b(generate|create|make|produce|render)\b"
    r".{0,100}\b(video|animation|movie|clip)\b"
    r"|\b(video|animation|movie|clip)\b"
    r".{0,100}\b(of|about|showing)\b",
    re.IGNORECASE
)


def is_video_request(message):

    return bool(
        VIDEO_INTENT.search(message or "")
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

                created_at TIMESTAMP
                DEFAULT CURRENT_TIMESTAMP

            )
        """)

        db.execute("""
            CREATE TABLE IF NOT EXISTS messages (

                id INTEGER PRIMARY KEY AUTOINCREMENT,

                conversation_id TEXT NOT NULL,

                role TEXT NOT NULL,

                content TEXT NOT NULL,

                created_at TIMESTAMP
                DEFAULT CURRENT_TIMESTAMP

            )
        """)

        db.execute("""
            CREATE TABLE IF NOT EXISTS video_projects (

                id INTEGER PRIMARY KEY AUTOINCREMENT,

                owner TEXT NOT NULL,

                project_id TEXT NOT NULL,

                created_at TIMESTAMP
                DEFAULT CURRENT_TIMESTAMP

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
            INSERT INTO conversations
            (id, owner, title)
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

                if operator_type == ast.Pow:

                    if abs(right) > 100:

                        raise ValueError("Exponent too large")

                return ALLOWED_OPERATORS[operator_type](
                    left,
                    right
                )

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
# GEMINI CHAT
# ============================================================

def generate_chat_response(history, message):

    if not gemini_client:

        return "Gemini API key is not configured."

    calculator_result = calculate_expression(
        message.strip()
    )

    if calculator_result is not None:

        return f"**Answer:** {calculator_result}"

    contents = []

    for item in history[-20:]:

        if item["role"] == "user":

            contents.append(
                types.Content(
                    role="user",
                    parts=[
                        types.Part(
                            text=item["content"]
                        )
                    ]
                )
            )

        elif item["role"] == "assistant":

            contents.append(
                types.Content(
                    role="model",
                    parts=[
                        types.Part(
                            text=item["content"]
                        )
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

    try:

        response = gemini_client.models.generate_content(

            model=GEMINI_MODEL,

            contents=contents,

            config=types.GenerateContentConfig(

                max_output_tokens=MAX_OUTPUT_TOKENS,

                temperature=0.7

            )

        )

        return response.text or "No response received."

    except Exception as first_error:

        logger.warning(
            "Primary Gemini model failed: %s",
            type(first_error).__name__
        )

        try:

            response = gemini_client.models.generate_content(

                model=GEMINI_BACKUP_MODEL,

                contents=contents,

                config=types.GenerateContentConfig(

                    max_output_tokens=MAX_OUTPUT_TOKENS

                )

            )

            return response.text or "No response received."

        except Exception:

            logger.exception(
                "Gemini backup model failed"
            )

            return (
                "Alpha AI could not generate a response. "
                "Please try again later."
            )


# ============================================================
# MAGIC HOUR API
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

            error_data = response.json()

            message = error_data.get(
                "message",
                response.text[:500]
            )

        except Exception:

            message = response.text[:500]

        raise RuntimeError(
            f"Magic Hour HTTP {response.status_code}: {message}"
        )

    return response.json()


# ============================================================
# MAGIC HOUR IMAGE UPLOAD
# ============================================================

def magic_upload_image(image_path):

    if not image_path:

        return None

    extension = Path(
        image_path
    ).suffix.lower().replace(".", "")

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


# ============================================================
# CREATE MAGIC HOUR VIDEO
# ============================================================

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
        resolution or MAGIC_HOUR_VIDEO_RESOLUTION
    )

    assets = {}

    if mode == "Image to Video":

        if not image_path:

            raise RuntimeError(
                "Upload an image for image-to-video generation."
            )

        uploaded_path = magic_upload_image(
            image_path
        )

        assets["image_file_path"] = uploaded_path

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

        payload["assets"] = assets

    endpoint = (

        "/v1/image-to-video"

        if mode == "Image to Video"

        else "/v1/text-to-video"

    )

    # Do not automatically repeat a video-creation POST.
    # An uncertain network response could mean the job
    # was already accepted by Magic Hour.

    response = requests.post(

        MAGIC_HOUR_BASE_URL + endpoint,

        headers=magic_headers(),

        json=payload,

        timeout=90

    )

    if not response.ok:

        try:

            error_data = response.json()

            message = error_data.get(
                "message",
                response.text[:500]
            )

        except Exception:

            message = response.text[:500]

        raise RuntimeError(
            f"Magic Hour HTTP {response.status_code}: {message}"
        )

    result = response.json()

    project_id = (

        result.get("id")

        or result.get("project_id")

    )

    if not project_id:

        raise RuntimeError(
            "Magic Hour did not return a project ID. "
            "Check your Magic Hour project library before trying again."
        )

    return project_id


# ============================================================
# CHECK VIDEO STATUS
# ============================================================

def get_magic_video_status(project_id):

    if not project_id:

        raise RuntimeError(
            "Project ID is missing."
        )

    return magic_request(

        "GET",

        f"/v1/video-projects/{project_id}"

    )


# ============================================================
# DOWNLOAD COMPLETED VIDEO
# ============================================================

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

    output_path = (

        VIDEO_FOLDER

        / f"alpha_video_{uuid.uuid4().hex}.mp4"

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


# ============================================================
# WAIT FOR MAGIC HOUR VIDEO
# ============================================================

def wait_for_magic_video(

    project_id,

    max_attempts=90,

    interval=10

):

    for attempt in range(max_attempts):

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

        if status == "complete":

            downloads = project.get(
                "downloads",
                []
            )

            if not downloads:

                raise RuntimeError(
                    "Video completed but no download was returned."
                )

            video_url = downloads[0].get("url")

            video_path = download_magic_video(
                video_url
            )

            return video_path

        if status in ("error", "canceled"):

            raise RuntimeError(
                f"Video generation ended: {status}. "
                f"{project.get('error', '')}"
            )

        time.sleep(interval)

    raise TimeoutError(
        "Video is still rendering. Use the Recover Video tab "
        "with your saved Project ID."
    )


# ============================================================
# VIDEO GENERATOR TAB
# ============================================================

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
            "Alpha is waiting for the finished MP4...",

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

            f"{error}\nProject ID: {project_id}",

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


# ============================================================
# RECOVER EXISTING VIDEO
# ============================================================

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

        if status == "complete":

            downloads = project.get(
                "downloads",
                []
            )

            if not downloads:

                raise RuntimeError(
                    "Video is complete but no download is available."
                )

            video_path = download_magic_video(
                downloads[0].get("url")
            )

            return (

                "Video recovered successfully!",

                video_path,

                video_path

            )

        if status in (
            "queued",
            "rendering",
            "draft"
        ):

            return (

                f"Video is still processing. Status: {status}. "
                "Try again later using the same Project ID.",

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


# ============================================================
# ESTIMATE MAGIC HOUR CREDITS
# ============================================================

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

        if credits is None:

            return f"Estimate response: {result}"

        return (
            f"Estimated cost: {credits} credits. "
            "Check your available balance before generating."
        )

    except Exception as error:

        return f"Could not estimate credits: {error}"


# ============================================================
# MAGIC HOUR ACCOUNT
# ============================================================

def check_magic_account():

    try:

        result = magic_request(
            "GET",
            "/v1/account"
        )

        return str(result)

    except Exception as error:

        return f"Could not check account: {error}"


# ============================================================
# CLOUDFLARE IMAGE GENERATION
# ============================================================

def generate_image(prompt):

    if not CLOUDFLARE_API_TOKEN:

        raise gr.Error(
            "Cloudflare API token is missing."
        )

    if not CLOUDFLARE_ACCOUNT_ID:

        raise gr.Error(
            "Cloudflare account ID is missing."
        )

    if not prompt or not prompt.strip():

        raise gr.Error(
            "Please enter an image prompt."
        )

    endpoint = (

        "https://api.cloudflare.com/client/v4/accounts/"

        f"{CLOUDFLARE_ACCOUNT_ID}/ai/run/{IMAGE_MODEL}"

    )

    try:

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

        if "image" in response.headers.get(
            "Content-Type", ""
        ).lower():

            image_bytes = response.content

        else:

            result = response.json()

            image_data = result.get(
                "result", {}
            ).get("image")

            if not image_data:

                raise RuntimeError(
                    "No image returned by Cloudflare."
                )

            image_bytes = base64.b64decode(
                image_data
            )

        output_path = (

            Path(tempfile.gettempdir())

            / f"alpha_image_{uuid.uuid4().hex}.png"

        )

        output_path.write_bytes(
            image_bytes
        )

        return str(output_path)

    except Exception as error:

        logger.exception(
            "Image generation failed"
        )

        raise gr.Error(
            f"Image generation failed: {error}"
        )


# ============================================================
# MAIN CHAT
# VIDEO GENERATION IS INTEGRATED HERE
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

            None,

            None,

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

    # --------------------------------------------------------
    # VIDEO REQUEST ROUTING
    # --------------------------------------------------------

    if is_video_request(message):

        if not MAGIC_HOUR_API_KEY:

            answer = (
                "Video generation is not configured. "
                "The Magic Hour API key is missing."
            )

            save_message(
                conversation_id,
                "assistant",
                answer
            )

            history.append({

                "role": "assistant",

                "content": answer

            })

            yield (

                history,

                "",

                conversation_id,

                None,

                None,

                answer

            )

            return

        project_id = None

        yield (

            history,

            "",

            conversation_id,

            None,

            None,

            "Alpha is submitting your video request..."

        )

        try:

            # Default chat video settings:
            # 5 seconds, text-to-video, 480p.

            project_id = create_magic_video(

                prompt=message,

                seconds=5,

                mode="Text to Video",

                image_path=None,

                resolution=MAGIC_HOUR_VIDEO_RESOLUTION

            )

            save_video_project(
                owner,
                project_id
            )

            yield (

                history,

                "",

                conversation_id,

                None,

                None,

                "Magic Hour accepted the request. "
                "Alpha is waiting for your finished video..."

            )

            # Poll the SAME project.
            # Do not submit another video request.

            video_path = wait_for_magic_video(

                project_id,

                max_attempts=90,

                interval=10

            )

            answer = (
                "Your video has been generated successfully! "
                "It is displayed below. You can download it."
            )

            save_message(
                conversation_id,
                "assistant",
                answer
            )

            history.append({

                "role": "assistant",

                "content": answer

            })

            yield (

                history,

                "",

                conversation_id,

                video_path,

                video_path,

                "Video generation completed successfully."

            )

            return

        except TimeoutError:

            answer = (
                "Your video is still rendering. "
                "Alpha has not submitted another request. "
                "Use the Recover Video tab with your existing Project ID."
            )

            save_message(
                conversation_id,
                "assistant",
                answer
            )

            history.append({

                "role": "assistant",

                "content": answer

            })

            yield (

                history,

                "",

                conversation_id,

                None,

                None,

                f"{answer}\nProject ID: {project_id}"

            )

            return

        except Exception as error:

            logger.exception(
                "Chat video generation failed"
            )

            answer = (
                "Alpha could not retrieve your video. "
                "Check the Magic Hour project status before "
                "submitting another generation request."
            )

            save_message(
                conversation_id,
                "assistant",
                answer
            )

            history.append({

                "role": "assistant",

                "content": answer

            })

            yield (

                history,

                "",

                conversation_id,

                None,

                None,

                f"{answer}\nDetails: {error}\n"
                f"Project ID: {project_id or 'Not received'}"

            )

            return

    # --------------------------------------------------------
    # NORMAL GEMINI CHAT
    # --------------------------------------------------------

    answer = generate_chat_response(

        previous_messages,

        message

    )

    save_message(

        conversation_id,

        "assistant",

        answer

    )

    history.append({

        "role": "assistant",

        "content": answer

    })

    yield (

        history,

        "",

        conversation_id,

        None,

        None,

        ""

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

        )

    )


def select_chat(conversation_id):

    if not conversation_id:

        return [], conversation_id

    return (

        load_messages(conversation_id),

        conversation_id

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

        )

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

    title="Alpha AI - Think Beyond Limits",

    theme=gr.themes.Soft(),

    css=CUSTOM_CSS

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

    gr.Markdown(
        f"Alpha AI Version {APP_VERSION}"
    )

    with gr.Tabs():

        # ====================================================
        # AI CHAT
        # ====================================================

        with gr.Tab("AI Chat"):

            chatbot = gr.Chatbot(

                label="Alpha Conversation",

                height=520,

                elem_id="chatbot"

            )

            message_box = gr.Textbox(

                label="Message Alpha AI",

                placeholder=(
                    "Ask Alpha anything or request a video..."
                ),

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

            # VIDEO OUTPUT IN MAIN CHAT

            chat_video_status = gr.Textbox(

                label="Alpha Video Status",

                lines=3,

                interactive=False

            )

            chat_video = gr.Video(

                label="Your Generated Video"

            )

            chat_video_download = gr.File(

                label="Download Your Video"

            )

            # CHAT HISTORY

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

                chat_video,

                chat_video_download,

                chat_video_status

            ]

            send_button.click(

                chat_function,

                inputs=chat_inputs,

                outputs=chat_outputs,

                concurrency_limit=1,

                concurrency_id="alpha_video"

            )

            message_box.submit(

                chat_function,

                inputs=chat_inputs,

                outputs=chat_outputs,

                concurrency_limit=1,

                concurrency_id="alpha_video"

            )

            clear_button.click(

                new_chat,

                inputs=[owner_state],

                outputs=[

                    chatbot,

                    conversation_state,

                    conversation_dropdown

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

                    conversation_state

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

                    conversation_dropdown

                ]

            )

        # ====================================================
        # IMAGE GENERATOR
        # ====================================================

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

            def create_image(prompt):

                path = generate_image(prompt)

                return path, path

            image_button.click(

                create_image,

                inputs=[image_prompt],

                outputs=[

                    generated_image,

                    image_download

                ]

            )

        # ====================================================
        # VIDEO GENERATOR
        # ====================================================

        with gr.Tab("AI Video Generator"):

            gr.Markdown(
                "## Magic Hour Video Generation"
            )

            gr.Markdown(
                "You can also generate videos directly from AI Chat."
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

                label="Video Duration"

            )

            video_resolution = gr.Dropdown(

                choices=["480p"],

                value="480p",

                label="Resolution"

            )

            estimate_button = gr.Button(
                "Estimate Credits"
            )

            estimate_output = gr.Textbox(

                label="Estimated Cost",

                interactive=False

            )

            account_button = gr.Button(
                "Check Magic Hour Credits"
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

        # ====================================================
        # RECOVER VIDEO
        # ====================================================

        with gr.Tab("Recover Video"):

            gr.Markdown(
                """
                ## Recover an Existing Video

                Enter the original Magic Hour Project ID.

                This checks the existing project.
                It does not create another video.
                """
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

        # ====================================================
        # ABOUT
        # ====================================================

        with gr.Tab("About Alpha"):

            gr.Markdown(
                """
                # About Alpha AI

                **Alpha AI — Think Beyond Limits**

                Alpha AI supports:

                - General AI conversations
                - Learning and education
                - Mathematics and science
                - Image generation
                - Video generation

                **Powered by:**

                - Google Gemini
                - Cloudflare Workers AI
                - Magic Hour

                Alpha AI is continuously being developed.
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
