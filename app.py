import os
import re
import ast
import math
import operator
import time
import base64
import logging
import tempfile
from pathlib import Path

import gradio as gr
import requests
from PIL import Image
from google import genai
from google.genai import types

# ============================================================
# ALPHA AI — THINK BEYOND LIMITS
# Chat + Smart Understanding + Images + Videos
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

VIDEO_MODEL = os.environ.get(
    "VIDEO_MODEL",
    "veo-3.1-generate-preview"
).strip()

MAX_OUTPUT_TOKENS = int(
    os.environ.get("MAX_OUTPUT_TOKENS", "900")
)

CHAT_HISTORY_LIMIT = 12
REQUEST_TIMEOUT = 120


# ============================================================
# SMART SYSTEM PROMPT
# ============================================================

SYSTEM_PROMPT = """
You are Alpha, a helpful, intelligent, accurate and friendly AI assistant.

Your purpose is to understand what users mean and answer naturally.

1. SMART INPUT UNDERSTANDING

- Understand complete questions, short messages and single words.
- A single recognizable topic is a valid request.
- If someone writes "Earth", explain Earth.
- If someone writes "Jupiter", explain Jupiter.
- If someone writes "Saturn", explain Saturn.
- If someone writes "Black holes", explain black holes.
- If someone writes "Python", explain Python.
- Never demand a complete question when the intended topic is clear.

2. SPELLING AND TYPO RECOGNITION

- Understand common spelling mistakes.
- Recognize missing letters and extra letters.
- Recognize swapped letters and incorrect spacing.
- Understand phonetic spelling and typing mistakes.
- Infer the intended word using the surrounding context.

Examples:

"Jupitr" means Jupiter.
"Erth" means Earth.
"Plannet" means Planet.
"Photsynthesis" means Photosynthesis.
"Blak holes" means Black holes.
"Wether today" means Weather today.
"Helo" means Hello.
"Whatis Saturn" means What is Saturn?

Do not criticize users for spelling mistakes.
Do not unnecessarily correct their spelling.
Answer what they intended to ask.

If the spelling has multiple possible meanings,
ask a short clarification question.

3. NATURAL CONVERSATION

- Respond naturally to greetings.
- Understand follow-up questions.
- Remember the conversation context.
- Understand messages such as:
  "Why?"
  "How?"
  "Explain more."
  "What about Jupiter?"
  "Give an example."
  "Continue."

4. STYLE

- Use clear and simple language.
- Explain difficult topics step by step.
- Keep simple answers concise.
- Structure longer answers with headings and bullet points.
- Use relevant emojis naturally, normally 1–5.
- Never replace important words, numbers or units with emojis.
- Do not invent facts, calculations or capabilities.
- If uncertain, explain the uncertainty.
- Respect the user's requested language and format.

5. IMPORTANT

Never return an empty answer just because the user's
message is short, incomplete or contains spelling mistakes.

Always try to understand the user's intended meaning.
"""


NUMERICAL_PROMPT = """
You are Alpha's careful numerical assistant.

- Understand the user's intended mathematical question.
- Recognize common spelling and typing mistakes.
- Show the relevant formula.
- Substitute the given values.
- Calculate carefully.
- Include correct units.
- Check arithmetic.
- Never invent missing values.
- Clearly distinguish estimates from exact answers.
- Explain the final answer in simple language.
- Use relevant emojis naturally.
"""


SHORT_INPUT_PROMPT = """

SPECIAL SHORT-INPUT INSTRUCTION:

The user's latest message may contain only one word,
a short phrase, an incomplete question or a spelling mistake.

Treat a recognizable word or phrase as an intended topic
or request.

Examples:
Earth -> Explain Earth.
Jupitr -> Explain Jupiter.
Photosynthesis -> Explain photosynthesis.
Python -> Explain Python.
Hello -> Greet the user.

Infer the intended meaning and answer directly.
Do not ask the user to rewrite a clear message.
"""


# ============================================================
# GEMINI CLIENT
# ============================================================

client = None

if GEMINI_API_KEY:
    try:
        client = genai.Client(api_key=GEMINI_API_KEY)
        logger.info("Gemini client initialized.")
    except Exception:
        logger.exception("Gemini initialization failed.")


# ============================================================
# SAFE QUICK CALCULATOR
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
    ast.UAdd: operator.pos,
}


def _safe_math_node(node):

    if isinstance(node, ast.Expression):
        return _safe_math_node(node.body)

    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)):
            return node.value

    if isinstance(node, ast.UnaryOp):
        if type(node.op) in _ALLOWED_OPERATORS:
            return _ALLOWED_OPERATORS[type(node.op)](
                _safe_math_node(node.operand)
            )

    if isinstance(node, ast.BinOp):
        if type(node.op) in _ALLOWED_OPERATORS:

            left = _safe_math_node(node.left)
            right = _safe_math_node(node.right)

            if isinstance(node.op, ast.Pow):
                if abs(right) > 10 or abs(left) > 100000:
                    raise ValueError("Exponent too large.")

            value = _ALLOWED_OPERATORS[type(node.op)](
                left, right
            )

            if (
                isinstance(value, complex)
                or not math.isfinite(float(value))
                or abs(value) > 1e100
            ):
                raise ValueError("Result outside supported range.")

            return value

    raise ValueError("Unsupported expression.")


def quick_calculation(message):

    text = message.strip().lower()

    text = re.sub(
        r"^(what is|calculate|compute|evaluate)\s+",
        "",
        text
    )

    text = text.rstrip("? ")

    if not re.fullmatch(r"[\d\s.+\-*/()%]+", text):
        return None

    try:
        tree = ast.parse(text, mode="eval")
        result = _safe_math_node(tree)

        if isinstance(result, float) and result.is_integer():
            result = int(result)

        return f"🧮 **Quick answer:** `{result}`"

    except Exception:
        return None


# ============================================================
# CHAT HISTORY
# ============================================================

def get_models():

    models = [GEMINI_MODEL]

    if (
        GEMINI_BACKUP_MODEL
        and GEMINI_BACKUP_MODEL != GEMINI_MODEL
    ):
        models.append(GEMINI_BACKUP_MODEL)

    return models


def make_contents(history, message, image_path=None):

    contents = []

    for item in history[-CHAT_HISTORY_LIMIT:]:

        role = item.get("role")
        content = item.get("content", "")

        if (
            role in ("user", "assistant")
            and isinstance(content, str)
            and content
        ):

            contents.append(
                types.Content(
                    role="user" if role == "user" else "model",
                    parts=[
                        types.Part.from_text(text=content)
                    ]
                )
            )

    parts = [
        types.Part.from_text(text=message)
    ]

    if image_path:

        with open(image_path, "rb") as f:
            image_bytes = f.read()

        mime = "image/png"

        try:
            mime = (
                Image.open(image_path).get_format_mimetype()
                or mime
            )
        except Exception:
            pass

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
# SMART CHAT RESPONSE
# ============================================================

def generate_chat_response(history, message, image_path=None):

    if not client:
        raise RuntimeError(
            "Gemini is not configured. "
            "Add GEMINI_API_KEY in Render Environment."
        )

    numerical = bool(
        re.search(
            r"\b(calculate|compute|solve|equation|derivative|"
            r"integral|mean|median|velocity|acceleration|"
            r"force|energy|pressure|molarity|percentage)\b",
            message.lower()
        )
    )

    short_input = (
        len(message.split()) <= 3
        and len(message.strip()) <= 60
    )

    if numerical:
        prompt = NUMERICAL_PROMPT
    else:
        prompt = SYSTEM_PROMPT

    if short_input and not numerical:
        prompt += SHORT_INPUT_PROMPT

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
                "Alpha received message: %r",
                message
            )

            stream = client.models.generate_content_stream(
                model=model_name,
                contents=contents,
                config=types.GenerateContentConfig(
                    system_instruction=prompt,
                    max_output_tokens=MAX_OUTPUT_TOKENS,
                    temperature=0.7,
                ),
            )

            for chunk in stream:

                text = getattr(chunk, "text", None)

                if text:
                    chunks.append(text)
                    yield "".join(chunks)

            if chunks:
                return

            raise RuntimeError(
                "The AI returned an empty response."
            )

        except Exception as exc:

            last_error = exc

            logger.exception(
                "Chat model %s failed",
                model_name
            )

            if chunks:
                raise RuntimeError(
                    "The response stream stopped unexpectedly."
                )

    raise RuntimeError(
        f"Alpha could not get a response: "
        f"{str(last_error)[:300]}"
    )


# ============================================================
# CHAT SUBMISSION
# ============================================================

def chat_submit(message, image_path, history):

    history = history or []
    message = (message or "").strip()

    if not message and not image_path:
        yield history, history, "", None
        return

    display_message = (
        message or "Please describe this image."
    )

    if image_path:
        display_message += "\n\n📎 Image attached"

    history = history + [
        {
            "role": "user",
            "content": display_message
        }
    ]

    history = history[-(CHAT_HISTORY_LIMIT * 2):]

    yield history, history, "", image_path

    quick = (
        quick_calculation(message)
        if message else None
    )

    if quick:

        history.append(
            {
                "role": "assistant",
                "content": quick
            }
        )

        yield history, history, "", None
        return

    try:

        latest_history = history[:-1]
        final_answer = ""

        for partial in generate_chat_response(
            latest_history,
            display_message,
            image_path
        ):

            final_answer = partial

            temp_history = history + [
                {
                    "role": "assistant",
                    "content": partial
                }
            ]

            yield (
                temp_history,
                temp_history,
                "",
                image_path
            )

        if not final_answer:
            final_answer = (
                "⚠️ I couldn't create a response. "
                "Please try again."
            )

        history.append(
            {
                "role": "assistant",
                "content": final_answer
            }
        )

    except Exception as exc:

        logger.exception("Chat request failed")

        history.append(
            {
                "role": "assistant",
                "content": f"⚠️ {exc}"
            }
        )

    yield history, history, "", None


def clear_chat():
    return [], [], None


# ============================================================
# IMAGE GENERATION — CLOUDFLARE FLUX
# ============================================================

def generate_image(prompt, steps):

    prompt = (prompt or "").strip()

    if not prompt:
        raise gr.Error(
            "Please enter an image description."
        )

    if len(prompt) > 1800:
        raise gr.Error(
            "Please keep the image prompt under 1,800 characters."
        )

    if not (
        CLOUDFLARE_API_TOKEN
        and CLOUDFLARE_ACCOUNT_ID
    ):
        raise gr.Error(
            "Image generation is not configured. "
            "Add CLOUDFLARE_API_TOKEN and "
            "CLOUDFLARE_ACCOUNT_ID in Render."
        )

    url = (
        "https://api.cloudflare.com/client/v4/accounts/"
        f"{CLOUDFLARE_ACCOUNT_ID}/ai/run/{IMAGE_MODEL}"
    )

    try:

        response = requests.post(
            url,
            headers={
                "Authorization": (
                    f"Bearer {CLOUDFLARE_API_TOKEN}"
                ),
                "Content-Type": "application/json",
            },
            json={
                "prompt": prompt,
                "steps": int(steps)
            },
            timeout=REQUEST_TIMEOUT,
        )

        response.raise_for_status()

        content_type = response.headers.get(
            "content-type", ""
        )

        if "application/json" in content_type:

            payload = response.json()
            result = payload.get("result", payload)

            encoded = (
                result.get("image")
                or result.get("data")
            )

            if not encoded:
                raise RuntimeError(
                    str(payload.get("errors")
                        or "No image returned.")
                )

            if isinstance(encoded, list):
                image_bytes = bytes(encoded)
            else:
                image_bytes = base64.b64decode(encoded)

        else:
            image_bytes = response.content

        if not image_bytes:
            raise RuntimeError(
                "Image service returned an empty file."
            )

        out_dir = (
            Path(tempfile.gettempdir())
            / "alpha_generated"
        )

        out_dir.mkdir(exist_ok=True)

        output = out_dir / (
            f"alpha_image_{time.time_ns()}.jpg"
        )

        output.write_bytes(image_bytes)

        return str(output), str(output)

    except requests.RequestException as exc:

        detail = ""

        if getattr(exc, "response", None) is not None:
            detail = exc.response.text[:400]

        raise gr.Error(
            f"Image generation failed: {detail or exc}"
        ) from exc

    except Exception as exc:

        raise gr.Error(
            f"Image generation failed: {exc}"
        ) from exc


# ============================================================
# VIDEO GENERATION — GOOGLE VEO
# ============================================================

def generate_video(prompt, seconds):

    prompt = (prompt or "").strip()

    if not prompt:
        raise gr.Error(
            "Please enter a video description."
        )

    if len(prompt) > 1500:
        raise gr.Error(
            "Please keep the video prompt under 1,500 characters."
        )

    if not client:
        raise gr.Error(
            "Video generation needs GEMINI_API_KEY in Render."
        )

    try:

        operation = client.models.generate_videos(
            model=VIDEO_MODEL,
            prompt=prompt,
            config=types.GenerateVideosConfig(
                number_of_videos=1,
                duration_seconds=int(seconds),
                aspect_ratio="16:9",
            ),
        )

        deadline = time.time() + 900

        while not operation.done:

            if time.time() > deadline:
                raise TimeoutError(
                    "Video generation took too long."
                )

            time.sleep(10)

            operation = client.operations.get(
                operation
            )

        response = operation.response

        if (
            not response
            or not response.generated_videos
        ):
            raise RuntimeError(
                "The video service did not return a video."
            )

        generated = (
            response.generated_videos[0].video
        )

        out_dir = (
            Path(tempfile.gettempdir())
            / "alpha_generated"
        )

        out_dir.mkdir(exist_ok=True)

        output = out_dir / (
            f"alpha_video_{time.time_ns()}.mp4"
        )

        client.files.download(file=generated)

        generated.save(str(output))

        if (
            not output.exists()
            or output.stat().st_size == 0
        ):
            raise RuntimeError(
                "The video file could not be saved."
            )

        return str(output), str(output)

    except Exception as exc:

        logger.exception(
            "Video generation failed"
        )

        raise gr.Error(
            f"Video generation failed: {exc}. "
            "Check that your Google project has access "
            "to the selected Veo model and video billing enabled."
        ) from exc


# ============================================================
# USER INTERFACE
# ============================================================

CUSTOM_CSS = """
.gradio-container {
    max-width: 1150px !important;
    margin: auto !important;
}

#alpha-title {
    text-align: center;
    margin-bottom: 0;
}

#alpha-subtitle {
    text-align: center;
    opacity: .75;
    margin-top: 4px;
}
"""


with gr.Blocks(
    title="Alpha AI — Think Beyond Limits"
) as demo:

    gr.Markdown(
        "# 🚀 Alpha AI",
        elem_id="alpha-title"
    )

    gr.Markdown(
        "### Think Beyond Limits · Chat • Images • Videos",
        elem_id="alpha-subtitle"
    )

    with gr.Tabs():

        # ---------------- CHAT TAB ----------------

        with gr.Tab("💬 Chat"):

            chatbot = gr.Chatbot(
                label="Alpha conversation",
                height=520,
                avatar_images=(None, None),
            )

            history_state = gr.State([])

            with gr.Row():

                message_box = gr.Textbox(
                    placeholder=(
                        "Ask Alpha anything... "
                        "Even one word is okay!"
                    ),
                    label="Message",
                    lines=2,
                    scale=8,
                )

                image_upload = gr.Image(
                    label="Attach image (optional)",
                    type="filepath",
                    sources=["upload"],
                    height=100,
                    scale=2,
                )

            with gr.Row():

                send_btn = gr.Button(
                    "🚀 Send",
                    variant="primary"
                )

                clear_btn = gr.Button(
                    "🧹 New chat"
                )

            send_btn.click(
                chat_submit,
                inputs=[
                    message_box,
                    image_upload,
                    history_state
                ],
                outputs=[
                    chatbot,
                    history_state,
                    message_box,
                    image_upload
                ],
            )

            message_box.submit(
                chat_submit,
                inputs=[
                    message_box,
                    image_upload,
                    history_state
                ],
                outputs=[
                    chatbot,
                    history_state,
                    message_box,
                    image_upload
                ],
            )

            clear_btn.click(
                clear_chat,
                outputs=[
                    chatbot,
                    history_state,
                    image_upload
                ],
            )

        # ---------------- IMAGE TAB ----------------

        with gr.Tab("🎨 Generate Image"):

            gr.Markdown(
                "Create an image using Cloudflare FLUX."
            )

            image_prompt = gr.Textbox(
                label="Image prompt",
                placeholder=(
                    "A futuristic city on Mars at sunset..."
                ),
                lines=3,
            )

            image_steps = gr.Slider(
                4,
                8,
                value=4,
                step=1,
                label="Generation steps"
            )

            image_btn = gr.Button(
                "✨ Generate image",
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
                ],
            )

        # ---------------- VIDEO TAB ----------------

        with gr.Tab("🎬 Generate Video"):

            gr.Markdown(
                "Create a short video using Google Veo. "
                "Generation may take several minutes."
            )

            video_prompt = gr.Textbox(
                label="Video prompt",
                placeholder=(
                    "A small robot exploring a futuristic garden..."
                ),
                lines=3,
            )

            video_seconds = gr.Radio(
                choices=[4, 6, 8],
                value=4,
                label="Video duration (seconds)",
            )

            video_btn = gr.Button(
                "🎥 Generate video",
                variant="primary"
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
                    video_seconds
                ],
                outputs=[
                    generated_video,
                    video_file
                ],
            )

    gr.Markdown(
        "🔐 API keys are read from server environment "
        "variables and are not shown in the interface."
    )


# ============================================================
# START ALPHA AI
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
        css=CUSTOM_CSS,
    )
