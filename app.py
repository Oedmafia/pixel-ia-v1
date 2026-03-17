import io
import os
import uuid
import secrets
import urllib.request
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from flask import (
    Flask, render_template, request,
    send_from_directory, redirect, url_for, session,
)
from PIL import Image, ImageFilter, ImageEnhance
from rembg import remove

load_dotenv()

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", secrets.token_hex(32))

UPLOAD_FOLDER = Path("static/uploads")
RESULT_FOLDER = Path("static/results")
EDITOR_FOLDER = Path("static/editor")
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp"}

app.config["MAX_CONTENT_LENGTH"] = 200 * 1024 * 1024  # 200MB (fotos brutas de LoRA)

for folder in [UPLOAD_FOLDER, RESULT_FOLDER, EDITOR_FOLDER]:
    folder.mkdir(parents=True, exist_ok=True)

# ─── Blueprints ───────────────────────────────────────────────────────────────
from lora import lora_bp  # noqa: E402 (import after app creation is intentional)
app.register_blueprint(lora_bp)

from video import video_bp  # noqa: E402
app.register_blueprint(video_bp)


def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


# ─── Gemini (free tier — só texto/análise) ────────────────────────────────────

def get_gemini_client():
    from google import genai
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key or api_key == "your_gemini_api_key_here":
        raise ValueError("Configure GEMINI_API_KEY no arquivo .env")
    return genai.Client(api_key=api_key)


def gemini_enhance_bg_prompt(description: str) -> str:
    """Converte descrição do usuário em prompt detalhado para FLUX gerar fundo."""
    client = get_gemini_client()
    response = client.models.generate_content(
        model="gemini-2.0-flash",
        contents=(
            f'You are an expert at writing prompts for the FLUX image generation model.\n'
            f'Convert this background description into a detailed, photorealistic English prompt.\n'
            f'Description: "{description}"\n'
            f'Return ONLY the prompt. Make it visually rich and detailed.'
        ),
    )
    return response.candidates[0].content.parts[0].text.strip()


def gemini_create_edit_prompt(image_bytes: bytes, instruction: str) -> str:
    """Analisa imagem + instrução e cria prompt FLUX para img2img."""
    from google.genai import types
    client = get_gemini_client()
    response = client.models.generate_content(
        model="gemini-2.0-flash",
        contents=[
            types.Part.from_bytes(data=image_bytes, mime_type="image/png"),
            (
                f'You are an expert at writing prompts for FLUX image-to-image editing.\n'
                f'The user wants to edit this image: "{instruction}"\n'
                f'Based on what you see, write a detailed English prompt describing the desired final result.\n'
                f'Return ONLY the prompt, no explanations.'
            ),
        ],
    )
    return response.candidates[0].content.parts[0].text.strip()


def gemini_bg_from_subject(image_bytes: bytes, description: str) -> str:
    """Analisa o sujeito na imagem original e gera prompt de fundo compatível para compositing."""
    from google.genai import types
    client = get_gemini_client()
    response = client.models.generate_content(
        model="gemini-2.0-flash",
        contents=[
            types.Part.from_bytes(data=image_bytes, mime_type="image/png"),
            (
                f'You are a professional photo compositor. Analyze the subject in this image.\n'
                f'The user wants this background: "{description}"\n\n'
                f'Your task: write a FLUX background-only prompt that will look natural when '
                f'the subject is composited onto it.\n\n'
                f'Guidelines:\n'
                f'- Match the lighting direction, intensity and color temperature visible on the subject\n'
                f'- Use subtle depth of field (slightly soft background integrates better)\n'
                f'- Match the perspective and scale appropriate for the subject\n'
                f'- Do NOT include the subject in the prompt — background elements only\n'
                f'- Photorealistic, high quality\n\n'
                f'Return ONLY the English background prompt, no explanations.'
            ),
        ],
    )
    return response.candidates[0].content.parts[0].text.strip()


# ─── Compositing helpers ──────────────────────────────────────────────────────

def feather_subject_edges(subject: Image.Image, radius: float = 2.5) -> Image.Image:
    """Suaviza as bordas do canal alpha para eliminar o recorte duro."""
    r, g, b, a = subject.split()
    a_arr = np.array(a, dtype=np.float32)
    a_blurred = np.array(a.filter(ImageFilter.GaussianBlur(radius=radius)), dtype=np.float32)
    # Aplica o blur apenas onde o alpha é de borda (5–250); preserva interior sólido
    edge = (a_arr > 5) & (a_arr < 250)
    a_final = np.where(edge, a_blurred, a_arr).clip(0, 255).astype("uint8")
    return Image.merge("RGBA", (r, g, b, Image.fromarray(a_final, "L")))


def color_cast_subject(subject: Image.Image, background: Image.Image,
                        strength: float = 0.10) -> Image.Image:
    """Aplica uma leve tonalidade do fundo sobre o sujeito para harmonização de cor.

    Pega a cor média da região central do fundo e aplica como cast sutil nas
    bordas semitransparentes do sujeito, fazendo-o parecer "iluminado" por aquele ambiente.
    """
    bg_arr = np.array(background.convert("RGB"), dtype=np.float32)
    # Usa o centro do fundo para evitar bordas que podem ter artefatos
    h, w = bg_arr.shape[:2]
    cy, cx = h // 4, w // 4
    bg_mean = bg_arr[cy:cy * 3, cx:cx * 3].mean(axis=(0, 1))  # [R, G, B]

    s_arr = np.array(subject, dtype=np.float32)  # RGBA
    alpha_norm = (s_arr[:, :, 3] / 255.0)[:, :, np.newaxis]  # (H, W, 1)

    # Blenda cada canal RGB em função do alpha (pixels opacos recebem menos cast)
    for c in range(3):
        s_arr[:, :, c] = (
            s_arr[:, :, c] * (1.0 - strength * alpha_norm[:, :, 0])
            + bg_mean[c] * strength * alpha_norm[:, :, 0]
        )

    return Image.fromarray(np.clip(s_arr, 0, 255).astype("uint8"), "RGBA")


def finalize_composite(composite: Image.Image) -> Image.Image:
    """Ajustes finais leves para dar coesão à imagem composta."""
    img = ImageEnhance.Contrast(composite).enhance(1.04)
    img = ImageEnhance.Color(img).enhance(1.06)
    img = ImageEnhance.Sharpness(img).enhance(0.96)  # suavização leve nas bordas
    return img


# ─── Fal.ai ───────────────────────────────────────────────────────────────────

def _fal_setup():
    """Configura a chave do Fal.ai via env var (exigido pelo SDK)."""
    import fal_client  # noqa: F401
    key = os.environ.get("FAL_KEY", "")
    if not key or key == "your_fal_key_here":
        raise ValueError("Configure FAL_KEY no arquivo .env")
    os.environ["FAL_KEY"] = key


def fal_generate_bg(prompt: str, width: int, height: int) -> bytes:
    """Gera imagem de fundo com FLUX schnell (rápido e barato)."""
    import fal_client
    _fal_setup()

    # Fal.ai aceita dimensões múltiplas de 32, entre 512 e 1440
    width = min(max((width // 32) * 32, 512), 1440)
    height = min(max((height // 32) * 32, 512), 1440)

    result = fal_client.subscribe(
        "fal-ai/flux/schnell",
        arguments={
            "prompt": prompt,
            "image_size": {"width": width, "height": height},
            "num_inference_steps": 4,
            "num_images": 1,
            "enable_safety_checker": True,
        },
        with_logs=False,
    )

    image_url = result["images"][0]["url"]
    with urllib.request.urlopen(image_url) as r:
        return r.read()


def fal_create_image(prompt: str, image_size: str = "square_hd") -> bytes:
    """Gera imagem do zero com FLUX 2 Klein."""
    import fal_client
    _fal_setup()

    result = fal_client.subscribe(
        "fal-ai/flux-2/klein/9b/base",
        arguments={
            "prompt": prompt,
            "image_size": image_size,
            "num_images": 1,
            "enable_safety_checker": True,
        },
        with_logs=False,
    )

    image_url = result["images"][0]["url"]
    with urllib.request.urlopen(image_url) as r:
        return r.read()


def fal_img2img(image_path: Path, prompt: str, strength: float = 0.75) -> bytes:
    """Edita imagem com FLUX dev image-to-image."""
    import fal_client
    _fal_setup()

    # Faz upload da imagem para o storage do Fal.ai
    image_url = fal_client.upload_file(str(image_path))

    result = fal_client.subscribe(
        "fal-ai/flux/dev/image-to-image",
        arguments={
            "image_url": image_url,
            "prompt": prompt,
            "strength": strength,
            "num_inference_steps": 28,
            "guidance_scale": 3.5,
            "num_images": 1,
            "enable_safety_checker": True,
        },
        with_logs=False,
    )

    result_url = result["images"][0]["url"]
    with urllib.request.urlopen(result_url) as r:
        return r.read()


# ─── Remove BG ────────────────────────────────────────────────────────────────

@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")


@app.route("/upload", methods=["POST"])
def upload():
    file = request.files.get("image")

    if not file or file.filename == "":
        return render_template("index.html", error="Nenhuma imagem selecionada.")
    if not allowed_file(file.filename):
        return render_template("index.html", error="Formato inválido. Use PNG, JPG, JPEG ou WEBP.")

    file_id = uuid.uuid4().hex
    ext = file.filename.rsplit(".", 1)[1].lower()
    original_filename = f"{file_id}_original.{ext}"
    result_filename = f"{file_id}_result.png"

    original_path = UPLOAD_FOLDER / original_filename
    result_path = RESULT_FOLDER / result_filename

    image_data = file.read()
    Image.open(io.BytesIO(image_data)).save(original_path)

    output_data = remove(image_data)
    Image.open(io.BytesIO(output_data)).save(result_path, format="PNG")

    return render_template(
        "result.html",
        original=f"uploads/{original_filename}",
        result=f"results/{result_filename}",
        result_filename=result_filename,
    )


@app.route("/download/<filename>")
def download(filename):
    return send_from_directory(RESULT_FOLDER, filename, as_attachment=True)


# ─── Trocar Fundo com IA ──────────────────────────────────────────────────────

@app.route("/bg-replace", methods=["GET"])
def bg_replace():
    return render_template("bg_replace.html")


@app.route("/bg-replace/process", methods=["POST"])
def bg_replace_process():
    file = request.files.get("image")
    bg_description = request.form.get("background", "").strip()

    if not file or file.filename == "":
        return render_template("bg_replace.html", error="Nenhuma imagem selecionada.")
    if not allowed_file(file.filename):
        return render_template("bg_replace.html", error="Formato inválido.")
    if not bg_description:
        return render_template("bg_replace.html", error="Descreva o fundo desejado.")

    file_id = uuid.uuid4().hex

    # 1. Carrega e redimensiona para tamanho de processamento (max 1440px)
    image_bytes = file.read()
    img = Image.open(io.BytesIO(image_bytes)).convert("RGBA")
    w, h = img.size
    MAX_DIM = 1440
    if max(w, h) > MAX_DIM:
        scale = MAX_DIM / max(w, h)
        w, h = int(w * scale), int(h * scale)
        img = img.resize((w, h), Image.LANCZOS)

    orig_path = UPLOAD_FOLDER / f"{file_id}_original.png"
    img.save(orig_path, format="PNG")

    # 2. Remove fundo com rembg
    no_bg_bytes = remove(orig_path.read_bytes())
    subject = Image.open(io.BytesIO(no_bg_bytes)).convert("RGBA")

    # 3. Suaviza as bordas do recorte (feathering no alpha)
    subject = feather_subject_edges(subject, radius=2.5)

    # 4. Gemini analisa o sujeito original e cria prompt de fundo compatível (free)
    #    Fallback em cascata: análise visual → só melhorar texto → texto puro
    try:
        flux_prompt = gemini_bg_from_subject(orig_path.read_bytes(), bg_description)
    except Exception:
        try:
            flux_prompt = gemini_enhance_bg_prompt(bg_description)
        except Exception:
            flux_prompt = bg_description

    # 5. Fal.ai FLUX gera o fundo
    try:
        bg_bytes = fal_generate_bg(flux_prompt, w, h)
    except Exception as e:
        return render_template("bg_replace.html", error=f"Erro ao gerar fundo: {e}")

    # 6. Aplica cast de cor do fundo sobre o sujeito (harmonização)
    background_rgb = Image.open(io.BytesIO(bg_bytes)).convert("RGB").resize((w, h), Image.LANCZOS)
    subject = color_cast_subject(subject, background_rgb, strength=0.10)

    # 7. Composição final
    background_rgba = background_rgb.convert("RGBA")
    composite = Image.alpha_composite(background_rgba, subject)

    # 8. Ajustes finais de coesão
    final = finalize_composite(composite.convert("RGB"))

    result_path = RESULT_FOLDER / f"{file_id}_result.png"
    final.save(result_path, format="PNG")

    return render_template(
        "result.html",
        original=f"uploads/{file_id}_original.png",
        result=f"results/{file_id}_result.png",
        result_filename=f"{file_id}_result.png",
        prompt_used=flux_prompt,
    )


# ─── Editor IA (Gemini interpreta → Fal.ai edita) ────────────────────────────

@app.route("/editor", methods=["GET"])
def editor():
    return render_template("editor.html", es=session.get("editor"))


@app.route("/editor/start", methods=["POST"])
def editor_start():
    file = request.files.get("image")
    instruction = request.form.get("instruction", "").strip()

    if not file or file.filename == "":
        return render_template("editor.html", es=None, error="Nenhuma imagem selecionada.")
    if not allowed_file(file.filename):
        return render_template("editor.html", es=None, error="Formato inválido.")
    if not instruction:
        return render_template("editor.html", es=None, error="Escreva uma instrução.")

    session_id = uuid.uuid4().hex
    session_folder = EDITOR_FOLDER / session_id
    session_folder.mkdir(parents=True, exist_ok=True)

    # Salva original
    image_bytes = file.read()
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    original_path = session_folder / "original.png"
    img.save(original_path, format="PNG")

    # Gemini: analisa imagem + cria prompt FLUX
    try:
        flux_prompt = gemini_create_edit_prompt(original_path.read_bytes(), instruction)
    except Exception:
        flux_prompt = instruction

    # Fal.ai: img2img
    try:
        result_bytes = fal_img2img(original_path, flux_prompt)
    except Exception as e:
        return render_template("editor.html", es=None, error=f"Erro ao editar: {e}")

    step_path = session_folder / "step_0.png"
    step_path.write_bytes(result_bytes)
    current_image = f"editor/{session_id}/step_0.png"

    session["editor"] = {
        "session_id": session_id,
        "current_image": current_image,
        "step": 0,
        "history": [
            {"instruction": instruction, "prompt": flux_prompt, "image": current_image}
        ],
    }

    return redirect(url_for("editor"))


@app.route("/editor/refine", methods=["POST"])
def editor_refine():
    es = session.get("editor")
    if not es:
        return redirect(url_for("editor"))

    instruction = request.form.get("instruction", "").strip()
    if not instruction:
        return redirect(url_for("editor"))

    current_path = Path("static") / es["current_image"]

    # Gemini: analisa imagem atual + nova instrução
    try:
        flux_prompt = gemini_create_edit_prompt(current_path.read_bytes(), instruction)
    except Exception:
        flux_prompt = instruction

    # Fal.ai: img2img
    try:
        result_bytes = fal_img2img(current_path, flux_prompt)
    except Exception as e:
        es["last_error"] = str(e)
        session.modified = True
        return redirect(url_for("editor"))

    session_id = es["session_id"]
    step = es["step"] + 1
    step_path = EDITOR_FOLDER / session_id / f"step_{step}.png"
    step_path.write_bytes(result_bytes)
    current_image = f"editor/{session_id}/step_{step}.png"

    session["editor"] = {
        "session_id": session_id,
        "current_image": current_image,
        "step": step,
        "history": es["history"] + [
            {"instruction": instruction, "prompt": flux_prompt, "image": current_image}
        ],
    }

    return redirect(url_for("editor"))


@app.route("/editor/reset")
def editor_reset():
    session.pop("editor", None)
    return redirect(url_for("editor"))


@app.route("/editor/download")
def editor_download():
    es = session.get("editor")
    if not es:
        return redirect(url_for("editor"))
    folder = EDITOR_FOLDER / es["session_id"]
    filename = Path(es["current_image"]).name
    return send_from_directory(folder, filename, as_attachment=True)


# ─── Criar Imagem ─────────────────────────────────────────────────────────────

SIZES = {
    "square":    ("square_hd",       "Quadrado (1:1)"),
    "landscape": ("landscape_16_9",  "Paisagem (16:9)"),
    "portrait":  ("portrait_16_9",   "Retrato (9:16)"),
    "photo":     ("landscape_4_3",   "Foto (4:3)"),
}


@app.route("/create", methods=["GET"])
def create():
    return render_template("create.html", sizes=SIZES)


@app.route("/create/generate", methods=["POST"])
def create_generate():
    prompt = request.form.get("prompt", "").strip()
    size_key = request.form.get("size", "square")

    if not prompt:
        return render_template("create.html", sizes=SIZES, error="Escreva um prompt.")

    fal_size, size_label = SIZES.get(size_key, SIZES["square"])

    # Gemini enriquece o prompt (free) — com fallback
    try:
        client = get_gemini_client()
        response = client.models.generate_content(
            model="gemini-2.0-flash",
            contents=(
                f'You are an expert at writing prompts for FLUX image generation.\n'
                f'Enhance this image prompt to be more detailed and visually rich.\n'
                f'Original: "{prompt}"\n'
                f'Return ONLY the enhanced prompt in English.'
            ),
        )
        enhanced_prompt = response.candidates[0].content.parts[0].text.strip()
    except Exception:
        enhanced_prompt = prompt

    try:
        img_bytes = fal_create_image(enhanced_prompt, fal_size)
    except Exception as e:
        return render_template("create.html", sizes=SIZES, error=f"Erro ao gerar imagem: {e}")

    file_id = uuid.uuid4().hex
    result_filename = f"{file_id}_created.png"
    result_path = RESULT_FOLDER / result_filename
    result_path.write_bytes(img_bytes)

    return render_template(
        "create_result.html",
        result=f"results/{result_filename}",
        result_filename=result_filename,
        original_prompt=prompt,
        enhanced_prompt=enhanced_prompt,
        size_label=size_label,
    )


@app.route("/create/download/<filename>")
def create_download(filename):
    return send_from_directory(RESULT_FOLDER, filename, as_attachment=True)


if __name__ == "__main__":
    app.run(debug=True, port=5000)
