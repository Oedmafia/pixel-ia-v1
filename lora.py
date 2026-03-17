"""
lora.py — Blueprint de treinamento e geração com LoRA

Backends suportados (env var LORA_BACKEND):
  "fal"   (padrão) → Fal.ai   — $2.00/treino, sem setup extra
  "modal"          → Modal.com — ~$0.15/treino, requer modal deploy

Rotas:
  GET  /lora                    → upload form (ou redireciona para status)
  POST /lora/train              → inicia treinamento async
  GET  /lora/status             → consulta status (manual refresh)
  GET  /lora/use                → formulário de geração
  POST /lora/generate           → gera imagem com LoRA treinado
  GET  /lora/download/<fn>      → baixa resultado
  GET  /lora/reset              → limpa sessão e volta ao início
  GET  /lora/load/<filename>    → carrega .safetensors salvo na sessão (sem re-treinar)
"""

import io
import os
import time
import uuid
import zipfile
import urllib.request
from pathlib import Path

from PIL import Image as PILImage
from flask import (
    Blueprint, render_template, request,
    redirect, url_for, session, send_from_directory,
)

lora_bp = Blueprint("lora", __name__)

LORA_FOLDER = Path("static/lora")
LORA_FOLDER.mkdir(parents=True, exist_ok=True)

# "fal" (padrão) ou "modal" — controlado pela env var LORA_BACKEND no .env
LORA_BACKEND = os.environ.get("LORA_BACKEND", "fal").lower()

# (label_humano, is_style, steps)
LORA_TYPES = {
    "subject": ("Pessoa / Rosto",   False, 1000),
    "product": ("Produto / Objeto", False, 1200),
    "style":   ("Estilo / Arte",    True,  1500),
}

LORA_TYPE_DESC = {
    "subject": "Rosto, corpo ou personagem específico",
    "product": "Produto, objeto ou animal",
    "style":   "Estilo artístico, pintura ou estética",
}

LORA_SIZES = {
    "square":    ("square_hd",      "Quadrado (1:1)"),
    "landscape": ("landscape_16_9", "Paisagem (16:9)"),
    "portrait":  ("portrait_16_9",  "Retrato (9:16)"),
    "photo":     ("landscape_4_3",  "Foto (4:3)"),
}

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp"}

# Dimensão máxima de cada lado antes do treino (redimensiona automaticamente)
MAX_TRAINING_PX = 1024


def _resize_image(raw: bytes) -> bytes:
    """
    Abre a imagem, redimensiona para MAX_TRAINING_PX no lado maior (se necessário)
    e retorna bytes JPEG.  Converte RGBA/P → RGB automaticamente.
    Fallback: devolve os bytes originais se PIL não conseguir abrir.
    """
    try:
        img = PILImage.open(io.BytesIO(raw))
        if img.mode in ("RGBA", "LA", "P"):
            bg = PILImage.new("RGB", img.size, (255, 255, 255))
            if img.mode == "P":
                img = img.convert("RGBA")
            bg.paste(img, mask=img.split()[-1] if img.mode in ("RGBA", "LA") else None)
            img = bg
        elif img.mode != "RGB":
            img = img.convert("RGB")

        w, h = img.size
        if max(w, h) > MAX_TRAINING_PX:
            scale = MAX_TRAINING_PX / max(w, h)
            img = img.resize((int(w * scale), int(h * scale)), PILImage.LANCZOS)

        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=92, optimize=True)
        return buf.getvalue()
    except Exception:
        return raw


def _fal_setup():
    """Garante que FAL_KEY está disponível no ambiente."""
    key = os.environ.get("FAL_KEY", "")
    if not key or key == "your_fal_key_here":
        raise ValueError("Configure FAL_KEY no arquivo .env")
    os.environ["FAL_KEY"] = key


def _fmt_elapsed(seconds: int) -> str:
    """Formata segundos como '2m 34s' ou '58s'."""
    if seconds < 60:
        return f"{seconds}s"
    m, s = divmod(seconds, 60)
    return f"{m}m {s:02d}s"


# ─── GET /lora ────────────────────────────────────────────────────────────────

@lora_bp.route("/lora")
def lora_index():
    ls = session.get("lora")
    # Redireciona para status se houver job em andamento (fal ou modal)
    if ls and (ls.get("request_id") or ls.get("modal_call_id")):
        return redirect(url_for("lora.lora_status"))
    return render_template(
        "lora_upload.html",
        lora_types=LORA_TYPES,
        lora_type_desc=LORA_TYPE_DESC,
        error=None,
    )


# ─── POST /lora/train ─────────────────────────────────────────────────────────

@lora_bp.route("/lora/train", methods=["POST"])
def lora_train():
    files      = request.files.getlist("images")
    trigger    = request.form.get("trigger", "").strip().upper()
    lora_type  = request.form.get("lora_type", "subject")

    def _err(msg):
        return render_template(
            "lora_upload.html",
            lora_types=LORA_TYPES,
            lora_type_desc=LORA_TYPE_DESC,
            error=msg,
        )

    # Validações
    valid_files = [
        f for f in files
        if f and f.filename and
        "." in f.filename and
        f.filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS
    ]
    if len(valid_files) < 5:
        return _err("Envie pelo menos 5 imagens (PNG, JPG ou WEBP).")
    if len(valid_files) > 50:
        return _err("Máximo de 50 imagens por treinamento.")
    if not trigger:
        return _err("Defina uma palavra-gatilho (trigger word).")
    if len(trigger) < 2 or len(trigger) > 12:
        return _err("A trigger word deve ter entre 2 e 12 caracteres.")
    if lora_type not in LORA_TYPES:
        lora_type = "subject"

    type_label, is_style, steps = LORA_TYPES[lora_type]

    # Compacta imagens em ZIP (com resize automático)
    zip_buf = io.BytesIO()
    with zipfile.ZipFile(zip_buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for i, f in enumerate(valid_files):
            raw     = f.read()
            resized = _resize_image(raw)
            ext     = "jpg" if resized != raw else (f.filename.rsplit(".", 1)[-1].lower() or "jpg")
            zf.writestr(f"image_{i:03d}.{ext}", resized)
    zip_data = zip_buf.getvalue()

    # ── Backend: Modal ────────────────────────────────────────────────────────
    if LORA_BACKEND == "modal":
        try:
            import modal as _modal
            # Busca a função pelo nome no app deployado (correto para chamar de fora do Modal)
            fn   = _modal.Function.from_name("pixelai", "train_lora")
            call = fn.spawn(zip_data, trigger, steps, is_style)
        except Exception as e:
            return _err(f"Erro ao iniciar treinamento no Modal: {e}")

        session["lora"] = {
            "backend":        "modal",
            "modal_call_id":  call.object_id,
            "request_id":     None,          # não usado no Modal
            "trigger":        trigger,
            "lora_type":      lora_type,
            "type_label":     type_label,
            "steps":          steps,
            "image_count":    len(valid_files),
            "status":         "IN_QUEUE",
            "status_label":   "Na fila",
            "lora_url":       None,
            "lora_path":      None,          # path local do .safetensors (preenchido ao concluir)
            "error":          None,
            "started_at":     time.time(),
        }
        return redirect(url_for("lora.lora_status"))

    # ── Backend: Fal.ai (padrão) ──────────────────────────────────────────────
    import fal_client
    _fal_setup()

    try:
        zip_url = fal_client.upload(zip_data, content_type="application/zip")
    except Exception as e:
        return _err(f"Erro ao enviar imagens: {e}")

    try:
        handler = fal_client.submit(
            "fal-ai/flux-lora-fast-training",
            arguments={
                "images_data_url": zip_url,
                "trigger_word":    trigger,
                "steps":           steps,
                "is_style":        is_style,
                "create_masks":    not is_style,
            },
        )
    except Exception as e:
        return _err(f"Erro ao iniciar treinamento: {e}")

    session["lora"] = {
        "backend":       "fal",
        "modal_call_id": None,
        "request_id":    handler.request_id,
        "trigger":       trigger,
        "lora_type":     lora_type,
        "type_label":    type_label,
        "steps":         steps,
        "image_count":   len(valid_files),
        "status":        "IN_QUEUE",
        "status_label":  "Na fila",
        "lora_url":      None,
        "lora_path":     None,
        "error":         None,
        "started_at":    time.time(),
    }
    return redirect(url_for("lora.lora_status"))


# ─── GET /lora/status ─────────────────────────────────────────────────────────

@lora_bp.route("/lora/status")
def lora_status():
    ls = session.get("lora")
    if not ls or (not ls.get("request_id") and not ls.get("modal_call_id")):
        return redirect(url_for("lora.lora_index"))

    elapsed = int(time.time() - ls["started_at"])

    # Terminal → só renderiza
    if ls["status"] in ("COMPLETED", "FAILED"):
        return render_template("lora_status.html", ls=ls, elapsed=_fmt_elapsed(elapsed))

    # ── Status: Modal ─────────────────────────────────────────────────────────
    if ls.get("backend") == "modal":
        try:
            import modal as _modal
            fc          = _modal.FunctionCall.from_id(ls["modal_call_id"])
            lora_bytes  = fc.get(timeout=0)   # não bloqueia; levanta TimeoutError se ainda rodando

            # COMPLETED — salva .safetensors localmente
            file_id   = uuid.uuid4().hex
            st_name   = f"{ls['trigger'].lower()}_{file_id}.safetensors"
            (LORA_FOLDER / st_name).write_bytes(lora_bytes)

            ls["lora_path"]    = f"lora/{st_name}"
            ls["lora_url"]     = f"lora/{st_name}"  # alias local
            ls["status"]       = "COMPLETED"
            ls["status_label"] = "Concluído"

        except Exception as exc:
            exc_type = type(exc).__name__
            if "TimeoutError" in exc_type or "Timeout" in exc_type:
                # Job ainda rodando — usa tempo decorrido para distinguir fila vs treino
                if elapsed < 90:
                    ls["status"]       = "IN_QUEUE"
                    ls["status_label"] = "Na fila"
                else:
                    ls["status"]       = "IN_PROGRESS"
                    ls["status_label"] = "Treinando"
            else:
                ls["status"]       = "FAILED"
                ls["status_label"] = "Falhou"
                ls["error"]        = str(exc)

        session.modified = True
        return render_template("lora_status.html", ls=ls, elapsed=_fmt_elapsed(elapsed))

    # ── Status: Fal.ai ────────────────────────────────────────────────────────
    import fal_client
    _fal_setup()

    try:
        status = fal_client.status(
            "fal-ai/flux-lora-fast-training",
            ls["request_id"],
            with_logs=False,
        )
    except Exception as e:
        ls["status"]       = "FAILED"
        ls["status_label"] = "Falhou"
        ls["error"]        = str(e)
        session.modified   = True
        return render_template("lora_status.html", ls=ls, elapsed=_fmt_elapsed(elapsed))

    class_name = type(status).__name__

    if class_name == "Completed":
        try:
            result             = fal_client.result("fal-ai/flux-lora-fast-training", ls["request_id"])
            ls["lora_url"]     = result["diffusers_lora_file"]["url"]
            ls["status"]       = "COMPLETED"
            ls["status_label"] = "Concluído"
        except Exception as e:
            ls["status"]       = "FAILED"
            ls["status_label"] = "Falhou"
            ls["error"]        = str(e)
    elif class_name == "InProgress":
        ls["status"]       = "IN_PROGRESS"
        ls["status_label"] = "Treinando"
    else:
        ls["status"]       = "IN_QUEUE"
        ls["status_label"] = "Na fila"

    session.modified = True
    return render_template("lora_status.html", ls=ls, elapsed=_fmt_elapsed(elapsed))


# ─── GET /lora/use ────────────────────────────────────────────────────────────

@lora_bp.route("/lora/use")
def lora_use():
    ls = session.get("lora")
    # Aceita lora_url (fal) ou lora_path (modal) como indicador de conclusão
    if not ls or ls.get("status") != "COMPLETED" or not (ls.get("lora_url") or ls.get("lora_path")):
        return redirect(url_for("lora.lora_status"))
    return render_template(
        "lora_generate.html",
        ls=ls,
        sizes=LORA_SIZES,
        error=None,
    )


# ─── POST /lora/generate ──────────────────────────────────────────────────────

@lora_bp.route("/lora/generate", methods=["POST"])
def lora_generate():
    import fal_client
    _fal_setup()

    ls = session.get("lora")
    if not ls or ls.get("status") != "COMPLETED" or not (ls.get("lora_url") or ls.get("lora_path")):
        return redirect(url_for("lora.lora_status"))

    prompt   = request.form.get("prompt", "").strip()
    size_key = request.form.get("size", "square")
    try:
        scale = float(request.form.get("scale", "0.9"))
        scale = round(max(0.5, min(1.0, scale)), 2)
    except ValueError:
        scale = 0.9

    def _err(msg):
        return render_template("lora_generate.html", ls=ls, sizes=LORA_SIZES, error=msg)

    if not prompt:
        return _err("Escreva um prompt para gerar a imagem.")

    fal_size, _ = LORA_SIZES.get(size_key, LORA_SIZES["square"])

    # Injeta trigger word se ausente
    if ls["trigger"].lower() not in prompt.lower():
        prompt = f"{ls['trigger']} {prompt}"

    # Resolve a URL do LoRA:
    #   - Fal backend  → ls["lora_url"] já é uma URL CDN
    #   - Modal backend → ls["lora_path"] é um arquivo local; faz upload pontual para o fal CDN
    lora_url = ls.get("lora_url")

    if ls.get("backend") == "modal" and ls.get("lora_path"):
        local_path = Path("static") / ls["lora_path"]
        if not local_path.exists():
            return _err(f"Arquivo LoRA não encontrado em: {local_path}. Faça um novo treinamento.")
        if local_path.stat().st_size == 0:
            return _err("Arquivo LoRA está vazio. Faça um novo treinamento.")
        try:
            # upload_file() envia o arquivo do disco diretamente (mais confiável que upload() com bytes)
            lora_url = fal_client.upload_file(str(local_path))
        except Exception as e:
            return _err(f"Erro ao enviar LoRA para geração: {e}")

    if not lora_url:
        return _err("URL do LoRA não disponível. Refaça o treinamento.")

    try:
        result = fal_client.subscribe(
            "fal-ai/flux-lora",
            arguments={
                "prompt":               prompt,
                "loras":                [{"path": lora_url, "scale": scale}],
                "image_size":           fal_size,
                "num_inference_steps":  28,
                "guidance_scale":       3.5,
                "num_images":           1,
                "enable_safety_checker": True,
            },
            with_logs=False,
        )
    except Exception as e:
        return _err(f"Erro ao gerar imagem: {e}")

    image_url       = result["images"][0]["url"]
    img_bytes       = urllib.request.urlopen(image_url).read()
    file_id         = uuid.uuid4().hex
    result_filename = f"{file_id}_lora.png"
    (LORA_FOLDER / result_filename).write_bytes(img_bytes)

    return render_template(
        "lora_result.html",
        ls=ls,
        result=f"lora/{result_filename}",
        result_filename=result_filename,
        prompt_used=prompt,
    )


# ─── GET /lora/download/<filename> ────────────────────────────────────────────

@lora_bp.route("/lora/download/<filename>")
def lora_download(filename):
    return send_from_directory(LORA_FOLDER, filename, as_attachment=True)


# ─── GET /lora/reset ──────────────────────────────────────────────────────────

@lora_bp.route("/lora/reset")
def lora_reset():
    session.pop("lora", None)
    return redirect(url_for("lora.lora_index"))


# ─── GET /lora/load/<filename> ────────────────────────────────────────────────
# Carrega um .safetensors já salvo em static/lora/ direto na sessão,
# sem precisar re-treinar. Útil para re-usar LoRAs de sessões anteriores.

@lora_bp.route("/lora/load/<filename>")
def lora_load(filename: str):
    # Segurança: só aceita .safetensors e sem path traversal
    if not filename.endswith(".safetensors") or "/" in filename or "\\" in filename:
        return redirect(url_for("lora.lora_index"))

    target = LORA_FOLDER / filename
    if not target.exists() or target.stat().st_size == 0:
        return redirect(url_for("lora.lora_index"))

    # Extrai trigger word do nome do arquivo (padrão: "<trigger>_<uuid>.safetensors")
    stem = filename.replace(".safetensors", "")
    parts = stem.rsplit("_", 1)
    trigger = parts[0].upper() if len(parts) == 2 else stem.upper()

    session["lora"] = {
        "backend":        "modal",
        "modal_call_id":  None,
        "request_id":     None,
        "trigger":        trigger,
        "lora_type":      "subject",
        "type_label":     "LoRA carregado",
        "steps":          1000,
        "image_count":    0,
        "status":         "COMPLETED",
        "status_label":   "Carregado do disco",
        "lora_url":       f"lora/{filename}",
        "lora_path":      f"lora/{filename}",
        "error":          None,
        "started_at":     time.time(),
    }
    return redirect(url_for("lora.lora_use"))
