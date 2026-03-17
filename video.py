"""
video.py — Blueprint de animação de imagens com Kling v2 (fal-ai)

Rotas:
  GET  /video               → form upload (aceita ?source=path para vir do LoRA)
  POST /video/animate       → submete job async ao Kling
  GET  /video/status        → consulta status (manual refresh)
  GET  /video/download/<fn> → baixa o MP4
  GET  /video/reset         → limpa sessão e volta ao início
"""

import io
import os
import time
import uuid
import urllib.request
from pathlib import Path

from flask import (
    Blueprint, render_template, request,
    redirect, url_for, session, send_from_directory,
)

video_bp = Blueprint("video", __name__)

VIDEO_FOLDER = Path("static/videos")
VIDEO_FOLDER.mkdir(parents=True, exist_ok=True)

DURATIONS = [
    ("5",  "5 segundos"),
    ("10", "10 segundos"),
]

ASPECT_RATIOS = [
    ("16:9", "Paisagem · 16:9"),
    ("9:16", "Retrato · 9:16"),
    ("1:1",  "Quadrado · 1:1"),
]

_VALID_DURATIONS = {d for d, _ in DURATIONS}
_VALID_RATIOS    = {r for r, _ in ASPECT_RATIOS}


def _fal_setup():
    key = os.environ.get("FAL_KEY", "")
    if not key or key == "your_fal_key_here":
        raise ValueError("Configure FAL_KEY no arquivo .env")
    os.environ["FAL_KEY"] = key


def _fmt_elapsed(seconds: int) -> str:
    if seconds < 60:
        return f"{seconds}s"
    m, s = divmod(seconds, 60)
    return f"{m}m {s:02d}s"


# ─── GET /video ───────────────────────────────────────────────────────────────

@video_bp.route("/video")
def video_index():
    vs = session.get("video")
    # Se há job em andamento, vai direto ao status
    if vs and vs.get("request_id") and vs.get("status") not in ("COMPLETED", "FAILED"):
        return redirect(url_for("video.video_status"))

    # ?source=lora/xxx_lora.png  →  vem da página de resultado do LoRA
    source = request.args.get("source", "").strip()

    return render_template(
        "video_animate.html",
        source=source,
        durations=DURATIONS,
        aspect_ratios=ASPECT_RATIOS,
        error=None,
    )


# ─── POST /video/animate ──────────────────────────────────────────────────────

@video_bp.route("/video/animate", methods=["POST"])
def video_animate():
    import fal_client
    _fal_setup()

    prompt       = request.form.get("prompt", "").strip()
    duration     = request.form.get("duration", "5")
    aspect_ratio = request.form.get("aspect_ratio", "16:9")
    source       = request.form.get("source", "").strip()
    uploaded     = request.files.get("image")

    def _err(msg):
        return render_template(
            "video_animate.html",
            source=source,
            durations=DURATIONS,
            aspect_ratios=ASPECT_RATIOS,
            error=msg,
        )

    if not prompt:
        return _err("Descreva o movimento desejado.")
    if duration not in _VALID_DURATIONS:
        duration = "5"
    if aspect_ratio not in _VALID_RATIOS:
        aspect_ratio = "16:9"

    # Resolve a imagem: upload do formulário ou path local vindo do LoRA
    if uploaded and uploaded.filename:
        img_bytes    = uploaded.read()
        content_type = uploaded.mimetype or "image/jpeg"
    elif source:
        local_path = Path("static") / source
        if not local_path.exists():
            return _err("Imagem de origem não encontrada.")
        img_bytes    = local_path.read_bytes()
        content_type = "image/png"
    else:
        return _err("Selecione ou forneça uma imagem para animar.")

    # Upload da imagem para o storage do Fal.ai
    try:
        image_url = fal_client.upload(img_bytes, content_type=content_type)
    except Exception as e:
        return _err(f"Erro ao enviar imagem: {e}")

    # Submete o job de forma assíncrona
    try:
        handler = fal_client.submit(
            "fal-ai/kling-video/v2/master/image-to-video",
            arguments={
                "image_url":    image_url,
                "prompt":       prompt,
                "duration":     duration,
                "aspect_ratio": aspect_ratio,
            },
        )
    except Exception as e:
        return _err(f"Erro ao iniciar animação: {e}")

    session["video"] = {
        "request_id":   handler.request_id,
        "image_path":   source,       # path relativo em static/ (pode ser vazio)
        "prompt":       prompt,
        "duration":     duration,
        "aspect_ratio": aspect_ratio,
        "status":       "IN_QUEUE",
        "status_label": "Na fila",
        "video_url":    None,
        "video_filename": None,
        "error":        None,
        "started_at":   time.time(),
    }

    return redirect(url_for("video.video_status"))


# ─── GET /video/status ────────────────────────────────────────────────────────

@video_bp.route("/video/status")
def video_status():
    import fal_client
    _fal_setup()

    vs = session.get("video")
    if not vs or not vs.get("request_id"):
        return redirect(url_for("video.video_index"))

    elapsed = int(time.time() - vs["started_at"])

    # Terminal → apenas renderiza
    if vs["status"] in ("COMPLETED", "FAILED"):
        return render_template("video_status.html", vs=vs, elapsed=_fmt_elapsed(elapsed))

    # Consulta Fal.ai
    try:
        status = fal_client.status(
            "fal-ai/kling-video/v2/master/image-to-video",
            vs["request_id"],
            with_logs=False,
        )
    except Exception as e:
        vs["status"]       = "FAILED"
        vs["status_label"] = "Falhou"
        vs["error"]        = str(e)
        session.modified   = True
        return render_template("video_status.html", vs=vs, elapsed=_fmt_elapsed(elapsed))

    class_name = type(status).__name__

    if class_name == "Completed":
        try:
            result    = fal_client.result(
                "fal-ai/kling-video/v2/master/image-to-video",
                vs["request_id"],
            )
            video_url = result["video"]["url"]

            # Baixa e salva localmente para servir via Flask
            file_id        = uuid.uuid4().hex
            video_filename = f"{file_id}_kling.mp4"
            video_bytes    = urllib.request.urlopen(video_url).read()
            (VIDEO_FOLDER / video_filename).write_bytes(video_bytes)

            vs["video_url"]      = video_url
            vs["video_filename"] = video_filename
            vs["status"]         = "COMPLETED"
            vs["status_label"]   = "Concluído"
        except Exception as e:
            vs["status"]       = "FAILED"
            vs["status_label"] = "Falhou"
            vs["error"]        = str(e)

    elif class_name == "InProgress":
        vs["status"]       = "IN_PROGRESS"
        vs["status_label"] = "Gerando vídeo"
    else:
        vs["status"]       = "IN_QUEUE"
        vs["status_label"] = "Na fila"

    session.modified = True
    return render_template("video_status.html", vs=vs, elapsed=_fmt_elapsed(elapsed))


# ─── GET /video/download/<filename> ──────────────────────────────────────────

@video_bp.route("/video/download/<filename>")
def video_download(filename):
    return send_from_directory(VIDEO_FOLDER, filename, as_attachment=True)


# ─── GET /video/reset ────────────────────────────────────────────────────────

@video_bp.route("/video/reset")
def video_reset():
    session.pop("video", None)
    return redirect(url_for("video.video_index"))
