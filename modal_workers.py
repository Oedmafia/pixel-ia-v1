"""
modal_workers.py — Workers GPU no Modal.com para o PixelAI
===========================================================
Substitui o Fal.ai no treinamento de LoRA.

Custo estimado (A100-40GB ~$2.78/hr on-demand):
  Treino 1000 steps (~15-20 min) → ~$0.70-0.93/run  (vs $2.00 no Fal.ai)
  Treino 1500 steps (~22-28 min) → ~$1.00-1.30/run  (vs $3.00 no Fal.ai)

Pré-requisitos:
  1. pip install modal
  2. python -m modal setup            (abre o browser para autenticar)
  3. Criar token no HuggingFace:
       https://huggingface.co/settings/tokens  (tipo: Read)
  4. Aceitar a licença do FLUX.1-dev:
       https://huggingface.co/black-forest-labs/FLUX.1-dev
  5. Criar segredo no Modal:
       modal secret create huggingface-token HF_TOKEN=hf_xxxxxxxxxxxxx
  6. Deploy:
       modal deploy modal_workers.py
  7. Adicionar ao .env:
       LORA_BACKEND=modal
"""

import io
import modal

# ─── App ──────────────────────────────────────────────────────────────────────
app = modal.App("pixelai")

# ─── Volume: cache do modelo base (~24 GB, baixado uma única vez) ─────────────
model_vol = modal.Volume.from_name("pixelai-models", create_if_missing=True)
MODEL_DIR  = "/model-cache"

# ─── Segredo HuggingFace ──────────────────────────────────────────────────────
hf_secret = modal.Secret.from_name("huggingface-token")

# ─── Imagem Docker: ai-toolkit + CUDA ────────────────────────────────────────
# Construída uma vez e cacheada. Na primeira vez leva ~8 min.
train_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "libgl1", "libglib2.0-0", "libgomp1", "wget")
    .run_commands(
        # PyTorch com CUDA 12.1 (torchaudio exigido pelo ai-toolkit)
        "pip install torch torchvision torchaudio "
        "--index-url https://download.pytorch.org/whl/cu121",
        # ai-toolkit (mesmo motor que o Fal.ai usa para FLUX LoRA)
        "git clone https://github.com/ostris/ai-toolkit /ai-toolkit",
        "pip install -r /ai-toolkit/requirements.txt",
        # bitsandbytes + prodigyopt (otimizador adaptativo) + pyyaml + rembg (remoção de fundo, CPU)
        "pip install bitsandbytes prodigyopt pyyaml rembg onnxruntime",
    )
)


# ─── Função de treinamento ────────────────────────────────────────────────────
@app.function(
    gpu="A100-40GB",    # ~$2.78/hr on-demand; ~15 min de treino ≈ $0.70/run
    image=train_image,
    secrets=[hf_secret],
    timeout=7200,       # 2h máx (mais que suficiente para 1500 steps)
    volumes={MODEL_DIR: model_vol},
)
def train_lora(
    zip_bytes: bytes,  # ZIP com imagens já redimensionadas (vem do lora.py)
    trigger:   str,    # ex: "EDMAFIA"
    steps:     int,    # 1000 / 1200 / 1500
    is_style:  bool,   # True = estilo artístico, False = sujeito/produto
) -> bytes:
    """
    Treina um FLUX LoRA com ai-toolkit.
    Retorna os bytes do arquivo .safetensors resultante.
    """
    import os, zipfile, tempfile, subprocess
    from pathlib import Path
    import yaml

    # Aponta cache para o Volume persistente
    os.environ["HF_HOME"]      = MODEL_DIR
    os.environ["HF_HUB_CACHE"] = MODEL_DIR

    content_or_style = "style" if is_style else "content"

    with tempfile.TemporaryDirectory() as tmp_str:
        tmp     = Path(tmp_str)
        img_dir = tmp / "images"
        out_dir = tmp / "output"
        img_dir.mkdir(parents=True)
        out_dir.mkdir()

        # 1 ─ Extrai imagens do ZIP
        with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
            zf.extractall(img_dir)

        num_images = len(list(img_dir.iterdir()))
        print(f"[pixelai] {num_images} imagens extraídas — trigger: {trigger!r} — steps: {steps}")

        # 2a ─ Remove backgrounds para treinos de sujeito (equivalente ao create_masks do Fal.ai)
        #      Isola o sujeito do fundo → o modelo não aprende ruído de cenário junto com a pessoa
        if not is_style:
            print("[pixelai] Removendo backgrounds com rembg...")
            try:
                from PIL import Image as PILImage
                from rembg import remove as rembg_remove, new_session as rembg_new_session
                _rembg_session = rembg_new_session("u2net", providers=["CPUExecutionProvider"])
                for img_file in sorted(img_dir.iterdir()):
                    if img_file.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
                        continue
                    raw = PILImage.open(img_file).convert("RGBA")
                    fg  = rembg_remove(raw, session=_rembg_session)
                    bg  = PILImage.new("RGBA", fg.size, (255, 255, 255, 255))
                    bg.paste(fg, mask=fg.split()[3])
                    bg.convert("RGB").save(img_file, "JPEG", quality=95)
                print("[pixelai] Backgrounds removidos com sucesso.")
            except Exception as rbg_err:
                print(f"[pixelai] Aviso: rembg falhou ({rbg_err}), continuando sem remover background.")

        # 2b ─ Gera legendas automáticas com Florence2-large
        #      Cada imagem recebe uma descrição detalhada + trigger word → modelo aprende melhor
        print("[pixelai] Gerando legendas com Florence2...")
        try:
            import traceback
            import torch
            from PIL import Image as PILImage
            from transformers import AutoProcessor, AutoModelForCausalLM

            florence_model_id = "microsoft/Florence-2-large"  # large: captions muito mais ricos que base

            # PATCH: o erro '_supports_sdpa' ocorre na linha exata:
            #   modeling_utils.py → _sdpa_can_dispatch() → if not self._supports_sdpa:
            # Florence2 (trust_remote_code) não define esse atributo, então nn.Module.__getattr__
            # lança AttributeError antes de qualquer fallback.
            # Solução: patchear _sdpa_can_dispatch diretamente — o método mais profundo da cadeia —
            # para retornar imediatamente se a classe não definir '_supports_sdpa'.
            # Isso garante que nenhum caminho dentro de _check_and_adjust_attn_implementation
            # consiga chegar ao acesso `self._supports_sdpa` sem o atributo existir.
            from transformers.modeling_utils import PreTrainedModel as _PTM
            _orig_sdpa = _PTM._sdpa_can_dispatch
            def _safe_sdpa(self, *args, **kwargs):
                if not hasattr(self, "_supports_sdpa"):
                    return  # modelo sem _supports_sdpa → skip, usa atenção padrão (eager)
                return _orig_sdpa(self, *args, **kwargs)
            _PTM._sdpa_can_dispatch = _safe_sdpa

            fl_processor = AutoProcessor.from_pretrained(
                florence_model_id, trust_remote_code=True, cache_dir=MODEL_DIR
            )

            # Patch do arquivo remoto do Florence2 (bug de compatibilidade):
            # prepare_inputs_for_generation faz past_key_values[0][0].shape[2] sem checar None.
            # O transformers moderno usa DynamicCache onde past_key_values[0][0] pode ser None
            # mesmo quando past_key_values em si não é None → precisa checar os 3 níveis.
            # Idempotente (skip se já tem o fix completo). Invalida sys.modules após patch
            # para forçar reload do arquivo corrigido.
            # Patch do arquivo remoto do Florence2 (bug de compatibilidade com transformers moderno):
            # Florence2 usa past_key_values[0][0].shape[2] — API de tuple-of-tuples do transformers antigo.
            # Transformers moderno usa EncoderDecoderCache: past_key_values é um objeto Cache,
            # não uma tuple. Acessar [0][0] nesse objeto retorna None no primeiro step → crash.
            # Fix correto (confirmado pela comunidade): usar get_seq_length() para objetos Cache.
            import sys as _sys
            from pathlib import Path as _P
            # Pares (ruim, bom) — preserva o nome da variável original em cada caso.
            # Ordenados do mais longo ao mais curto para evitar substituição de substring parcial.
            _REPLACEMENTS = [
                (
                    "past_length = past_key_values[0][0].shape[2] if (past_key_values is not None and past_key_values[0] is not None and past_key_values[0][0] is not None) else 0",
                    "past_length = (past_key_values.get_seq_length() if hasattr(past_key_values, 'get_seq_length') else past_key_values[0][0].shape[2]) if past_key_values is not None else 0",
                ),
                (
                    "past_length = past_key_values[0][0].shape[2] if past_key_values is not None else 0",
                    "past_length = (past_key_values.get_seq_length() if hasattr(past_key_values, 'get_seq_length') else past_key_values[0][0].shape[2]) if past_key_values is not None else 0",
                ),
                (
                    "past_length = past_key_values[0][0].shape[2]",
                    "past_length = (past_key_values.get_seq_length() if hasattr(past_key_values, 'get_seq_length') else past_key_values[0][0].shape[2]) if past_key_values is not None else 0",
                ),
                (
                    "past_key_values_length = past_key_values[0][0].shape[2] if past_key_values is not None else 0",
                    "past_key_values_length = (past_key_values.get_seq_length() if hasattr(past_key_values, 'get_seq_length') else past_key_values[0][0].shape[2]) if past_key_values is not None else 0",
                ),
            ]
            for _fp in _P(MODEL_DIR).rglob("modeling_florence2.py"):
                _src = _fp.read_text()
                _new = _src
                for _bad, _good in _REPLACEMENTS:
                    _new = _new.replace(_bad, _good)
                if _new != _src:
                    _fp.write_text(_new)
                    print(f"[pixelai] Patched {_fp.name}: EncoderDecoderCache fix via get_seq_length()")
            # invalida módulos Florence2 do sys.modules → força reload do arquivo patcheado
            for _k in [k for k in list(_sys.modules) if 'florence' in k.lower() or 'Florence' in k]:
                del _sys.modules[_k]

            fl_model = AutoModelForCausalLM.from_pretrained(
                florence_model_id, trust_remote_code=True,
                dtype=torch.float16, cache_dir=MODEL_DIR
            ).to("cuda")

            for img_file in sorted(img_dir.iterdir()):
                if img_file.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
                    continue
                txt_file = img_file.with_suffix(".txt")
                if txt_file.exists():
                    continue
                pil_img = PILImage.open(img_file).convert("RGB")
                # move para CUDA sem alterar dtype — só pixel_values vira float16
                inputs = fl_processor(
                    text="<MORE_DETAILED_CAPTION>", images=pil_img, return_tensors="pt"
                ).to("cuda")
                inputs["pixel_values"] = inputs["pixel_values"].to(torch.float16)
                out_ids = fl_model.generate(
                    input_ids=inputs["input_ids"],
                    pixel_values=inputs["pixel_values"],
                    max_new_tokens=256,  # large gera descrições mais longas
                    num_beams=1,   # greedy — evita bug do beam search no Florence2 remoto
                    use_cache=False,  # desativa KV-cache — Florence2 usa API antiga (tuple), transformers moderno usa EncoderDecoderCache → NoneType crash
                )
                caption = fl_processor.batch_decode(out_ids, skip_special_tokens=False)[0]
                caption = fl_processor.post_process_generation(
                    caption, task="<MORE_DETAILED_CAPTION>",
                    image_size=(pil_img.width, pil_img.height)
                )["<MORE_DETAILED_CAPTION>"]
                txt_file.write_text(f"{trigger}, {caption.strip()}")

            del fl_model, fl_processor
            torch.cuda.empty_cache()
            print("[pixelai] Legendas Florence2 geradas com sucesso.")
        except Exception as cap_err:
            # traceback completo para diagnóstico nos logs do Modal
            traceback.print_exc()
            print(f"[pixelai] Aviso: captioning falhou ({cap_err}), usando só trigger word.")

        # 3 ─ Config do ai-toolkit
        config = {
            "job": "extension",
            "config": {
                "name": "pixelai_lora",
                "process": [{
                    "type": "sd_trainer",
                    "training_folder": str(out_dir),
                    "device": "cuda:0",
                    "trigger_word": trigger,
                    "network": {
                        "type": "lora",
                        "linear": 32,       # rank 32: captura mais detalhe (era 16)
                        "linear_alpha": 16, # alpha/rank = 0.5 → escala conservadora, evita overfitting
                    },
                    "save": {
                        "dtype": "float16",
                        "save_every": steps,
                        "max_step_saves_to_keep": 1,
                    },
                    "datasets": [{
                        "folder_path": str(img_dir),
                        "caption_ext": "txt",
                        "caption_dropout_rate": 0.1,  # 10%: força o modelo a depender mais do trigger word
                        "shuffle_tokens": False,
                        "cache_latents_to_disk": True,
                        "resolution": [512, 768, 1024],
                    }],
                    "train": {
                        "batch_size": 1,
                        "steps": steps,
                        "gradient_accumulation_steps": 1,
                        "train_unet": True,
                        "train_text_encoder": True,  # treina T5/CLIP → modelo aprende o conceito textual do trigger
                        "content_or_style": content_or_style,
                        "gradient_checkpointing": True,
                        "noise_scheduler": "flowmatch",
                        # Prodigy: adapta o lr automaticamente → resultados mais consistentes
                        "optimizer": "prodigy",
                        "lr": 1.0,
                        "optimizer_params": {
                            "d_coef": 1,  # LR mais conservador → menos overfitting (era 2)
                            "use_bias_correction": True,
                            "safeguard_warmup": True,
                        },
                        "lr_scheduler": "cosine_with_restarts",
                        "ema_config": {"use_ema": True, "ema_decay": 0.99},
                        "dtype": "bf16",
                    },
                    "model": {
                        "name_or_path": "black-forest-labs/FLUX.1-dev",
                        "is_flux": True,
                        "quantize": False,  # A100-40GB tem VRAM suficiente; pico real ~20GB (medido)
                    },
                    "sample": {
                        "sampler": "flowmatch",
                        "sample_every": steps + 99999,
                        "width": 1024,
                        "height": 1024,
                        "prompts": [],
                        "seed": 42,
                    },
                }],
            },
        }

        cfg_path = tmp / "config.yaml"
        cfg_path.write_text(yaml.dump(config, default_flow_style=False))

        # 3 ─ Executa treino
        print("[pixelai] Iniciando ai-toolkit...")
        proc = subprocess.run(
            ["python", "/ai-toolkit/run.py", str(cfg_path)],
            capture_output=True,
            text=True,
            cwd="/ai-toolkit",
        )

        if proc.returncode != 0:
            raise RuntimeError(
                f"ai-toolkit falhou (exit {proc.returncode}):\n"
                f"STDERR:\n{proc.stderr[-3000:]}\n"
                f"STDOUT:\n{proc.stdout[-500:]}"
            )

        # 4 ─ Localiza o .safetensors mais recente
        st_files = sorted(
            out_dir.rglob("*.safetensors"),
            key=lambda p: p.stat().st_mtime,
        )
        if not st_files:
            raise RuntimeError(
                f"Nenhum .safetensors produzido.\n"
                f"Stdout:\n{proc.stdout[-2000:]}"
            )

        lora_bytes = st_files[-1].read_bytes()
        print(f"[pixelai] LoRA treinado: {st_files[-1].name} ({len(lora_bytes) // 1024} KB)")
        return lora_bytes


# ─── Ponto de entrada para teste/deploy ───────────────────────────────────────
@app.local_entrypoint()
def smoke_test():
    """
    Verifica que o worker carrega corretamente (sem GPU).
    Execute: modal run modal_workers.py
    """
    print("✓ modal_workers.py carregado com sucesso.")
    print("  Para deployar: modal deploy modal_workers.py")
    print("  Para treinar, certifique-se que LORA_BACKEND=modal no .env")
