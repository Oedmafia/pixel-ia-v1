# PixelAI — Edição de Imagens com IA

Suite completa de ferramentas de edição de imagens powered by **FLUX**, **Gemini** e **rembg**. Interface web local com Flask.

## Funcionalidades

| # | Ferramenta | Descrição | Motor |
|---|-----------|-----------|-------|
| 01 | **Remove BG** | Remove fundo de qualquer imagem localmente, sem custo por uso | rembg (local) |
| 02 | **Trocar Fundo** | Substitui o fundo por uma cena gerada por IA a partir de texto | Gemini + FLUX Schnell |
| 03 | **Editor IA** | Edita imagens com linguagem natural, com refinamento iterativo | Gemini + FLUX dev img2img |
| 04 | **Criar Imagem** | Gera imagens do zero a partir de um prompt de texto | Gemini + FLUX 2 Klein |
| 05 | **Treinar LoRA** | Treina modelo personalizado com suas fotos (rosto, objeto ou estilo) | Fal.ai ou Modal |
| 06 | **Animar Imagem** | Transforma qualquer foto em vídeo descrevendo o movimento | Kling v2 |

## Stack

- **Backend:** Python / Flask
- **Remoção de fundo:** [rembg](https://github.com/danielgatis/rembg) (processamento 100% local)
- **Geração de imagens:** [Fal.ai](https://fal.ai) (FLUX Schnell, FLUX dev, FLUX 2 Klein, FLUX LoRA)
- **Análise e prompts:** [Google Gemini](https://ai.google.dev/) (gemini-2.0-flash — tier gratuito)
- **Treinamento LoRA:** Fal.ai ($2/treino) ou [Modal](https://modal.com) (~$0.70/treino com A100)
- **Geração de vídeo:** [Kling v2](https://fal.ai) via Fal.ai
- **Frontend:** HTML/CSS com templates Jinja2

## Pré-requisitos

- Python 3.10+
- Chave de API do [Google Gemini](https://aistudio.google.com/apikey) (gratuita)
- Chave de API do [Fal.ai](https://fal.ai/dashboard/keys)

## Instalação

```bash
# Clone o repositório
git clone https://github.com/SEU_USUARIO/pixelai.git
cd pixelai

# Crie e ative o ambiente virtual
python -m venv venv
source venv/bin/activate  # Linux/Mac
venv\Scripts\activate     # Windows

# Instale as dependências
pip install -r requirements.txt

# Configure as variáveis de ambiente
cp .env.exemple .env
# Edite o .env com suas chaves de API
```

## Configuração

Edite o arquivo `.env`:

```env
GEMINI_API_KEY=sua_chave_gemini
FAL_KEY=sua_chave_fal
SECRET_KEY=uma_string_aleatoria_segura

# Backend de treinamento LoRA: "fal" (padrão) ou "modal" (~10x mais barato)
LORA_BACKEND=fal
```

## Uso

```bash
python app.py
```

Acesse `http://localhost:5000` no navegador.

## Treinamento LoRA com Modal (opcional)

O Modal usa GPUs A100 na nuvem para treinar LoRAs com custo **~10x menor** que o Fal.ai ($0.70 vs $2.00 por treino).

### Passo a passo

**1. Instalar o Modal:**
```bash
pip install modal
```

**2. Autenticar** (abre o browser para login):
```bash
python -m modal setup
```

**3. Criar token no HuggingFace:**
- Acesse https://huggingface.co/settings/tokens e crie um token do tipo **Read**
- Aceite a licença do modelo FLUX.1-dev em https://huggingface.co/black-forest-labs/FLUX.1-dev

**4. Registrar o token como secret no Modal:**
```bash
modal secret create huggingface-token HF_TOKEN=hf_SEU_TOKEN_AQUI
```

**5. Deploy do worker GPU:**
```bash
modal deploy modal_workers.py
```

**6. Ativar no `.env`:**
```env
LORA_BACKEND=modal
```

### Custos estimados (A100-40GB)

| Tipo | Steps | Tempo | Custo Modal | Custo Fal.ai |
|------|-------|-------|-------------|--------------|
| Pessoa/Rosto | 1000 | ~15-20 min | ~$0.70-0.93 | $2.00 |
| Produto/Objeto | 1200 | ~18-24 min | ~$0.85-1.10 | $2.50 |
| Estilo/Arte | 1500 | ~22-28 min | ~$1.00-1.30 | $3.00 |

> O primeiro deploy demora ~8 min para buildar a imagem Docker. Deployments seguintes são instantâneos.

## Estrutura do Projeto

```
├── app.py              # App principal Flask (remove BG, trocar fundo, editor, criar imagem)
├── lora.py             # Blueprint de treinamento e geração com LoRA
├── video.py            # Blueprint de animação com Kling v2
├── modal_workers.py    # Worker GPU no Modal.com (LoRA training alternativo)
├── requirements.txt    # Dependências Python
├── .env.exemple        # Template de variáveis de ambiente
├── templates/          # Templates HTML (Jinja2)
└── static/
    └── style.css       # Estilos da interface
```

## Licença

Este projeto é para fins educacionais e de estudo.
