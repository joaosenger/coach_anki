# Pronunciation Coach (Anki Add-on — 100% Local GPU Whisper)

Add-on para o Anki Desktop que grava sua voz automaticamente após o áudio da frase no baralho `Basic-53257`, avalia sua fala **100% localmente na GPU NVIDIA (ex.: RTX 5060 Ti 8GB)** com **faster-whisper (`large-v3-turbo` em `float16`)**, exibe cada palavra colorida sob a frase e sugere `Again` / `Hard` / `Good` / `Easy` ao clicar em **Show answer** (você continua escolhendo o botão).

Zero custo, zero conta em nuvem, nenhum áudio sai do seu computador.

## Instalação (Windows + GPU NVIDIA)

```powershell
git clone https://github.com/joaosenger/coach_anki.git C:\Users\joao-\dev\anki-pronunciation-coach
cd C:\Users\joao-\dev\anki-pronunciation-coach

python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# Conecta o add-on ao Anki Desktop via junction
New-Item -ItemType Junction `
  -Path "$env:APPDATA\Anki2\addons21\pronunciation_coach" `
  -Target "$PWD\addon"
```

Reinicie o Anki. Na primeira revisão, o modelo `large-v3-turbo` (~1,6 GB) é baixado automaticamente para o cache local e carregado na GPU.

## Como funciona

- Um servidor local leve (`server/whisper_server.py` em `127.0.0.1:8765`), rodando no `.venv` dedicado com CUDA 12 + cuDNN 9, mantém o modelo Whisper **pré-carregado na VRAM da GPU** (~2 GB de VRAM).
- O próprio add-on inicia o servidor silenciosamente em segundo plano quando você começa a revisar e encerra ao fechar o Anki para liberar a VRAM.
- Cada frase é transcrita na GPU em ~180–250 ms e alinhada palavra-a-palavra contra o texto de referência do card, usando as probabilidades e timestamps de cada palavra.

## Configurações e atalho

- Abra **Tools → Pronunciation Coach…** (ou **Tools → Add-ons → Pronunciation Coach → Config**).
- **Geral**: liga/desliga o add-on e troca o atalho de "tentar de novo" (padrão `Ctrl+R`; vale na hora).
- **Whisper (GPU Local)**: escolha o modelo (`large-v3-turbo`, `distil-large-v3`, `medium.en`, `small.en`, `large-v3`), dispositivo (`cuda`), precisão (`float16`) e use **Testar GPU / Servidor**.
- **Gravação**: escolha o microfone, teste o volume ao vivo e ajuste o tempo de silêncio para parar.
- **Sugestão**: notas mínimas para Easy, Good e Hard e peso da palavra destacada.

## Especificação Kiro

A especificação completa do projeto no padrão Kiro (EARS) está em [`.kiro/specs/pronunciation-coach/requirements.md`](.kiro/specs/pronunciation-coach/requirements.md).

## Testes automatizados

```powershell
python -m unittest discover -s tests -v
```

Benchmark direto na GPU:

```powershell
python tools\test_whisper_gpu.py
```
