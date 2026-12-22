# Pronunciation Coach (Anki Add-on — Azure Speech & Local GPU Whisper)

Add-on para o Anki Desktop que grava sua voz automaticamente após o áudio da frase, avalia sua pronúncia exibindo cada palavra colorida sob a frase e sugere `Again` / `Hard` / `Good` / `Easy` ao clicar em **Show answer** (você continua escolhendo o botão).

> **Indicado para quem faz ou fez o Curso de Inglês Mairo Vergara (CIMV):** já vem pré-configurado para o baralho de frases do curso (tipo de nota padrão `Basic-53257`, campo `Front`, reconhecendo automaticamente a palavra/expressão destacada em cor, sublinhado ou negrito). Os cards e templates nunca são alterados, mantendo total compatibilidade com AnkiWeb, AnkiDroid e AnkiMobile.

## Motores de avaliação

Você pode alternar entre dois motores diretamente nas configurações do add-on:

- **Azure Pronunciation Assessment (nuvem):** avaliação detalhada por palavra, fonema, fluência, completude e prosódia. O plano gratuito (**Free F0**) oferece **5 horas grátis/mês** e não exige GPU nem instalação de dependências Python externas.
- **Whisper GPU Local (`faster-whisper`):** avaliação 100% offline em GPU NVIDIA com CUDA (ex.: `large-v3-turbo` em `float16`), sem custo e sem enviar nenhum áudio para fora do computador.

## Instalação (Windows)

### 1. Clonar o repositório e conectar ao Anki Desktop

```powershell
git clone https://github.com/joaosenger/coach_anki.git "$HOME\dev\coach_anki"
cd "$HOME\dev\coach_anki"

# Conecta o add-on ao Anki Desktop via junction
New-Item -ItemType Junction `
  -Path "$env:APPDATA\Anki2\addons21\pronunciation_coach" `
  -Target "$PWD\addon"
```

Reinicie o Anki.

### 2. Escolha como avaliar a pronúncia

#### Opção A: Azure Pronunciation Assessment (mais simples, não precisa de GPU)

1. Crie um recurso **Azure Speech** (plano gratuito **F0** já é suficiente) e copie sua **Key** e **Região** (ex.: `brazilsouth`).
2. No Anki, abra **Tools → Pronunciation Coach…**.
3. Na aba **Geral**, selecione **Azure Pronunciation Assessment** em *Motor de avaliação*.
4. Na aba **Azure**, cole sua chave, escolha a região e o idioma (ex.: `en-US`) e clique em **Testar conexão Azure**.
5. Salve e comece a revisar.

#### Opção B: Whisper Local na GPU NVIDIA (100% offline)

Crie o ambiente virtual dedicado com CUDA 12 + cuDNN 9 dentro da pasta clonada:

```powershell
cd "$HOME\dev\coach_anki"
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Reinicie o Anki (com o motor **Whisper GPU Local** selecionado). Na primeira revisão, o modelo `large-v3-turbo` (~1,6 GB) é baixado automaticamente para o cache local e carregado na GPU.

## Como funciona

- **No modo Azure:** após o áudio do card terminar, o add-on grava sua fala pelo microfone, normaliza o volume e envia o WAV (16 kHz mono) para a API de Pronunciation Assessment da Azure, exibindo nota por palavra, fonemas e métricas gerais.
- **No modo Whisper Local:** um servidor local leve (`server/whisper_server.py` em `127.0.0.1:8765`), rodando no `.venv` isolado, mantém o modelo Whisper **pré-carregado na VRAM da GPU** (~2 GB de VRAM). O próprio add-on inicia o servidor silenciosamente em segundo plano ao começar a revisar e encerra ao fechar o Anki para liberar a VRAM.
- Cada frase é alinhada palavra a palavra contra o texto de referência do card, dando peso extra à palavra/expressão destacada.

## Configurações e atalho

- Abra **Tools → Pronunciation Coach…** (ou **Tools → Add-ons → Pronunciation Coach → Config**).
- **Geral**: liga/desliga o add-on, alterna entre **Azure** e **Whisper GPU Local** e troca o atalho de "tentar de novo" (padrão `Ctrl+R`; vale na hora).
- **Azure**: configure a chave (`azure_key`), região (`brazilsouth`, etc.), idioma (`en-US`, `en-GB`, etc.) e teste a conexão.
- **Whisper (GPU Local)**: escolha o modelo (`large-v3-turbo`, `distil-large-v3`, `medium.en`, `small.en`, `large-v3`), dispositivo (`cuda`/`auto`/`cpu`), precisão (`float16`/`int8_float16`/`int8`) e use **Testar GPU / Servidor**.
- **Gravação**: escolha o microfone, teste o volume ao vivo e ajuste o tempo de silêncio para parar.
- **Sugestão**: notas mínimas para Easy, Good e Hard e peso da palavra destacada.

> **Usando outro tipo de nota?** Por padrão o add-on roda apenas no tipo de nota `Basic-53257` (padrão do baralho do curso Mairo Vergara). Você pode adicionar ou alterar tipos de nota e campos editando `note_types` nas configurações do add-on.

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
