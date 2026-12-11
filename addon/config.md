# Pronunciation Coach (Whisper GPU Local)

Use **Tools → Pronunciation Coach…** (ou o botão **Config** em *Tools → Add-ons*) para abrir a tela de configurações amigável.

100% local e gratuito — nenhum áudio sai do seu computador.

Principais campos:
- `enabled`: liga/desliga o add-on.
- `whisper_model`: modelo local (`large-v3-turbo` recomendado para RTX 5060 Ti 8GB).
- `whisper_device`: `cuda` (GPU NVIDIA), `auto` ou `cpu`.
- `whisper_compute_type`: `float16` (máxima velocidade nos Tensor Cores da RTX 5060 Ti) ou `int8_float16`.
- `whisper_beam_size`: `1` (mais rápido) ou `2`–`5` (ligeiramente mais preciso).
- `server_port` / `auto_start_server` / `python_path`: controle do servidor local que mantém o modelo pré-carregado na VRAM.
- `retry_shortcut`: atalho para regravar o card atual (padrão: `Ctrl+R`).
- `thresholds` / `target_weight`: notas mínimas para sugerir Easy, Good ou Hard e peso extra da palavra destacada.
