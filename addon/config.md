# Pronunciation Coach

Use **Tools → Pronunciation Coach…** (ou o botão **Config** em *Tools → Add-ons*) para abrir a tela de configurações amigável.

Você pode escolher entre dois motores na aba **Geral**:
- **`azure`**: Azure Pronunciation Assessment (nota por palavra/fonema/prosódia, 5 h grátis/mês no plano F0).
- **`whisper_local`**: Whisper rodando 100% local na GPU NVIDIA (ex.: RTX 5060 Ti).

Principais campos:
- `enabled`: liga/desliga o add-on.
- `provider`: `"azure"` ou `"whisper_local"`.
- `azure_key` / `azure_region` / `azure_language`: credenciais do recurso Azure Speech (ex.: `brazilsouth`, `en-US`).
- `whisper_model` / `whisper_device` / `whisper_compute_type` / `whisper_beam_size`: configuração da GPU local.
- `retry_shortcut`: atalho para regravar o card atual (padrão: `Ctrl+R`).
- `thresholds` / `target_weight`: notas mínimas para sugerir Easy, Good ou Hard e peso extra da palavra destacada.
