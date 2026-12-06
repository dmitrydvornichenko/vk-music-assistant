# vk-music-assistant

**Version 1.0.0** — see [CHANGELOG.md](CHANGELOG.md).

Voice assistant + VK Audio player. The repository contains:

| Service (docker compose) | What it does | GPU |
|---|---|---|
| `auth` | VK login through a remote headless browser, automatic token refresh | no |
| `music-mcp` | MCP server (via mcpo, HTTP/OpenAPI) — search and play VK Audio | no |
| `stt`, `tts`, `text_preprocessor`, `controller` | Voice assistant: wake word → STT → LLM with tool calls → TTS | yes |
| `cli.py` (not a service) | Command-line client: an LLM with tool calls drives `music-mcp` | no |

> The voice stack lives on this branch (`v0.0.6`). The `main` branch / release 1.0.0 contains
> only `auth`, `music-mcp` and `cli.py`.

> VK moved to the **vk.ru** domain in 2026 (`vk.ru`, `oauth.vk.ru`, `id.vk.ru`, `api.vk.ru`) and
> switched login to **VK ID**. Since 1.0.0 all VK endpoints are configurable in `.env`
> (see [VK endpoints](#vk-endpoints)) and default to the vk.ru domain.

## Quick start (Docker, recommended)

Prerequisites: Docker with the compose plugin and a sound server on the host
(PipeWire or PulseAudio — see [Audio output](#audio-output)).

```bash
git clone https://github.com/dmitrydvornichenko/vk-music-assistant.git
cd vk-music-assistant
cp .env.example .env              # VK_TOKEN can stay empty — the auth service gets it
docker compose up --build -d auth music-mcp
```

1. Open `http://<host>:8080/auth` and log in to VK once (phone / QR / password, 2FA — all in the
   streamed browser tab). The token is saved to the `vk_data` volume and refreshed every 6 h.
2. Check: `curl -X POST http://<host>:8001/whoami -H 'Content-Type: application/json' -d '{}'`
3. Play: `search_tracks` → `play_music` (see [Tools](#tools)).

For the full voice assistant see [Voice assistant](#voice-assistant-docker) below.

### Docker notes

- Ports are published on `BIND_ADDR` (default `0.0.0.0`). Set it to a LAN address in `.env`
  to keep the services off other interfaces.

## Voice assistant (Docker)

Pipeline: microphone → wake word (`local-wake`, by WAV references) → Silero VAD → **STT** (GigaAM)
→ **LLM** with tool calls to `music-mcp` → **text preprocessor** (RUNorm) → **TTS** (Silero) → speakers.

### Prerequisites

- NVIDIA GPU + driver and the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)
  (`docker run --rm --gpus all ubuntu nvidia-smi` must work). STT can run on CPU: in
  `docker-compose.yml` switch `stt` to `dockerfile: Dockerfile.cpu` and drop its `deploy:` block.
- A microphone and speakers visible to the host sound server (see [Audio output](#audio-output)):
  `pactl list short sources` / `pactl list short sinks`. The default source and sink are used.
- An **OpenAI-compatible LLM server** with tool calling (llama.cpp `llama-server`, vLLM, Ollama,
  or a cloud API). Set in `.env`:
  ```
  LLM_URL=http://host.docker.internal:8000/v1   # server on the docker host
  LLM_MODEL=gpt-oss-20b-Q4_K_M.gguf
  LLM_API_KEY=                                  # if your server needs one
  ```
  `cli.py` reads the same `LLM_URL`; when you run it on the host use `http://localhost:<port>/v1`.

### Start

```bash
cp .env.example .env                         # if not done yet
docker volume create open-webui-data          # required by compose even without Open WebUI
docker compose build gpu-base                 # base image for stt / tts / text_preprocessor — build it FIRST
docker compose up --build -d                  # everything; first start downloads models (several GB)
docker compose logs -f controller
```

Then log in to VK at `http://<host>:8080/auth` (see Quick start) and say the wake word.

| Service | Port | |
|---|---|---|
| `stt` | 5001 | `POST /stt` (multipart `audio`) |
| `tts` | 5002 | Silero TTS, speaker `TTS_SPEAKER` (default `xenia`) |
| `text_preprocessor` | 5004 | normalises numbers/abbreviations for TTS |
| `controller` | 5005 | the assistant loop |

### Wake word and commands

The repository ships the author's voice samples in `voice/controller/wake_ref/`, `stop_ref/` ("стоп" —
leave follow-up mode) and `wait_ref/` ("подожди" — pause). Record your own for reliable detection:

```bash
pip install local-wake
lwake record voice/controller/wake_ref/wake_word_1.wav --duration 2   # 3–4 takes of the wake word
lwake record voice/controller/stop_ref/stop_word_1.wav --duration 2
lwake record voice/controller/wait_ref/wait_word_1.wav --duration 2
```

Tune sensitivity with `WAKE_THRESHOLD` / `COMMAND_THRESHOLD` in `docker-compose.yml` (lower = stricter).
Notification sounds live in `sounds/` (regenerate with `python generate_sounds.py`).

### Chat history in Open WebUI (optional)

The controller can write voice dialogs into Open WebUI's database (volume `open-webui-data`) so they
appear in its UI. Set `VOICE_USER_ID` in `.env` to your Open WebUI user id; leave it empty to disable.

## Audio output

`music-mcp` (and `controller`) play through a PulseAudio-protocol server on the host (`paplay`). Compose mounts the
host directory `PULSE_DIR` into the container as `/tmp/pulse` and connects to
`DOCKER_PULSE_SERVER` (default `unix:/tmp/pulse/native`). Check on the host: `pactl info`.

**Linux, PipeWire** (default on current Ubuntu/Fedora/Debian desktops — nothing to do there).
On a server or minimal install:

```bash
sudo apt install pipewire pipewire-pulse wireplumber pulseaudio-utils
systemctl --user enable --now pipewire pipewire-pulse wireplumber
sudo loginctl enable-linger $USER      # headless: keep audio running without a login session
pactl info | grep 'Server Name'        # → PulseAudio (on PipeWire …)
```

**Linux, PulseAudio**: works as is — same socket, `$XDG_RUNTIME_DIR/pulse/native`.
If your user id isn't 1000, set `PULSE_DIR=/run/user/<uid>/pulse` in `.env`.

**Windows — WSL2 + WSLg** (recommended, no extra software): WSLg ships a PulseAudio server for
Windows audio. Run Docker Engine inside your WSL distro and set in `.env`:

```
PULSE_DIR=/mnt/wslg
DOCKER_PULSE_SERVER=unix:/tmp/pulse/PulseServer
```

See Microsoft's [WSLg container sample](https://github.com/microsoft/wslg/blob/main/samples/container/Containers.md).

**Windows without WSLg / macOS — PulseAudio over TCP**: on Windows install
[pulseaudio-win32](https://pgaskin.net/pulseaudio-win32/) (installer, runs as a service), on macOS
`brew install pulseaudio`. Enable `module-native-protocol-tcp` (allow your Docker network or use
`auth-anonymous=1` on a trusted machine) and set `DOCKER_PULSE_SERVER=tcp:host.docker.internal:4713`.

If the container started before the sound server, Docker may have created an empty *directory*
in place of the socket: remove it, restart the sound server, then `docker compose restart music-mcp`.
On systemd hosts you can order Docker after the user session:
`/etc/systemd/system/docker.service.d/10-wait-user-audio.conf` →
`[Unit]` `Wants=user@1000.service` `After=user@1000.service`.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `/status` shows `token_present: false` | Log in at `http://<host>:8080/auth`. |
| `VK API error 5: User authorization failed` | Token expired and silent refresh failed — check `docker compose logs auth`; the screenshot/HTML in the `debug/` folder of the `vk_data` volume shows what VK displayed; log in again at `/auth`. |
| `No segments for queued track` | You run a version before 1.0.0 — VK now returns direct MP3 links. |
| `music-mcp` not reachable on port 8001 | mcpo ≥ 0.0.22 needs `--host 0.0.0.0` (set in `music-mcp/Dockerfile`). |
| No sound / `paplay` errors | See [Audio output](#audio-output): `pactl info` must work on the host and the socket must not be a directory. |
| `pull access denied for ai-gpu-base` | Run `docker compose build gpu-base` before building the voice services. |
| `external volume "open-webui-data" not found` | `docker volume create open-webui-data`. |

# MCP server

Searches and plays music from VK Audio.  
Exposes tools over HTTP via [mcpo](https://github.com/open-webui/mcpo).

## Tools

| Tool | Description |
|---|---|
| `search_tracks` | Search VK Audio by artist / title |
| `search_album` | Search both official albums and user-created playlists (returned as two separate lists) |
| `play_music` | Queue and play one or several tracks by ID |
| `play_album` | Queue all tracks from an album/playlist by ID (safe for large albums) |
| `play_user_audio` | Queue a user's full audio library (own or by ID), with optional shuffle |
| `find_user` | Find VK user by name — friends first, then global search |
| `whoami` | Return info about the account whose token is in use |
| `pause_music` | Pause playback, saving current position |
| `resume_music` | Resume from where playback was paused |
| `stop_music` | Stop playback and clear the queue |
| `skip_tracks` | Skip one or more tracks in the queue |
| `get_queue` | Show currently playing track and upcoming queue |
| `volume_up` | Increase system volume by 10% |
| `volume_down` | Decrease system volume by 10% |
| `music_health` | Health check: token status, current mode |

### Run locally (without Docker)

Prerequisites: Python 3.11+, `ffmpeg`, `paplay` (pulseaudio-utils). You need a VK token
(run the `auth` service once, or put a token into `VK_TOKEN`).

```bash
cp .env.example .env
pip install -r music-mcp/requirements.txt
```

Audio goes to the local sound server (`PULSE_SERVER`, default `unix:$XDG_RUNTIME_DIR/pulse/native`).

```bash
VK_TOKEN=your_token mcpo --host 0.0.0.0 --port 8001 -- python music-mcp/music_mcp.py
```

The OpenAPI-compatible endpoint is available at `http://localhost:8001`.
Note: mcpo ≥ 0.0.22 listens on `127.0.0.1` unless `--host` is given.

---

## Playback modes

| `MODE` | Behaviour |
|---|---|
| `stream` | Pipe audio pieces directly to PulseAudio in real time |
| `file` | Download and convert the full track to MP3 in `TEMP_DIR`, then play |

VK returns either an HLS playlist (`index.m3u8`, AES-128 segments) or, since 2026, often a direct
`.mp3` URL. Both are handled: a direct MP3 is fetched in HTTP Range pieces of `MP3_CHUNK_BYTES`,
so pause / resume / skip work the same way as with HLS segments. ffmpeg detects the format itself.

## Environment variables

See [`.env.example`](.env.example) for all options.

| Variable | Default | Description |
|---|---|---|
| `VK_TOKEN` | — | VK API token (optional with the `auth` service — it writes `.vk_token`) |
| `PULSE_SERVER` | `unix:$XDG_RUNTIME_DIR/pulse/native` | Sound server address for a local (non-Docker) run |
| `PULSE_DIR` | `/run/user/1000/pulse` | Host directory with the sound server socket, mounted as `/tmp/pulse` |
| `DOCKER_PULSE_SERVER` | `unix:/tmp/pulse/native` | Sound server address inside the containers (see [Audio output](#audio-output)) |
| `BIND_ADDR` | `0.0.0.0` | Host address Docker publishes the `auth` / `music-mcp` ports on |
| `MODE` | `stream` | Playback mode: `stream` or `file` |
| `TEMP_DIR` | `/tmp/music-mcp` | Temp dir for downloaded files (`file` mode) |
| `MP3_CHUNK_BYTES` | `262144` | HTTP Range piece size for direct MP3 URLs |

### VK endpoints

All VK addresses are configurable (used by `auth` and `music-mcp`); defaults are the vk.ru domain.

| Variable | Default |
|---|---|
| `VK_WEB_URL` | `https://vk.ru` |
| `VK_OAUTH_URL` | `https://oauth.vk.ru/authorize` |
| `VK_REDIRECT_URI` | `https://oauth.vk.ru/blank.html` |
| `VK_API_URL` | `https://api.vk.ru/method` |
| `VK_API_VERSION` | `5.131` |
| `VK_APP_ID` | `6287487` (the vkhost.github.io app, has audio access) |
| `VK_SCOPES` | `408861919` |

Login/OAuth page and cookie detection accept both `*.vk.com` and `*.vk.ru`, so sessions created
before the domain move keep working.

---

# CLI script

`cli.py` — CLI client with LLM tool-calling loop that talks to an LLM + mcpo.  
Supports **local llama-server** and any major cloud provider.

### LLM environment variables

| Variable | Default | Description |
|---|---|---|
| `LLM_PROVIDER` | `local` | `local` · `openai` · `anthropic` · `openrouter` · `ollama` · `custom` |
| `LLM_API_KEY` | — | API key (required for cloud providers) |
| `LLM_URL` | *(auto)* | Override base URL; useful for custom/self-hosted endpoints |
| `LLM_MODEL` | `gpt-oss-20b-Q4_K_M.gguf` | Model name |
| `MCPO_URL` | `http://localhost:8001` | mcpo endpoint |

Default base URLs (used when `LLM_URL` is not set):

| Provider | Default base URL |
|---|---|
| `local` | `http://localhost:8000/v1` |
| `openai` | `https://api.openai.com/v1` |
| `anthropic` | `https://api.anthropic.com` |
| `openrouter` | `https://openrouter.ai/api/v1` |
| `ollama` | `http://localhost:11434/v1` |

### Usage examples

```bash
# local llama-server (default)
python cli.py "play born to be wild steppenwolf"

# OpenAI
LLM_PROVIDER=openai LLM_API_KEY=sk-... LLM_MODEL=gpt-4o \
  python cli.py "play born to be wild"

# Anthropic Claude
LLM_PROVIDER=anthropic LLM_API_KEY=sk-ant-... LLM_MODEL=claude-opus-4-5 \
  python cli.py "play born to be wild"

# OpenRouter (access to many models via one key)
LLM_PROVIDER=openrouter LLM_API_KEY=sk-or-... LLM_MODEL=openai/gpt-4o \
  python cli.py "play born to be wild"

# Ollama (local, no key required)
LLM_PROVIDER=ollama LLM_MODEL=qwen2.5:32b \
  python cli.py "play born to be wild"

# Any OpenAI-compatible endpoint
LLM_PROVIDER=custom LLM_URL=https://my-gateway.example.com/v1 LLM_API_KEY=... \
  LLM_MODEL=my-model python cli.py "play born to be wild"
```

Or configure via `.env`:

```bash
cp .env.example .env
# set LLM_PROVIDER, LLM_API_KEY, LLM_MODEL in .env
export $(grep -v '^#' .env | xargs)
python cli.py "play born to be wild"
```

### How it works

1. Fetches tool schemas from mcpo (`/openapi.json`) and converts them to OpenAI tool-calling format.
2. Sends user query to the LLM with the tools.
3. Executes tool calls returned by the LLM against mcpo.
4. Feeds results back to the LLM until it produces a final text response.

For the **Anthropic** provider the script transparently converts between OpenAI-style tool calls and Anthropic's native `tool_use` / `tool_result` format — no extra dependencies needed beyond `requests`.

---

## Auth server (token management)

`auth_server.py` runs as a **separate container** (`auth`, port `8080`).  
It handles VK login and keeps the token fresh automatically — no manual token copying needed.

**How it works:**

1. Open `http://your-host:8080/auth` in a browser.
2. A headless Chromium streams the VK login page to your browser via WebSocket (remote desktop for a single tab). Log in once — handles password, 2FA, CAPTCHA.
3. After login the browser session state (cookies) is saved to `playwright_state.json`.
4. A background task silently navigates through VK OAuth (`oauth.vk.ru` → VK ID `id.vk.ru`, clicks
   "Continue as …" and, if shown, "Allow") every 6 hours, captures the new `access_token` from
   `oauth.vk.ru/blank.html`, writes it to `.vk_token` and re-saves the session cookies.
   If VK asks for a full login again (session expired), the refresh logs a warning and saves a
   screenshot + HTML dump to `debug/` next to `playwright_state.json` — log in again at `/auth`.
5. `music-mcp` hot-reloads the token from `.vk_token` on every API call — no restart needed.

Both containers share a named Docker volume (`vk_data`) for `.vk_token` and `playwright_state.json`.

**Endpoints:**

| Endpoint | Description |
|---|---|
| `GET /auth` | Remote-browser login UI |
| `GET /status` | JSON: token present, session saved, next refresh in N seconds |

**Auth server environment variables:**

| Variable | Default | Description |
|---|---|---|
| `AUTH_PORT` | `8080` | HTTP port |
| `TOKEN_FILE` | `.vk_token` | Where to write the refreshed token |
| `STATE_FILE` | `playwright_state.json` | Playwright browser session state |
| `ENV_FILE` | `.env` | `.env` file to patch `VK_TOKEN` in (set to `""` in Docker) |
| `TOKEN_REFRESH_INTERVAL` | `21600` | Refresh interval in seconds (default 6 h) |

---

## License

[MIT](LICENSE)
