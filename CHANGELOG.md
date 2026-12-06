# Changelog

## 1.0.0 — 2026-12-06

VK moved to the vk.ru domain and VK ID login (July 2026); token refresh and playback were broken.

### Fixed
- **auth**: OAuth flow works with the new domains. `oauth.vk.com/authorize` redirected to
  `id.vk.ru/auth` → `oauth.vk.ru/blank.html`, which the server treated as an unexpected page;
  the `remixsid` session cookie is now looked up on both vk.com and vk.ru (interactive login was
  never detected after the move).
- **auth**: "Continue as" is found with one combined locator (data-test-id / old class / role /
  text) instead of sequential 20 s waits; a VK ID consent screen ("Allow") is clicked if shown;
  rotated session cookies are saved after every successful refresh; debug dump when no token arrives.
- **music-mcp**: `audio.getById` now often returns a direct `.mp3` URL instead of an HLS playlist
  ("No segments for queued track"). Direct MP3 is streamed in HTTP Range pieces; ffmpeg no longer
  forces `-f mpegts` and detects TS or MP3 itself.
- **music-mcp**: mcpo ≥ 0.0.22 binds to 127.0.0.1 by default — the container now runs it with
  `--host 0.0.0.0`.
- **docker**: `PULSE_SERVER` inside the container is set by compose (`unix:/tmp/pulse/native`);
  previously `.env.example` pointed it at the host path, which doesn't exist in the container.
  The PulseAudio runtime directory (`PULSE_DIR`) is mounted instead of the socket file, so a sound
  server that starts after Docker no longer leaves an empty directory in place of the socket.

### Changed
- All VK endpoints default to the vk.ru domain and are configurable: `VK_WEB_URL`, `VK_OAUTH_URL`,
  `VK_REDIRECT_URI`, `VK_API_URL`, `VK_API_VERSION`, `VK_APP_ID`, `VK_SCOPES`; plus `MP3_CHUNK_BYTES`.
- Published ports bind to `BIND_ADDR` (default `0.0.0.0`).
- Sound server address inside the containers is `DOCKER_PULSE_SERVER` (default
  `unix:/tmp/pulse/native`). README: one "Audio output" section — PipeWire, PulseAudio,
  Windows via WSL2 + WSLg or pulseaudio-win32 over TCP, macOS.
- `.env.example`: `VK_TOKEN` is empty by default (the auth service provides the token).
- Dependencies: playwright 1.58.0 → 1.65.3, aiohttp 3.13.3 → 3.14.5, mcp 1.26.0 → 1.30.0
  (2.x is not usable yet: mcpo requires `mcp<2`), mcpo 0.0.19 → 0.0.22, requests 2.32.5 → 2.34.2,
  pycryptodome 3.23.0 → 4.7.0. The auth image needs `libatomic1` for the new playwright driver.
- Includes the auth / music-mcp / cli.py work from the 0.0.6 branch (playlist search in
  `search_album`, auth fixes).
- README: Docker quick start, VK endpoints, playback of direct MP3, troubleshooting.

### Voice stack (branch v0.0.6 only, not part of the 1.0.0 release)
- `VOICE_USER_ID` (Open WebUI user id) comes from `.env`, no hardcoded id; empty disables chat history.
- `controller` mounts `PULSE_DIR` like `music-mcp` (`PULSE_SERVER=unix:/tmp/pulse/native`).
- README: how to start the voice stack from scratch (NVIDIA Container Toolkit, `gpu-base` build
  order, `open-webui-data` volume, LLM server, wake-word references) and troubleshooting.
- Not verified: the voice services were not rebuilt or run for this update.
