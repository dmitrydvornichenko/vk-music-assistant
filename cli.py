#!/usr/bin/env python3
"""
VK Music Assistant — CLI client with LLM tool-calling loop.

Supported LLM providers (set via environment variables):

  LLM_PROVIDER  local | openai | anthropic | openrouter | ollama | custom
                default: local
  LLM_API_KEY   API key for cloud providers (not needed for local/ollama)
  LLM_URL       Override base URL (optional; sensible defaults are set per provider)
  LLM_MODEL     Model name
  MCPO_URL      mcpo endpoint (default: http://localhost:8001)

Usage:
  # Pass query as argument
  python cli.py "play born to be wild"
  python cli.py "включи мою музыку вперемешку"

  # Interactive input (supports special characters without quoting)
  python cli.py

  # With a specific provider
  LLM_PROVIDER=openai LLM_API_KEY=sk-... LLM_MODEL=gpt-4o python cli.py "play born to be wild"
  LLM_PROVIDER=anthropic LLM_API_KEY=sk-ant-... LLM_MODEL=claude-opus-4-5 python cli.py "play born to be wild"
  LLM_PROVIDER=openrouter LLM_API_KEY=sk-or-... LLM_MODEL=openai/gpt-4o python cli.py "play born to be wild"
  LLM_PROVIDER=ollama LLM_MODEL=qwen2.5:32b python cli.py "play born to be wild"
"""

import json
import os
import sys
import requests

LLM_PROVIDER = os.environ.get("LLM_PROVIDER", "local").lower()
LLM_API_KEY  = os.environ.get("LLM_API_KEY", "")
LLM_URL      = os.environ.get("LLM_URL", "").rstrip("/")
MODEL        = os.environ.get("LLM_MODEL", "gpt-oss-20b-Q4_K_M.gguf")
MCPO_URL     = os.environ.get("MCPO_URL", "http://localhost:8001")
MAX_ITERS    = 6

# Default base URLs for OpenAI-compatible providers (can be overridden via LLM_URL)
_DEFAULT_BASES: dict = {
    "openai":     "https://api.openai.com/v1",
    "openrouter": "https://openrouter.ai/api/v1",
    "ollama":     "http://localhost:11434/v1",
    "local":      "http://localhost:8000/v1",
}

SYSTEM_PROMPT = """\
You are a music assistant. Use tools to handle all music-related requests. \
Do NOT ask for confirmation, do NOT show intermediate results — just call the right tool.

## Playing a specific song or track

SONG/TRACK request (песню, трек, song) → search_tracks(query), \
then play_music with the single best matching result.
Always pass access_key to play_music when search returned it.
Prefer results where main_artists matches the requested artist.
CRITICAL: search_tracks does NOT play music — you MUST call play_music afterwards.

## Playing an album or playlist

ALBUM or PLAYLIST request (альбом/плейлист, album/playlist) → search_album(artist + name). \
It returns two separate lists: "albums" (official releases) and "playlists" (user-created).
Do NOT pass individual tracks to play_music for albums/playlists — use play_album instead.
Add shuffle=True if the user wants shuffled playback.

Picking which result to play:
- If the user asked for a "playlist" (плейлист) explicitly: ignore "albums" completely, \
pick the best-matching entry from "playlists" only.
- Otherwise (album request, or unspecified): if "albums" has a clear match (doesn't have \
to be word-for-word, just clearly the right release), play that. Only if "albums" has no \
good match, fall back to the best-matching entry in "playlists".

Then take owner_id, album_id and access_key from the chosen entry and call \
play_album(owner_id, album_id, access_key). Do not call search_album again to fetch \
tracks — play_album fetches them itself.

## Playing a user's music library

- Own music (включи мою музыку, play my music) → play_user_audio()
- Own music shuffled (вперемешку, shuffle) → play_user_audio(shuffle=True)
- Another user's music (включи музыку Ивана Иванова) → find_user("First Last") → \
play_user_audio(owner_id=<id from result>)
- Another user's music shuffled → find_user(...) → \
play_user_audio(owner_id=<id>, shuffle=True)

## Playback control

- Pause (пауза, pause) → pause_music()
- Resume (продолжи, включи обратно, resume) → resume_music()
- Stop and clear queue (стоп, stop) → stop_music()
- Volume up (громче, louder) → volume_up()
- Volume down (тише, quieter) → volume_down()

## Queue management

- Show queue (очередь, что играет, what's playing) → get_queue()
- Skip current / next track (следующий, пропусти, skip) → skip_tracks(count=1)
- Skip N tracks (пропусти N треков, skip N) → skip_tracks(count=N)
- Skip to a specific track by name: get_queue() first to find its position (1-based \
from the queue list), then skip_tracks(count=<that position>).

## Account info

- Who am I / чей токен / whose token → whoami()
- Find user by name → find_user("Name Surname")"""


# ---------------------------------------------------------------------------
# Tool discovery
# ---------------------------------------------------------------------------

def fetch_tools() -> list:
    """Fetch tool definitions from mcpo OpenAPI schema and convert to OpenAI format."""
    resp = requests.get(f"{MCPO_URL}/openapi.json", timeout=10)
    resp.raise_for_status()
    schema = resp.json()

    tools = []
    for path, path_item in schema.get("paths", {}).items():
        op = path_item.get("post")
        if not op:
            continue

        name = path.lstrip("/")
        description = op.get("description") or op.get("summary") or ""

        body = op.get("requestBody", {})
        json_schema = (
            body.get("content", {})
                .get("application/json", {})
                .get("schema", {})
        )

        if "$ref" in json_schema:
            ref = json_schema["$ref"].lstrip("#/").split("/")
            node = schema
            for part in ref:
                node = node[part]
            json_schema = node

        parameters = {
            "type": "object",
            "properties": json_schema.get("properties", {}),
        }
        if json_schema.get("required"):
            parameters["required"] = json_schema["required"]

        tools.append({
            "type": "function",
            "function": {
                "name": name,
                "description": description,
                "parameters": parameters,
            },
        })

    print(f"[tools] Loaded {len(tools)} tools from mcpo: {[t['function']['name'] for t in tools]}")
    return tools


# ---------------------------------------------------------------------------
# OpenAI-compatible provider (local, openai, openrouter, ollama, custom)
# ---------------------------------------------------------------------------

def _openai_base() -> str:
    if LLM_URL:
        return LLM_URL
    return _DEFAULT_BASES.get(LLM_PROVIDER, "http://localhost:8000/v1")


def _llm_request_openai(messages: list, tools: list) -> dict:
    base = _openai_base()
    headers: dict = {"Content-Type": "application/json"}
    if LLM_API_KEY:
        headers["Authorization"] = f"Bearer {LLM_API_KEY}"

    resp = requests.post(
        f"{base}/chat/completions",
        headers=headers,
        json={
            "model": MODEL,
            "messages": messages,
            "tools": tools,
            "tool_choice": "auto",
            "temperature": 0.7,
            "max_tokens": 4096,
        },
        timeout=120,
    )
    resp.raise_for_status()
    return resp.json()


# ---------------------------------------------------------------------------
# Anthropic provider (Claude)
# ---------------------------------------------------------------------------

def _tools_to_anthropic(tools: list) -> list:
    """Convert OpenAI-format tool list to Anthropic format."""
    return [
        {
            "name": t["function"]["name"],
            "description": t["function"].get("description", ""),
            "input_schema": t["function"].get("parameters", {"type": "object", "properties": {}}),
        }
        for t in tools
    ]


def _messages_to_anthropic(messages: list) -> tuple:
    """
    Extract system prompt and convert message list to Anthropic format.

    OpenAI format:
      [{role:system}, {role:user}, {role:assistant, tool_calls:[...]}, {role:tool}, ...]

    Anthropic format (system is separate, tool results are grouped into user turns):
      system="..."
      [{role:user}, {role:assistant, content:[tool_use]}, {role:user, content:[tool_result]}, ...]
    """
    system = ""
    result: list = []
    pending_tool_results: list = []

    for msg in messages:
        role = msg["role"]

        if role == "system":
            system = msg.get("content", "")

        elif role == "user":
            if pending_tool_results:
                result.append({"role": "user", "content": pending_tool_results})
                pending_tool_results = []
            result.append({"role": "user", "content": msg.get("content", "")})

        elif role == "assistant":
            if pending_tool_results:
                result.append({"role": "user", "content": pending_tool_results})
                pending_tool_results = []
            blocks: list = []
            if msg.get("content"):
                blocks.append({"type": "text", "text": msg["content"]})
            for tc in msg.get("tool_calls", []):
                blocks.append({
                    "type": "tool_use",
                    "id": tc["id"],
                    "name": tc["function"]["name"],
                    "input": json.loads(tc["function"]["arguments"]),
                })
            result.append({"role": "assistant", "content": blocks or [{"type": "text", "text": ""}]})

        elif role == "tool":
            pending_tool_results.append({
                "type": "tool_result",
                "tool_use_id": msg["tool_call_id"],
                "content": msg["content"],
            })

    if pending_tool_results:
        result.append({"role": "user", "content": pending_tool_results})

    return system, result


def _anthropic_to_openai(response: dict) -> dict:
    """Normalise Anthropic response to OpenAI-compatible structure used by the loop."""
    blocks = response.get("content", [])
    text = ""
    tool_calls: list = []

    for block in blocks:
        if block.get("type") == "text":
            text += block["text"]
        elif block.get("type") == "tool_use":
            tool_calls.append({
                "id": block["id"],
                "type": "function",
                "function": {
                    "name": block["name"],
                    "arguments": json.dumps(block["input"]),
                },
            })

    message: dict = {"role": "assistant", "content": text}
    if tool_calls:
        message["tool_calls"] = tool_calls

    finish_reason = "tool_calls" if tool_calls else "stop"
    return {"choices": [{"message": message, "finish_reason": finish_reason}]}


def _llm_request_anthropic(messages: list, tools: list) -> dict:
    base = LLM_URL if LLM_URL else "https://api.anthropic.com"
    system, ant_messages = _messages_to_anthropic(messages)
    ant_tools = _tools_to_anthropic(tools)

    headers = {
        "x-api-key": LLM_API_KEY,
        "anthropic-version": "2023-06-01",
        "content-type": "application/json",
    }
    body: dict = {
        "model": MODEL,
        "max_tokens": 4096,
        "messages": ant_messages,
        "tools": ant_tools,
    }
    if system:
        body["system"] = system

    resp = requests.post(
        f"{base}/v1/messages",
        headers=headers,
        json=body,
        timeout=120,
    )
    resp.raise_for_status()
    return _anthropic_to_openai(resp.json())


# ---------------------------------------------------------------------------
# Unified dispatcher
# ---------------------------------------------------------------------------

def llm_request(messages: list, tools: list) -> dict:
    if LLM_PROVIDER == "anthropic":
        return _llm_request_anthropic(messages, tools)
    return _llm_request_openai(messages, tools)


# ---------------------------------------------------------------------------
# Tool execution
# ---------------------------------------------------------------------------

def tool_request(name: str, arguments: dict) -> str:
    resp = requests.post(
        f"{MCPO_URL}/{name}",
        json=arguments,
        timeout=60,
    )
    resp.raise_for_status()
    return json.dumps(resp.json(), ensure_ascii=False)


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

def run(user_query: str):
    tools = fetch_tools()

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user",   "content": user_query},
    ]

    print(f"\n{'='*60}")
    print(f"Provider : {LLM_PROVIDER}")
    print(f"Model    : {MODEL}")
    print(f"User     : {user_query}")
    print(f"{'='*60}\n")

    for i in range(MAX_ITERS):
        print(f"[{i+1}] → LLM ({LLM_PROVIDER})...")
        data   = llm_request(messages, tools)
        choice = data["choices"][0]
        msg    = choice["message"]
        reason = choice.get("finish_reason", "?")

        print(f"[{i+1}] finish_reason = {reason}")

        if msg.get("reasoning_content"):
            print(f"[{i+1}] thinking: {msg['reasoning_content']}")

        assistant_turn: dict = {"role": "assistant", "content": msg.get("content") or ""}
        if msg.get("reasoning_content"):
            assistant_turn["reasoning_content"] = msg["reasoning_content"]
        if msg.get("tool_calls"):
            assistant_turn["tool_calls"] = msg["tool_calls"]
        messages.append(assistant_turn)

        if reason == "tool_calls" and msg.get("tool_calls"):
            for tc in msg["tool_calls"]:
                func = tc["function"]
                name = func["name"]
                args = json.loads(func["arguments"])

                print(f"[{i+1}] tool_call → {name}({json.dumps(args, ensure_ascii=False)})")

                try:
                    result = tool_request(name, args)
                except Exception as e:
                    result = json.dumps({"error": str(e)})

                print(f"[{i+1}] tool_result → {result}")

                messages.append({
                    "role":         "tool",
                    "tool_call_id": tc["id"],
                    "content":      result,
                })
        else:
            print(f"\n{'='*60}")
            print(f"Assistant: {msg.get('content', '')}")
            print(f"{'='*60}\n")
            return

    print("[!] Reached max iterations without final response")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        query = " ".join(sys.argv[1:])
    else:
        try:
            query = input("User: ").strip()
        except EOFError:
            query = "play born to be wild steppenwolf"
    run(query)
