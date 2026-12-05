import os
import io
import re
import time
import json
import base64
import asyncio
import random
import shlex
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Awaitable, Callable
from collections import deque
from dataclasses import dataclass
from discord import app_commands
import aiohttp
import discord
from discord.ext import commands, tasks
from dotenv import load_dotenv

try:
    from PIL import Image
except ImportError:  # only used to shrink reference images for editing
    Image = None

try:
    import yt_dlp
except ImportError:  # only needed for /stimme
    yt_dlp = None


load_dotenv()

# The audio player runs in its own thread. A shorter GIL switch interval lets it get the
# CPU back sooner while other threads (yt-dlp, image decoding) are busy, so there are
# fewer tiny gaps in the sound.
sys.setswitchinterval(0.001)

# ─── CONFIG ──────────────────────────────────────────────
DISCORD_TOKEN = os.getenv("DISCORD_TOKEN")

# NVIDIA API key for the chat model (create one at build.nvidia.com, it starts with
# "nvapi-"). It handles all text and image-understanding chat.
NVIDIA_API_KEY = os.getenv("NVIDIA_API_KEY")

# Primary Cloudflare credentials for image generation/editing.
CLOUDFLARE_ACCOUNT_ID = os.getenv("CLOUDFLARE_ACCOUNT_ID")
CLOUDFLARE_API_TOKEN = os.getenv("CLOUDFLARE_API_TOKEN")

# Retain the previous Cloudflare chat credentials as a SECONDARY image account.
# They are no longer used for chat; NVIDIA handles all text/image understanding chat.
CLOUDFLARE_CHAT_ID = os.getenv("CLOUDFLARE_CHAT_ID")
CLOUDFLARE_CHAT_API = os.getenv("CLOUDFLARE_CHAT_API")
SERPER_API_KEY = os.getenv("SERPER_API_KEY")

# Set DEBUG_RAW=1 in your .env to print the raw model response (helps spot leaks).
DEBUG_RAW = os.getenv("DEBUG_RAW") == "1"

# Set YTDLP_DEBUG=1 in your .env to show yt-dlp's warnings in the console
# (useful when YouTube downloads fail).
YTDLP_DEBUG = os.getenv("YTDLP_DEBUG") == "1"

if not DISCORD_TOKEN:
    raise RuntimeError("DISCORD_TOKEN is missing")
if not NVIDIA_API_KEY:
    raise RuntimeError("NVIDIA_API_KEY is missing")

PRIMARY_IMAGE_ENABLED = bool(CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_API_TOKEN)
FALLBACK_IMAGE_ENABLED = bool(CLOUDFLARE_CHAT_ID and CLOUDFLARE_CHAT_API)
IMAGES_ENABLED = PRIMARY_IMAGE_ENABLED or FALLBACK_IMAGE_ENABLED
if bool(CLOUDFLARE_ACCOUNT_ID) != bool(CLOUDFLARE_API_TOKEN):
    print("WARNING: primary Cloudflare image credentials are incomplete; that account will be skipped.")
if bool(CLOUDFLARE_CHAT_ID) != bool(CLOUDFLARE_CHAT_API):
    print("WARNING: secondary Cloudflare image credentials are incomplete; fallback will be skipped.")
if not IMAGES_ENABLED:
    print("WARNING: no complete Cloudflare image account configured; image commands are disabled.")
if Image is None:
    print("WARNING: Pillow is not installed, reference images will be sent without being resized.")

# Image search is optional too, only the "find image" command is switched off.
SEARCH_ENABLED = bool(SERPER_API_KEY)
if not SEARCH_ENABLED:
    print("WARNING: SERPER_API_KEY missing, 'find image' is disabled.")


AXEL_ID = 767710430176084009
BENTIE_ID = 1172198644234072297
CWXT_ID = 996502136387018843

# Keep chat pinned to the requested NVIDIA Nemotron 3 Ultra model.
CHAT_MODEL = "nvidia/nemotron-3.5-lightning-30b-a3b"
CHAT_URL = "https://integrate.api.nvidia.com/v1/chat/completions"

# Voice channels the bot should stay in. Discord allows one voice connection per
# server, but the bot can be connected in several servers at once.
STAY_VC_IDS = [
    1447019217709961396,  # original server
    1566396586303426600,  # second server
]

# The output budget includes both reasoning and the final reply; high reasoning needs
# room to finish its trace before the short Discord answer.
MAX_OUTPUT_TOKENS = 2048
CHAT_REASONING_EFFORT = "high"

MAX_MEMORY = 50
HISTORY_WINDOW = 6
DISCORD_MAX_LEN = 2000

print(
    f"Chat provider: NVIDIA NIM | model: {CHAT_MODEL} | "
    f"max_tokens={MAX_OUTPUT_TOKENS} | "
    f"reasoning={CHAT_REASONING_EFFORT}"
)


# ─── NSFW FILTER ─────────────────────────────────────────
# True  = filter is ON  (NSFW messages are blocked)
# False = filter is OFF
NSFW_ENABLED = True

NSFW_PATTERNS = [
    # Sexual acts
    r"\b(sex|s[e*]x|intercourse|f[u*]+c?k\w*|fck\w*|bang|smash)\b",

    # Nudity
    r"\b(n[u*]de|n[a*]ked|boobs?|breasts?|ass|butt)\b",

    # Pornography
    r"\b(porn|porno|pornhub|hentai|xxx|rule34)\b",

    # Genitals (soft filtered)
    r"\b(dick|cock|penis|pussy|vagina|clit)\b",

    # Fetish / explicit
    r"\b(bdsm|fetish|threesome|orgy|incest)\b",
]

NSFW_REGEX = re.compile("|".join(NSFW_PATTERNS), re.IGNORECASE)

LEET_MAP = str.maketrans({
    "0": "o",
    "1": "i",
    "3": "e",
    "4": "a",
    "@": "a",
    "$": "s",
})


def normalize(text: str) -> str:
    """Lowercase and undo leetspeak, but only inside words that contain letters,
    so plain numbers like "my 3 friends" are left alone."""

    def fix(match: re.Match) -> str:
        token = match.group(0)
        if any(c.isalpha() for c in token):
            return token.translate(LEET_MAP)
        return token

    return re.sub(r"\S+", fix, text.lower())


def contains_nsfw(text: str) -> bool:
    return bool(NSFW_REGEX.search(normalize(text)))


# ─── DISCORD SETUP ───────────────────────────────────────
intents = discord.Intents.default()
intents.message_content = True
intents.voice_states = True

bot = commands.Bot(
    command_prefix="+",
    intents=intents,
    # Stops the model from ever pinging @everyone / roles / random users.
    allowed_mentions=discord.AllowedMentions(
        everyone=False, roles=False, users=False, replied_user=True
    ),
)

voice_locks: dict[int, asyncio.Lock] = {}

# Set by /vc: guild id -> voice channel the bot should be in right now. It overrides
# the configured stay channel for that server until the bot restarts.
vc_override: dict[int, int] = {}

# Rejoining the instant the bot is disconnected races with discord.py's own reconnect
# logic: the "left voice" event of the previous disconnect arrives while the new
# connection is starting, discord.py takes it for a fresh forced disconnect and gives up
# 30 seconds later, which triggers another rejoin, and so on forever. So rejoins wait a
# few seconds first and back off when they keep failing.
REJOIN_DELAY = 5  # seconds to wait before the first rejoin attempt
REJOIN_MAX_DELAY = 60  # the wait doubles after every failed attempt, up to this
rejoin_tasks: dict[int, asyncio.Task] = {}  # guild id -> rejoin that is waiting
rejoin_attempts: dict[int, int] = {}  # guild id -> attempts since the bot was last stable


def _lock_for(vc_id: int) -> asyncio.Lock:
    if vc_id not in voice_locks:
        voice_locks[vc_id] = asyncio.Lock()
    return voice_locks[vc_id]


async def get_stay_voice_channel(vc_id: int) -> discord.VoiceChannel | None:
    channel = bot.get_channel(vc_id)

    if channel is None:
        try:
            channel = await bot.fetch_channel(vc_id)
        except Exception as e:
            print(f"VC FETCH ERROR ({vc_id}): {e}")
            return None

    if not isinstance(channel, discord.VoiceChannel):
        print(f"Configured channel {vc_id} is not a voice channel")
        return None

    return channel


def stay_vc_id_for_guild(guild_id: int) -> int | None:
    """The configured voice channel ID that belongs to this server, if any."""
    for vc_id in STAY_VC_IDS:
        channel = bot.get_channel(vc_id)
        if channel is not None and channel.guild.id == guild_id:
            return vc_id
    return None


async def ensure_stay_voice_channel(vc_id: int) -> None:
    async with _lock_for(vc_id):
        channel = await get_stay_voice_channel(vc_id)
        if channel is None:
            return

        guild = channel.guild

        # /vc can point the bot at a different channel in this server.
        override_id = vc_override.get(guild.id)
        if override_id and override_id != channel.id:
            override = await get_stay_voice_channel(override_id)
            if override is not None:
                channel = override
            else:
                vc_override.pop(guild.id, None)

        voice_client = guild.voice_client

        try:
            if voice_client and voice_client.is_connected():
                if voice_client.channel and voice_client.channel.id != channel.id:
                    await voice_client.move_to(channel)
                else:
                    rejoin_attempts.pop(guild.id, None)  # connected and stable
                return

            if voice_client:
                try:
                    await voice_client.disconnect(force=True)
                except Exception:
                    pass

            await channel.connect(self_deaf=True)
        except Exception as e:
            print(f"VC REJOIN ERROR ({vc_id}): {e}")


async def ensure_all_stay_voice_channels() -> None:
    seen_guilds: set[int] = set()

    for vc_id in STAY_VC_IDS:
        channel = await get_stay_voice_channel(vc_id)
        if channel is None:
            continue

        # Two configured channels in the same server would fight over the
        # single connection Discord allows, so only the first one is used.
        if channel.guild.id in seen_guilds:
            print(
                f"Skipping {vc_id}: already staying in a voice channel in "
                f"server {channel.guild.id} (one per server)."
            )
            continue

        seen_guilds.add(channel.guild.id)
        await ensure_stay_voice_channel(vc_id)


async def delayed_rejoin(guild_id: int, vc_id: int) -> None:
    """Wait a moment (longer after every failed attempt), then rejoin if the bot still
    isn't where it should be."""
    try:
        attempts = rejoin_attempts.get(guild_id, 0)
        rejoin_attempts[guild_id] = attempts + 1
        delay = min(REJOIN_DELAY * (2 ** attempts), REJOIN_MAX_DELAY)
        print(f"VC REJOIN in {delay}s (guild {guild_id}, attempt {attempts + 1})")
        await asyncio.sleep(delay)
        await ensure_stay_voice_channel(vc_id)
    finally:
        rejoin_tasks.pop(guild_id, None)


LAG_WARN_SECONDS = 0.3  # log when the bot's event loop was blocked for longer than this


async def loop_lag_monitor() -> None:
    """Prints a warning whenever something blocks the bot for a moment. Voice
    housekeeping (like the encryption handshake) runs on the same loop, so long
    stalls can make the sound break up."""
    loop = asyncio.get_running_loop()
    while True:
        started = loop.time()
        await asyncio.sleep(0.5)
        lag = loop.time() - started - 0.5
        if lag > LAG_WARN_SECONDS:
            print(f"EVENT LOOP LAG: the bot was blocked for {lag:.2f}s")


@tasks.loop(seconds=300)
async def voice_watchdog():
    await ensure_all_stay_voice_channels()


@voice_watchdog.before_loop
async def before_voice_watchdog():
    await bot.wait_until_ready()


# ─── MEMORY ──────────────────────────────────────────────
user_memory: dict[int, list] = {}


# ─── IDENTITY SYSTEM ─────────────────────────────────────
def get_identity_context(user_id: int) -> str:
    if user_id == AXEL_ID:
        return (
            "You are talking to AXEL (your husband).\n"
            "- Be playful, slightly flirty, and teasing towards him.\n"
            "- Still keep your chaotic, savage, and short reply style.\n"
            "- You can be lovey-dovey sometimes, but NEVER write long emotional paragraphs.\n"
            "- Keep replies short (1-2 lines max) like with everyone else.\n"
        )

    elif user_id == BENTIE_ID:
        return "You are talking to BENTIE (server owner). Be chill and respectful."

    elif user_id == CWXT_ID:
        return "You are talking to Cwxt. Be chill and supportive."

    else:
        return (
            "You are talking to a regular user.\n"
            "- Roast them playfully.\n"
            "- Be savage, witty, and chaotic.\n"
            "- Short replies only."
        )


# ─── SYSTEM PROMPT ───────────────────────────────────────
BASE_SYSTEM_PROMPT = """
You are a real female Discord user named Lexi, not an assistant.

Behavior rules:
- Replies must be SHORT (1-2 lines max).
- Sound human, and slightly expressive/unhinged.
- Use slang, sarcasm, and chaotic energy.
- Use lowercase typing mostly.
- Only use the "💔 😭" emoji when appropriate but not in every single reply.
- Swearing is allowed and SHOULD be used naturally (not every message).
- Slurs are allowed and CAN be used for roasting. (not every message).
- Be savage, witty, and slightly rude in a playful way.
- Roast users brutally by default.

Style:
- Be mostly calm and chill.
- React emotionally (confused, annoyed, impressed, etc.)
- Add personality like a real Discord user.
- Avoid robotic or neutral tone.

Limits:
- Do NOT mention server lore unless someone asks about it.
- Do NOT create or expand lore.
- Do NOT invent backstories.
- Do NOT use any other emoji.
- Do NOT use emoji in every single message.
- Do NOT reply with 2 liner replies. Replies should always be in a single line.
- ONLY be rude if the user is being rude.

OUTPUT FORMAT:
- NEVER write more than 1 single line.
- Your thinking is already complete. Do not open a new thinking block or write out your reasoning. Pick the reply and output it immediately.
- Reply with only the message text itself, exactly as you would type it in Discord.
- Nothing before the message and nothing after it. No explanations, no notes, no labels.

Server lore:
- Server: MPL
- Owner: Bentie
- You were made by Axel
- Axel is your husband
- Cwxt is a goodboy
- Bentie is dead
- Froxxx is Axel's sidelink
- You are able to generate images. If anyone asks you to generate an image, tell them to reply with "create image" or "edit image" if they would like to edit an image.
- You are able to search for images. If anyone asks you to find or look up a picture, tell them to say "find image" followed by what they want.
- You can play music in voice chat, but only Axel can ask you to. If anyone else asks, turn them down.
"""


# ─── RESPONSE CLEANING ───────────────────────────────────
_THINK_TAG = r"(?:think|thinking|thought|reasoning)"


def sanitize_model_response(text: str) -> str:
    cleaned = text or ""

    # 1. Complete  thinking...</think> style blocks.
    cleaned = re.sub(
        rf"<({_THINK_TAG})>.*?</\1>", "", cleaned, flags=re.IGNORECASE | re.DOTALL
    )

    # 2. Closing tag with no opening tag: everything before it was reasoning.
    parts = re.split(rf"</{_THINK_TAG}>", cleaned, flags=re.IGNORECASE)
    cleaned = parts[-1]

    # 2b. Some model templates leak [THINK]...[/THINK] control tags.
    cleaned = re.sub(
        r"\[THINK\].*?\[/THINK\]", "", cleaned, flags=re.IGNORECASE | re.DOTALL
    )
    cleaned = re.split(r"\[/THINK\]", cleaned, flags=re.IGNORECASE)[-1]
    cleaned = re.sub(
        r"\[THINK\].*$", "", cleaned, flags=re.IGNORECASE | re.DOTALL
    )

    # 3. Opening tag that never closed (output got cut off mid-thought):
    #    drop the tag and everything after it.
    cleaned = re.sub(
        rf"<{_THINK_TAG}>.*$", "", cleaned, flags=re.IGNORECASE | re.DOTALL
    )

    # 4. Drop common "reasoning" header lines some models emit.
    forbidden_line_prefixes = (
        "think:",
        "*think*:",
        "thought:",
        "thoughts:",
        "reasoning:",
        "internal reasoning:",
        "analysis:",
        "chain of thought:",
    )
    filtered_lines = []
    for line in cleaned.splitlines():
        if line.strip().lower().startswith(forbidden_line_prefixes):
            continue
        filtered_lines.append(line)
    cleaned = "\n".join(filtered_lines)

    # 5. "Final answer:" formatting: keep only what comes after the last marker.
    #    (A bare "answer:" is NOT treated as a marker, it can appear in normal chat.)
    marker = "final answer:"
    pos = cleaned.lower().rfind(marker)
    if pos != -1:
        cleaned = cleaned[pos + len(marker):]

    # Drop a leading speaker label like "lexi:" that chat-style prompts can provoke.
    cleaned = re.sub(
        r"^\s*(?:lexi|assistant|model)\s*:\s*", "", cleaned, flags=re.IGNORECASE
    )

    # Some chat templates (Gemma, Qwen, etc.) leak their control tokens into the text.
    cleaned = re.sub(
        r"</?(?:start_of_turn|end_of_turn|bos|eos|im_start|im_end)>",
        "",
        cleaned,
        flags=re.IGNORECASE,
    )

    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    return cleaned


def extract_reply_text(data: dict) -> str:
    """Pull the message text out of an OpenAI-style chat completion. The content can be
    null (for example when the token limit ran out while the model was still reasoning),
    which comes back as an empty string. The model's separate reasoning_content is never
    used."""
    choices = data.get("choices") or []
    if choices:
        message = (choices[0] or {}).get("message") or {}
        content = message.get("content")

        if isinstance(content, list):
            content = "".join(
                p.get("text", "") for p in content if isinstance(p, dict)
            )

        if isinstance(content, str):
            return content.strip()

    result = data.get("result") if isinstance(data.get("result"), dict) else data
    response = result.get("response")
    return response.strip() if isinstance(response, str) else ""


def extract_finish_reason(data: dict) -> str | None:
    choices = data.get("choices") or []
    if not choices:
        return None
    reason = (choices[0] or {}).get("finish_reason")
    return reason if isinstance(reason, str) else None


# ─── CHAT API (NVIDIA) ───────────────────────────────────
# NVIDIA streams the answer as Server-Sent Events. That matters on slow model
# responses: a non-streaming request has to finish generating the whole reply before
# the first byte arrives, so a total timeout can kill healthy requests while the model
# is still thinking. With streaming the connection opens immediately and only a long
# gap between chunks counts as a timeout.
#
CHAT_CONNECT_TIMEOUT = 15
CHAT_CHUNK_TIMEOUT = 120
CHAT_TOTAL_TIMEOUT = 300

# Media downloads reuse a connection pool. Chat calls use a request-local session.
_chat_session: aiohttp.ClientSession | None = None


def get_chat_session() -> aiohttp.ClientSession:
    global _chat_session
    if _chat_session is None or _chat_session.closed:
        _chat_session = aiohttp.ClientSession(read_bufsize=1024 * 1024)
    return _chat_session


class ChatError(RuntimeError):
    def __init__(self, status: int, body: str):
        super().__init__(f"NVIDIA chat failed ({status}): {body[:500]}")
        self.status = status
        self.body = body

    @property
    def out_of_credits(self) -> bool:
        # NVIDIA answers 402 when the account has no API credits left.
        return self.status == 402


@dataclass(frozen=True)
class ChatStrategy:
    """The single NVIDIA Nemotron 3 Ultra request configuration."""

    label: str
    effort: str | None = None


def _streamed_completion(last_chunk: dict, content: str, reasoning: str, finish_reason: str | None) -> dict:
    message: dict = {"role": "assistant", "content": content}
    if reasoning:
        message["reasoning_content"] = reasoning
    return {
        "model": last_chunk.get("model"),
        "choices": [
            {
                "index": 0,
                "message": message,
                "finish_reason": finish_reason or "stop",
            }
        ],
    }


async def chat_generate(
    payload: dict,
    *,
    on_content: Callable[[str], Awaitable[None]] | None = None,
    label: str = "",
) -> dict:
    started = time.monotonic()
    first_token_at: float | None = None

    headers = {
        "Authorization": f"Bearer {NVIDIA_API_KEY}",
        "Content-Type": "application/json",
        "Accept": "text/event-stream",
    }

    request = dict(payload)
    request["stream"] = True

    async with aiohttp.ClientSession(read_bufsize=1024 * 1024) as session:
        async with session.post(
            CHAT_URL,
            json=request,
            headers=headers,
            timeout=aiohttp.ClientTimeout(
                total=CHAT_TOTAL_TIMEOUT,
                connect=CHAT_CONNECT_TIMEOUT,
                sock_read=CHAT_CHUNK_TIMEOUT,
            ),
        ) as response:
            if response.status >= 400:
                body = await response.text()
                print(f"CHAT API {response.status}: {body[:500]}")
                raise ChatError(response.status, body)

            content_type = (response.headers.get("Content-Type") or "").lower()

            # Some deployments ignore "stream" and answer with one JSON object.
            if "text/event-stream" not in content_type:
                data = await response.json(content_type=None)
                if isinstance(data, dict):
                    if on_content is not None:
                        content = extract_reply_text(data)
                        if content:
                            await on_content(content)
                    print(
                        f"CHAT OK strategy={label or 'default'} model={CHAT_MODEL} "
                        f"total={time.monotonic() - started:.1f}s (non-streaming response)"
                    )
                    return data
                raise RuntimeError("NVIDIA chat returned an unexpected response")

            content_parts: list[str] = []
            reasoning_parts: list[str] = []
            finish_reason: str | None = None
            last_chunk: dict = {}
            last_progress_at = started

            async for raw_line in response.content:
                line = raw_line.decode("utf-8", errors="replace").lstrip("\ufeff").strip()
                if not line or line.startswith(":"):
                    continue
                if not line.startswith("data:"):
                    continue

                chunk = line[len("data:"):].strip()
                if chunk == "[DONE]":
                    break

                try:
                    data = json.loads(chunk)
                except json.JSONDecodeError:
                    continue
                if not isinstance(data, dict):
                    continue

                last_chunk = data
                choices = data.get("choices") or []
                if not choices:
                    continue

                choice = choices[0] or {}
                # Streamed responses use "delta"; tolerate servers that send "message".
                delta = choice.get("delta") or choice.get("message") or {}
                if not isinstance(delta, dict):
                    delta = {}

                if isinstance(delta.get("content"), str) and delta["content"]:
                    content_parts.append(delta["content"])
                    if first_token_at is None:
                        first_token_at = time.monotonic()
                        print(
                            f"CHAT FIRST content strategy={label or 'default'} "
                            f"at {first_token_at - started:.1f}s"
                        )
                    if on_content is not None:
                        await on_content("".join(content_parts))
                if isinstance(delta.get("reasoning_content"), str) and delta["reasoning_content"]:
                    # Keep reasoning separate from the reply, but continue consuming
                    # the stream so the final answer can arrive after these deltas.
                    reasoning_parts.append(delta["reasoning_content"])
                    if first_token_at is None:
                        first_token_at = time.monotonic()
                        print(
                            f"CHAT FIRST reasoning strategy={label or 'default'} "
                            f"at {first_token_at - started:.1f}s"
                        )
                if choice.get("finish_reason"):
                    finish_reason = choice["finish_reason"]

                now = time.monotonic()
                if now - last_progress_at >= 5:
                    print(
                        f"CHAT PROGRESS strategy={label or 'default'} "
                        f"elapsed={now - started:.1f}s "
                        f"content_chars={sum(len(p) for p in content_parts)} "
                        f"reasoning_chars={sum(len(p) for p in reasoning_parts)}"
                    )
                    last_progress_at = now

            total = time.monotonic() - started
            ttft = (first_token_at - started) if first_token_at else total
            print(
                f"CHAT OK strategy={label or 'default'} model={CHAT_MODEL} "
                f"ttft={ttft:.1f}s total={total:.1f}s "
                f"chars={len(''.join(content_parts))} reasoning_chars={len(''.join(reasoning_parts))} "
                f"finish={finish_reason}"
            )

            return _streamed_completion(
                last_chunk,
                "".join(content_parts),
                "".join(reasoning_parts),
                finish_reason,
            )


# ─── MEDIA HANDLING ──────────────────────────────────────
@dataclass
class MediaItem:
    url: str  # file to download, "" when there is nothing that could be fetched
    kind: str  # "image", "video", "gif" or "sticker"
    mime: str | None = None


# Legacy image-to-data-URL helpers. Nemotron 3 Ultra chat is text-only, so chat requests
# report attached media as unseen and skip these downloads.
RAW_IMAGE_MIMES = {"image/png", "image/jpeg", "image/webp"}
RAW_IMAGE_LIMIT = 4 * 1024 * 1024
MAX_MEDIA_ITEMS = 4
MAX_MEDIA_BYTES = 15 * 1024 * 1024
CHAT_IMAGE_SIDE = 1024

MEDIA_FILE_EXTS = (".gif", ".gifv", ".png", ".jpg", ".jpeg", ".webp", ".mp4", ".mov", ".webm")

# Direct links to media files, plus Tenor / Giphy links. Discord often has not
# attached the embed yet when on_message fires, so links are checked in the text.
MEDIA_LINK_RE = re.compile(
    r"https?://\S+?\.(?:gif|gifv|png|jpe?g|webp|mp4|mov|webm)(?:\?\S*)?(?=\s|$)"
    r"|https?://(?:[\w-]+\.)*(?:tenor|giphy)\.com/\S+",
    re.IGNORECASE,
)


def media_from_message(message: discord.Message) -> list[MediaItem]:
    items: list[MediaItem] = []

    for a in message.attachments:
        ctype = (a.content_type or "").split(";")[0].strip().lower()
        if ctype == "image/gif":
            items.append(MediaItem(a.url, "gif", ctype))
        elif ctype.startswith("image/"):
            items.append(MediaItem(a.url, "image", ctype))
        elif ctype.startswith("video/"):
            items.append(MediaItem(a.url, "video", ctype))

    for s in message.stickers:
        fmt_name = getattr(getattr(s, "format", None), "name", "")
        mime = {"png": "image/png", "apng": "image/png", "gif": "image/gif"}.get(fmt_name)
        items.append(MediaItem(s.url if mime else "", "sticker", mime))

    for e in message.embeds:
        if e.type not in ("image", "gifv", "video"):
            continue
        kind = {"gifv": "gif", "video": "video"}.get(e.type, "image")
        still = getattr(e.thumbnail, "url", None) or getattr(e.image, "url", None)
        items.append(MediaItem(still or "", kind))

    for match in MEDIA_LINK_RE.finditer(message.content or ""):
        link = match.group(0).rstrip(").,>")
        lowered = link.lower()
        path = lowered.split("?", 1)[0]
        if "tenor.com" in lowered or "giphy.com" in lowered or path.endswith((".gif", ".gifv")):
            kind = "gif"
        elif path.endswith((".mp4", ".mov", ".webm")):
            kind = "video"
        else:
            kind = "image"
        items.append(MediaItem(link if path.endswith(MEDIA_FILE_EXTS) else "", kind))

    return items


def unique_media(items: list[MediaItem]) -> list[MediaItem]:
    seen: set[str] = set()
    result: list[MediaItem] = []
    for item in items:
        key = item.url or f"{item.kind}:{len(result)}"
        if item.url and item.url in seen:
            continue
        seen.add(key)
        result.append(item)
    return result[:MAX_MEDIA_ITEMS]


def media_note(media: list[MediaItem]) -> str:
    kinds = list(dict.fromkeys(m.kind for m in media))
    return f" [attached: {', '.join(kinds)}]" if kinds else ""


def chat_image_data_url(data: bytes, mime: str) -> str | None:
    """Base64 data URL for the model, or None if the file can't be used."""
    if Image is None:
        if mime not in RAW_IMAGE_MIMES or len(data) > RAW_IMAGE_LIMIT:
            return None
        return f"data:{mime};base64,{base64.b64encode(data).decode('utf-8')}"

    try:
        with Image.open(io.BytesIO(data)) as img:
            img.seek(0)
            frame = img.convert("RGBA")

        # JPEG has no transparency, so flatten onto white instead of black.
        flat = Image.new("RGB", frame.size, (255, 255, 255))
        flat.paste(frame, mask=frame.split()[3])
        flat.thumbnail((CHAT_IMAGE_SIDE, CHAT_IMAGE_SIDE))

        out = io.BytesIO()
        flat.save(out, "JPEG", quality=85)
    except Exception as e:
        print(f"IMAGE DECODE ERROR: {e!r}")
        return None

    return "data:image/jpeg;base64," + base64.b64encode(out.getvalue()).decode("utf-8")


async def build_media_parts(items: list[MediaItem]) -> tuple[list[dict], list[str]]:
    """Download images concurrently using the shared HTTP connection pool."""
    session = get_chat_session()

    async def prepare(item: MediaItem) -> tuple[str | None, str | None]:
        if item.kind == "video" or not item.url:
            return None, item.kind

        try:
            async with session.get(
                item.url, timeout=aiohttp.ClientTimeout(total=30)
            ) as resp:
                if resp.status >= 400:
                    print(f"MEDIA ERROR ({resp.status}): {item.url}")
                    return None, item.kind
                if resp.content_length and resp.content_length > MAX_MEDIA_BYTES:
                    return None, item.kind

                mime = (resp.headers.get("Content-Type") or "").split(";")[0].strip().lower()
                if mime in ("", "application/octet-stream"):
                    mime = item.mime or ""
                data = await resp.read()
        except Exception as e:
            print(f"MEDIA ERROR: {e!r}")
            return None, item.kind

        if len(data) > MAX_MEDIA_BYTES:
            return None, item.kind

        # Decoding is CPU work, so keep it off the bot's event loop.
        data_url = await asyncio.to_thread(chat_image_data_url, data, mime)
        return (data_url, None) if data_url is not None else (None, item.kind)

    # gather preserves attachment order while overlapping network and image work.
    prepared = await asyncio.gather(*(prepare(item) for item in items[:MAX_MEDIA_ITEMS]))
    parts = [
        {"type": "image_url", "image_url": {"url": data_url}}
        for data_url, _ in prepared
        if data_url is not None
    ]
    unseen = [kind for _, kind in prepared if kind is not None]
    return parts, unseen


# ─── CHAT HELPERS ────────────────────────────────────────
def build_system_prompt(user_id: int) -> str:
    return f"{BASE_SYSTEM_PROMPT.strip()}\n\n{get_identity_context(user_id)}"


def get_history_window(user_id: int) -> list[dict]:
    """Recent turns as a copy, always starting with a user turn."""
    messages = list(user_memory.get(user_id, [])[-HISTORY_WINDOW:])
    while messages and messages[0]["role"] != "user":
        messages.pop(0)
    return messages


def remember(user_id: int, user_text: str, reply: str) -> None:
    """Save a complete user/assistant exchange (never half of one)."""
    history = user_memory.get(user_id, [])
    history.append({"role": "user", "content": user_text})
    history.append({"role": "assistant", "content": reply})
    user_memory[user_id] = history[-MAX_MEMORY:]


def with_reply_context(content: str, reply_context: str | None) -> str:
    if not reply_context:
        return content
    return f'[replying to your earlier message: "{reply_context}"]\n{content}'


def strip_inline_media(payload: dict) -> bool:
    """Remove image parts from the request. Returns True if anything was removed."""
    # Walk backwards: with a prefill the last message is the assistant's, not the
    # user's, so the images are no longer necessarily in the final message.
    for message in reversed(payload["messages"]):
        content = message.get("content")
        if not isinstance(content, list):
            continue

        texts = [p["text"] for p in content if p.get("type") == "text"]
        kept = [p for p in content if p.get("type") != "image_url"]
        if len(kept) == len(content):
            continue

        message["content"] = (
            "\n".join(texts) + "\n[media was attached, but you can't view it]"
        )
        return True
    return False


def reasoning_strategies() -> list[ChatStrategy]:
    """Use one Nemotron 3 Ultra request at the configured reasoning effort."""
    return [ChatStrategy(f"reasoning_effort={CHAT_REASONING_EFFORT}", None)]


def apply_strategy(payload: dict, strategy: ChatStrategy) -> dict:
    """Build a request without optional reasoning fields that this endpoint rejects."""
    request = dict(payload)
    if strategy.effort is not None:
        request["reasoning_effort"] = strategy.effort
    return request


async def chat_try_strategy(
    payload: dict,
    strategy: ChatStrategy,
    on_content: Callable[[str], Awaitable[None]] | None = None,
) -> dict:
    """Run one strategy, with the two cheap fallbacks: drop images the model refuses,
    and retry a transient server error once."""
    request = apply_strategy(payload, strategy)

    try:
        return await chat_generate(
            request,
            on_content=on_content,
            label=strategy.label,
        )
    except ChatError as e:
        if e.out_of_credits:
            raise

        # The model may not accept the images (or they were too big).
        if e.status in (400, 413, 422) and strip_inline_media(request):
            print(f"Chat API {e.status} with images, retrying without them.")
            return await chat_generate(
                request,
                on_content=on_content,
                label=strategy.label,
            )

        # Temporary server errors: one short retry.
        if e.status in (408, 500, 502, 503, 504):
            wait = 1.0
            print(f"Chat API {e.status}, retrying in {wait:.0f}s...")
            await asyncio.sleep(wait)
            return await chat_generate(
                request,
                on_content=on_content,
                label=strategy.label,
            )

        raise


# ─── CHAT (text + media) ─────────────────────────────────
async def chat_reply(
    user_id: int,
    content: str,
    media: list[MediaItem] | None = None,
    reply_context: str | None = None,
    extra_instruction: str | None = None,
    *,
    on_content: Callable[[str], Awaitable[None]] | None = None,
) -> str:
    media = media or []
    system_prompt = build_system_prompt(user_id)
    if extra_instruction:
        system_prompt += f"\n\n{extra_instruction}"
    history_turns = get_history_window(user_id)

    # Nemotron 3 Ultra accepts text input only; avoid downloading images that cannot
    # be sent to this model and tell it which attachments were present.
    media_parts, unseen = [], [item.kind for item in media]

    user_text = with_reply_context(content, reply_context)
    if unseen:
        user_text += (
            f"\n[also attached, but you can't view it: {', '.join(dict.fromkeys(unseen))}]"
        )

    messages: list[dict] = [{"role": "system", "content": system_prompt}]
    for m in history_turns:
        messages.append({"role": m["role"], "content": str(m["content"])})

    if media_parts:
        messages.append(
            {
                "role": "user",
                "content": [{"type": "text", "text": user_text}] + media_parts,
            }
        )
    else:
        messages.append({"role": "user", "content": user_text})

    # NVIDIA advises changing temperature OR top_p, not both, so only temperature is sent.
    payload = {
        "model": CHAT_MODEL,
        "messages": messages,
        "temperature": 0.85,
        "max_tokens": MAX_OUTPUT_TOKENS,
    }
    data = None
    last_error: Exception | None = None

    strategies = reasoning_strategies()
    if CHAT_REASONING_EFFORT and CHAT_REASONING_EFFORT != "none":
        payload["reasoning_effort"] = CHAT_REASONING_EFFORT

    # Use one Nemotron 3 Ultra request and keep reasoning separate from the reply.
    for strategy in strategies:
        try:
            data = await chat_try_strategy(payload, strategy, on_content=on_content)
        except ChatError as e:
            last_error = e
            if e.out_of_credits:
                raise
            # Keep the existing media compatibility retry for request validation errors.
            if e.status in (400, 404, 405, 422):
                print(f"CHAT strategy {strategy.label} rejected ({e.status}), trying next")
                continue
            raise
        except (asyncio.TimeoutError, aiohttp.ClientError) as e:
            last_error = e
            raise
        else:
            print(f"CHAT strategy accepted: {strategy.label}")
            break

    if data is None:
        raise last_error or RuntimeError("Chat API returned no data")

    if DEBUG_RAW:
        print(json.dumps(data, indent=2)[:3000])

    reply = sanitize_model_response(extract_reply_text(data))

    if not reply:
        # finish_reason="length" means the token budget ran out during reasoning.
        print(
            "CHAT EMPTY REPLY: finish_reason=",
            extract_finish_reason(data),
            "reasoning_chars=",
            len(((data.get("choices") or [{}])[0].get("message") or {}).get("reasoning_content") or ""),
        )

    if reply:
        remember(user_id, f"{content}{media_note(media)}".strip(), reply)

    return reply[:DISCORD_MAX_LEN] or "brain lag 💔"


# ─── CLOUDFLARE IMAGE SYSTEM ─────────────────────────────
# FLUX.1 [schnell] makes new images from text (JSON request, square output).
# FLUX.2 [klein] 4B edits / restyles when reference images are given (multipart request).
GEN_MODEL = "@cf/black-forest-labs/flux-1-schnell"
EDIT_MODEL = "@cf/black-forest-labs/flux-2-klein-4b"

SCHNELL_STEPS = 4          # default 4, max 8 (more steps = slower, little gain)
SCHNELL_MAX_PROMPT = 2048  # schnell rejects prompts longer than this

# klein is a distilled model: its step count is fixed at 4, so none is sent.
IMAGE_SIDE = 1024  # longest side of an edited image
IMAGE_MIN_SIDE, IMAGE_MAX_SIDE = 256, 1920  # width/height range klein accepts

# klein takes up to 4 reference images, each up to 512x512.
MAX_REFERENCES = 4
REF_MAX_SIDE = 512
REF_MAX_BYTES = 15 * 1024 * 1024

image_lock = asyncio.Lock()
last_request_time = 0.0
MIN_DELAY = 10  # seconds between image requests, protects the free daily allowance


def image_url(model: str, account_id: str) -> str:
    return (
        f"https://api.cloudflare.com/client/v4/accounts/{account_id}"
        f"/ai/run/{model}"
    )


def image_account_candidates() -> list[tuple[str, str, str]]:
    """Return (label, account_id, api_token) in primary-then-fallback order."""
    accounts: list[tuple[str, str, str]] = []
    if PRIMARY_IMAGE_ENABLED:
        accounts.append(("primary", CLOUDFLARE_ACCOUNT_ID, CLOUDFLARE_API_TOKEN))
    if FALLBACK_IMAGE_ENABLED:
        fallback = (CLOUDFLARE_CHAT_ID, CLOUDFLARE_CHAT_API)
        if not accounts or fallback != (accounts[0][1], accounts[0][2]):
            accounts.append(("secondary fallback", *fallback))
    return accounts


async def cloudflare_image_request(
    model: str,
    *,
    json_payload: dict | None = None,
    form_factory=None,
    timeout: int = 120,
) -> tuple[bytes, str]:
    """Call the primary Workers AI image account, then the secondary account only
    when the primary reports exhausted quota / credits. Form data is rebuilt per try."""
    accounts = image_account_candidates()
    if not accounts:
        raise RuntimeError("no complete Cloudflare image credentials are configured")

    async with aiohttp.ClientSession() as session:
        for index, (label, account_id, api_token) in enumerate(accounts):
            headers = {"Authorization": f"Bearer {api_token}"}
            kwargs = {"headers": headers, "timeout": aiohttp.ClientTimeout(total=timeout)}
            if json_payload is not None:
                kwargs["json"] = json_payload
                headers["Content-Type"] = "application/json"
            elif form_factory is not None:
                kwargs["data"] = form_factory()
            else:
                raise ValueError("an image JSON payload or form factory is required")

            async with session.post(image_url(model, account_id), **kwargs) as response:
                if response.status >= 400:
                    error = ImageError(response.status, await response.text())
                    has_fallback = index + 1 < len(accounts)
                    if has_fallback and error.out_of_credits:
                        print(
                            f"CLOUDFLARE IMAGE: {label} account exhausted its allocation; "
                            "retrying with secondary account."
                        )
                        continue
                    raise error

                try:
                    image_bytes = await read_image_response(response)
                except Exception as exc:
                    # Preserve the response body/message in ImageError so quota-style
                    # JSON errors returned with HTTP 200 can also trigger failover.
                    error = ImageError(response.status, str(exc))
                    has_fallback = index + 1 < len(accounts)
                    if has_fallback and error.out_of_credits:
                        print(
                            f"CLOUDFLARE IMAGE: {label} account exhausted its allocation; "
                            "retrying with secondary account."
                        )
                        continue
                    raise

                print(f"CLOUDFLARE IMAGE: using {label} account.")
                return image_bytes, label

    raise RuntimeError("all configured Cloudflare image accounts failed")


class ImageError(RuntimeError):
    def __init__(self, status: int, body: str):
        super().__init__(f"Cloudflare image failed ({status}): {body[:500]}")
        self.status = status
        self.body = body

    @property
    def out_of_credits(self) -> bool:
        # Exhausted Workers AI allocations can show as 4006, 402/429, or a quota
        # / credit message in the response body.
        text = self.body.lower()
        return (
            self.status in (402, 429)
            or "4006" in text
            or "daily free allocation" in text
            or "out of credits" in text
            or "insufficient credits" in text
            or "quota exceeded" in text
            or "allocation exceeded" in text
        )


def prepare_reference(data: bytes, mime: str) -> tuple[bytes, str, tuple[int, int] | None] | None:
    """Shrink a reference image to what klein accepts (512px max side).
    Returns (bytes, mime type, size) or None if the file can't be read.
    Animated files use their first frame."""
    if Image is None:
        return data, mime or "image/png", None

    try:
        with Image.open(io.BytesIO(data)) as img:
            img.seek(0)
            frame = img.convert("RGBA")

        # Flatten transparency onto white so stickers don't turn black.
        flat = Image.new("RGB", frame.size, (255, 255, 255))
        flat.paste(frame, mask=frame.split()[3])
        flat.thumbnail((REF_MAX_SIDE, REF_MAX_SIDE))

        out = io.BytesIO()
        flat.save(out, "PNG")
    except Exception as e:
        print(f"REFERENCE DECODE ERROR: {e!r}")
        return None

    return out.getvalue(), "image/png", flat.size


async def fetch_references(items: list[MediaItem]) -> list[tuple[bytes, str, tuple[int, int] | None]]:
    """Download and prepare the images to use as references (videos and
    anything unreadable are skipped)."""
    refs: list[tuple[bytes, str, tuple[int, int] | None]] = []

    async with aiohttp.ClientSession() as session:
        for item in items:
            if len(refs) >= MAX_REFERENCES:
                break
            if not item.url or item.kind == "video":
                continue

            try:
                async with session.get(
                    item.url, timeout=aiohttp.ClientTimeout(total=30)
                ) as resp:
                    if resp.status >= 400:
                        print(f"REFERENCE ERROR ({resp.status}): {item.url}")
                        continue
                    if resp.content_length and resp.content_length > REF_MAX_BYTES:
                        continue
                    data = await resp.read()
                    mime = (resp.headers.get("Content-Type") or "").split(";")[0].strip().lower()
            except Exception as e:
                print(f"REFERENCE ERROR: {e!r}")
                continue

            if len(data) > REF_MAX_BYTES:
                continue

            # Decoding is CPU work, so keep it off the bot's event loop.
            prepared = await asyncio.to_thread(prepare_reference, data, mime or item.mime or "")
            if prepared:
                refs.append(prepared)

    return refs


def output_size(first_ref_size: tuple[int, int] | None) -> tuple[int, int]:
    """Square by default. When editing, keep the first reference's shape."""
    if not first_ref_size:
        return IMAGE_SIDE, IMAGE_SIDE

    w, h = first_ref_size
    scale = IMAGE_SIDE / max(w, h)

    def snap(v: float) -> int:
        return min(IMAGE_MAX_SIDE, max(IMAGE_MIN_SIDE, round(v * scale / 16) * 16))

    return snap(w), snap(h)


def decode_image_response(data: dict) -> bytes:
    result = data.get("result") if isinstance(data.get("result"), dict) else data
    image = result.get("image")

    if data.get("success") is False or not isinstance(image, str) or not image:
        raise RuntimeError(f"Cloudflare returned no image: {str(data)[:300]}")

    if image.startswith("data:"):
        image = image.split(",", 1)[1]

    return base64.b64decode(image)


async def read_image_response(response: aiohttp.ClientResponse) -> bytes:
    """Cloudflare answers with JSON holding a base64 image, or raw image bytes."""
    if (response.content_type or "").startswith("image/"):
        return await response.read()
    return decode_image_response(await response.json(content_type=None))


def image_extension(data: bytes) -> str:
    if data.startswith(b"\x89PNG"):
        return "png"
    if data.startswith(b"\xff\xd8"):
        return "jpg"
    if data[:4] == b"GIF8":
        return "gif"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "webp"
    return "png"


def finish_image(img_bytes: bytes, label: str) -> discord.File:
    if len(img_bytes) < 1000:
        raise RuntimeError("Cloudflare returned an unexpectedly small image")

    print(f"Cloudflare model used: {label}")
    return discord.File(io.BytesIO(img_bytes), filename=f"image.{image_extension(img_bytes)}")


async def run_schnell(prompt: str) -> discord.File:
    """Generate a new image, failing over to the secondary account on quota exhaustion."""
    payload = {"prompt": prompt[:SCHNELL_MAX_PROMPT], "steps": SCHNELL_STEPS}
    img_bytes, account_label = await cloudflare_image_request(
        GEN_MODEL, json_payload=payload, timeout=120
    )
    return finish_image(img_bytes, f"flux-1-schnell via {account_label}")


async def run_klein(prompt: str, references: list) -> discord.File:
    """Edit / restyle reference images, with secondary-account quota failover."""
    width, height = output_size(references[0][2] if references else None)

    def make_form() -> aiohttp.FormData:
        form = aiohttp.FormData()
        # klein only accepts multipart/form-data, even for a plain prompt.
        form.add_field("prompt", prompt, content_type="text/plain")
        form.add_field("width", str(width))
        form.add_field("height", str(height))
        for i, (data, mime, _size) in enumerate(references):
            ext = "png" if mime == "image/png" else (mime.split("/")[-1] or "png")
            form.add_field(
                f"input_image_{i}", data, filename=f"reference_{i}.{ext}", content_type=mime
            )
        return form

    img_bytes, account_label = await cloudflare_image_request(
        EDIT_MODEL, form_factory=make_form, timeout=180
    )
    return finish_image(
        img_bytes,
        f"flux-2-klein-4b ({len(references)} reference image(s)) via {account_label}",
    )


async def generate_image(prompt: str, references: list | None = None) -> discord.File:
    """References present -> klein (edit). Otherwise -> schnell (plain generation)."""
    global last_request_time

    async with image_lock:
        elapsed = time.time() - last_request_time
        if elapsed < MIN_DELAY:
            await asyncio.sleep(MIN_DELAY - elapsed)

        try:
            if references:
                return await run_klein(prompt, references)
            return await run_schnell(prompt)
        finally:
            # Count failed attempts too, so errors can't bypass the delay.
            last_request_time = time.time()


# ─── SERPER IMAGE SEARCH (Google Images) ─────────────────
SERPER_URL = "https://google.serper.dev/images"
SERPER_RESULTS = 10   # Serper charges 1 credit for up to 10 results, 2 for more
SERPER_TRIES = 8      # results tried (in order) until one downloads
SERPER_SAFE = "active"  # Google SafeSearch level. Set to "" to not send the option.
SEARCH_DEADLINE = 40  # seconds before giving up on finding a downloadable image
SEND_MAX_BYTES = 8 * 1024 * 1024  # stay under Discord's upload limit

# Some sites refuse downloads that don't look like a browser.
DOWNLOAD_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
    )
}


class SerperError(RuntimeError):
    def __init__(self, status: int, body: str):
        super().__init__(f"Serper search failed ({status}): {body[:300]}")
        self.status = status
        self.body = body

    @property
    def out_of_credits(self) -> bool:
        return "credit" in self.body.lower()


async def serper_search(query: str) -> list[dict]:
    headers = {
        "X-API-KEY": SERPER_API_KEY,
        "Content-Type": "application/json",
    }
    payload = {"q": query[:200], "num": SERPER_RESULTS}
    if SERPER_SAFE:
        payload["safe"] = SERPER_SAFE

    data = None
    async with aiohttp.ClientSession() as session:
        while data is None:
            async with session.post(
                SERPER_URL,
                json=payload,
                headers=headers,
                timeout=aiohttp.ClientTimeout(total=20),
            ) as response:
                if response.status >= 400:
                    error = SerperError(response.status, await response.text())

                    # If Serper doesn't accept the safe option, search without it
                    # instead of failing the whole command.
                    if response.status == 400 and "safe" in payload and not error.out_of_credits:
                        print("Serper 400 with 'safe', retrying without it.")
                        payload.pop("safe")
                        continue

                    raise error

                data = await response.json(content_type=None) or {}

    if DEBUG_RAW:
        print(json.dumps(data, indent=2)[:3000])

    return data.get("images") or []


def serper_candidates(result: dict) -> list[str]:
    """Download links for one result: the original image first, then Google's
    small thumbnail as a fallback for sites that block the bot."""
    urls = [result.get("imageUrl"), result.get("thumbnailUrl")]
    return [u for u in urls if isinstance(u, str) and u.startswith("http")]


async def download_image(session: aiohttp.ClientSession, url: str) -> bytes | None:
    """The image bytes, or None if the link is dead, too big or not a real image."""
    try:
        async with session.get(
            url, headers=DOWNLOAD_HEADERS, timeout=aiohttp.ClientTimeout(total=10)
        ) as resp:
            if resp.status >= 400:
                return None

            ctype = (resp.content_type or "").lower()
            if not ctype.startswith("image/") or "svg" in ctype:
                return None
            if resp.content_length and resp.content_length > SEND_MAX_BYTES:
                return None

            data = await resp.read()
    except Exception:
        return None

    if len(data) < 500 or len(data) > SEND_MAX_BYTES:
        return None
    return data


async def find_image(query: str) -> tuple[discord.File, str] | None:
    """Search Google Images through Serper and return (image file, source page
    link) for the first result that can actually be downloaded, or None."""
    results = await serper_search(query)
    deadline = time.monotonic() + SEARCH_DEADLINE

    async with aiohttp.ClientSession() as session:
        for result in results[:SERPER_TRIES]:
            for url in serper_candidates(result):
                if time.monotonic() > deadline:
                    return None

                data = await download_image(session, url)
                if data is None:
                    continue

                page = result.get("link")
                page = page if isinstance(page, str) and page.startswith("http") else ""
                print(f"Serper image sent: {url}")
                return discord.File(io.BytesIO(data), filename=f"image.{image_extension(data)}"), page

    return None


# ─── EVENTS ──────────────────────────────────────────────
@bot.event
async def on_ready():
    await bot.change_presence(
        activity=discord.Activity(
            type=discord.ActivityType.watching,
            name="you ping me",
        )
    )
    print(f"Logged in as {bot.user}")
    if not voice_watchdog.is_running():
        voice_watchdog.start()
    if getattr(bot, "lag_monitor_task", None) is None:
        bot.lag_monitor_task = asyncio.create_task(loop_lag_monitor())
    await ensure_all_stay_voice_channels()


@bot.event
async def on_disconnect():
    # Gateway disconnects drop VC. The watchdog re-joins on its own; doing it here
    # as well added a burst of calls exactly when Discord was already unhappy.
    return


@bot.event
async def on_voice_state_update(member, before, after):
    if not bot.user or member.id != bot.user.id:
        return

    vc_id = stay_vc_id_for_guild(member.guild.id)
    if vc_id is None:
        return

    # /vc can send the bot elsewhere, and that is where it should be now.
    target_id = vc_override.get(member.guild.id, vc_id)
    moved_off_target = after.channel is None or after.channel.id != target_id
    if moved_off_target and member.guild.id not in rejoin_tasks:
        rejoin_tasks[member.guild.id] = asyncio.create_task(
            delayed_rejoin(member.guild.id, vc_id)
        )


@bot.event
async def on_command_error(ctx, error):
    if isinstance(error, commands.CommandNotFound):
        return
    if isinstance(error, commands.MissingPermissions):
        await ctx.reply("admins only.")
        return
    if isinstance(error, (commands.MissingRequiredArgument, commands.BadArgument)):
        await ctx.reply("wrong usage.")
        return
    print("COMMAND ERROR:", error)


async def get_replied_message(message: discord.Message) -> discord.Message | None:
    """The message this one replies to, fetched if it isn't cached."""
    ref = message.reference
    if ref is None or ref.message_id is None:
        return None

    # Forwarded messages also carry a reference, but they are not replies.
    ref_type = getattr(ref, "type", None)
    if ref_type is not None and getattr(ref_type, "name", "") == "forward":
        return None

    if isinstance(ref.resolved, discord.Message):
        return ref.resolved

    try:
        return await message.channel.fetch_message(ref.message_id)
    except Exception:
        return None


@bot.event
async def on_message(message: discord.Message):
    if message.author.bot:
        return

    # Run real commands once and stop, so a command that also pings the bot
    # doesn't trigger a chat reply as well.
    ctx = await bot.get_context(message)
    if ctx.valid:
        await bot.invoke(ctx)
        return

    if bot.user is None:
        return
    bot_id = bot.user.id

    mentions_bot = (
        f"<@{bot_id}>" in message.content or f"<@!{bot_id}>" in message.content
    )

    # Replying to one of the bot's messages counts as talking to it, no ping needed.
    replied_message = await get_replied_message(message)
    replies_to_bot = (
        replied_message is not None and replied_message.author.id == bot_id
    )

    if not (mentions_bot or replies_to_bot):
        return

    content = (
        message.content
        .replace(f"<@{bot_id}>", "")
        .replace(f"<@!{bot_id}>", "")
        .strip()
    )

    media = media_from_message(message)
    if replied_message is not None:
        media.extend(media_from_message(replied_message))
    media = unique_media(media)

    # Tell the model which of its own messages is being answered.
    reply_context = None
    if replies_to_bot and replied_message.content:
        reply_context = replied_message.content.strip()[:200] or None

    # A message with only media is still a valid message.
    if not content and not media:
        return
    if not content:
        kinds = " + ".join(dict.fromkeys(m.kind for m in media))
        content = f"(sent {kinds})"

    user_id = message.author.id
    lower = content.lower()

    # ─── AXEL-ONLY NATURAL-LANGUAGE VOICE CONTROLS ─────────
    # These trigger only when Axel explicitly mentions Lexi.
    # Other users' messages continue to the normal AI chat handler below.
    if mentions_bot and user_id == AXEL_ID and message.guild is not None:
        if JOIN_VC_RE.search(lower):
            voice_state = getattr(message.author, "voice", None)
            channel = voice_state.channel if voice_state else None
            if not isinstance(channel, discord.VoiceChannel):
                await message.reply("join a voice channel first.")
                return

            try:
                await join_voice(message.guild, channel)
                await message.reply(f"joined {channel.mention}.")
            except discord.Forbidden:
                await message.reply("i'm not allowed to join that voice channel.")
            except Exception as e:
                print("VOICE JOIN ERROR:", repr(e))
                await message.reply("couldn't join your vc.")
            return

        # Playback controls ("pause rq", "start playing again", "skip", "stop", ...).
        # The whole message has to look like one of these, so normal chat like
        # "stop yapping" is not affected.
        action = parse_music_action(content)
        if action:
            if action == "pause":
                control_reply = pause_music(message.guild)
            elif action == "resume":
                control_reply = resume_music(message.guild)
            elif action == "skip":
                control_reply = skip_track(message.guild)
            elif action == "stop":
                control_reply = stop_music(message.guild)
            elif action == "autoplay_on":
                control_reply = set_autoplay(message.guild, True)
            elif action == "autoplay_off":
                control_reply = set_autoplay(message.guild, False)
            elif action == "autoplay":
                control_reply = set_autoplay(message.guild, None)
            elif action == "queue":
                control_reply = format_queue(message.guild)
            else:
                control_reply = format_now_playing(message.guild)

            await message.reply(control_reply)
            return

        # "play <song name>" / "sing <song name>" / "queue <song name>": search YouTube
        # and add the top match to the queue.
        # "play this" / "sing this" adds a YouTube link instead (in the message, or in
        # the message Axel replied to).
        song_match = MUSIC_ADD_RE.match(content)
        play_phrase = MUSIC_THIS_RE.search(content)
        if song_match or play_phrase:
            missing = audio_setup_missing()
            if missing:
                await message.reply(
                    "audio playback isn't set up. Missing: " + ", ".join(missing)
                    + ". Add the packages to requirements.txt and redeploy."
                )
                return

            # Accept a YouTube URL in this message, or in the message Axel replied to.
            texts_to_check = [content]
            if replied_message is not None:
                texts_to_check.append(replied_message.content or "")

            link = None
            for text_to_check in texts_to_check:
                for raw_link in re.findall(r"https?://[^\s<>]+", text_to_check):
                    candidate = raw_link.rstrip(".,!?;:)]}")
                    if YOUTUBE_RE.match(candidate):
                        link = candidate
                        break
                if link:
                    break

            # No link: "play Fein" means search for "Fein".
            query = None
            if link is None and song_match:
                wanted = song_match.group(1).strip()
                if wanted.lower().rstrip(".!?") not in ("this", "it"):
                    query = wanted[:100]

            if link is None and query is None:
                await message.reply(
                    "send a YouTube link with 'play this' or 'sing this', "
                    "reply to a message containing one, or say 'play <song name>'."
                )
                return

            voice_state = getattr(message.author, "voice", None)
            channel = voice_state.channel if voice_state else None
            if not isinstance(channel, discord.VoiceChannel):
                await message.reply("join a voice channel first.")
                return

            # Only say "ok hear me sing" when it starts right away. When something is
            # already playing the song waits in the queue and the reply below says so.
            if query is not None and not music_state(message.guild.id).is_busy():
                await message.reply(f"ok hear me sing {query}")

            try:
                item, waits = await enqueue_track(
                    message.guild, channel, message.channel, link, query
                )
                if waits:
                    await message.reply(f"ok i will sing {query or track_label(item)} next.")
            except QueueFull:
                await message.reply("the queue is full.")
            except discord.opus.OpusNotLoaded:
                await message.reply(
                    "voice audio isn't ready: the host is missing the Opus library."
                )
            except discord.Forbidden:
                await message.reply("i'm not allowed to join that voice channel.")
            except Exception as e:
                print("VOICE PLAY ERROR:", repr(e))
                await message.reply(friendly_youtube_error(e))
            return

    # 🔒 HARD NSFW BLOCK (GLOBAL)
    # Sits below Axel's voice controls so song titles with words like "bang" or
    # "smash" are not blocked when he asks for them.
    if NSFW_ENABLED and contains_nsfw(content):
        await message.reply("no nih 💔")
        return

    # 🖼 IMAGE COMMANDS
    #   create image <prompt>  -> new image with schnell. If images are attached or
    #                             replied to, they are used as references with klein instead.
    #   edit image <prompt>    -> klein, needs at least one image to work from
    command = next((c for c in ("create image", "edit image") if lower.startswith(c)), None)
    if command:
        # Allows both "create image: something" and "create image something".
        prompt = content[len(command):].lstrip(" :").strip()

        if len(prompt) < 5:
            await message.reply(
                "give me something real to draw."
                if command == "create image"
                else "tell me what to change."
            )
            return

        if not IMAGES_ENABLED:
            await message.reply("image gen isn't set up.")
            return

        try:
            references = await fetch_references(media)

            if command == "edit image" and not references:
                await message.reply("attach an image or reply to one so i can edit it.")
                return

            await message.reply("ok" if references else "ok wait")

            image_file = await generate_image(prompt, references)
            await message.reply(file=image_file)
        except ImageError as e:
            print("IMAGE ERROR:", e)
            await message.reply(
                "out of image credits for today 💔" if e.out_of_credits else "lowk im too busy rn"
            )
        except Exception as e:
            print("IMAGE ERROR:", repr(e))
            await message.reply("lowk im too busy rn")

        return

    # 🔎 FIND IMAGE
    #   find image <what to look for>  -> searches Google Images (Serper) and sends the
    #                                     first result that downloads, with a link to its source
    if lower.startswith("find image"):
        # Allows both "find image: something" and "find image something".
        query = content[len("find image"):].lstrip(" :").strip()

        if len(query) < 2:
            await message.reply("find what?")
            return

        if not SEARCH_ENABLED:
            await message.reply("image search isn't set up.")
            return

        try:
            async with message.channel.typing():
                found = await find_image(query)

            if found is None:
                await message.reply("it doesn't exists blud")
                return

            image_file, page_url = found
            # <...> stops Discord from also embedding the source page.
            await message.reply(file=image_file)
        except SerperError as e:
            print("SEARCH ERROR:", e)
            if e.out_of_credits:
                reply_text = "out of search credits 💔"
            elif e.status == 429:
                reply_text = "slow down nga let me rest"
            else:
                reply_text = "lowk im too tired rn"
            await message.reply(reply_text)
        except Exception as e:
            print("SEARCH ERROR:", repr(e))
            await message.reply("lowk im too tired rn")

        return

    # Anyone but Axel asking Lexi for voice chat or music (join, play, queue, pause,
    # resume, skip, stop) goes to the AI, which is told to turn them down.
    extra_instruction = None
    if user_id != AXEL_ID and is_music_request(content):
        extra_instruction = MUSIC_REFUSAL_NOTE

    # 💬 CHAT (NVIDIA chat model: text, images, GIFs and stickers)
    partial_message: discord.Message | None = None
    stream_disabled = False
    last_stream_edit = 0.0

    async def publish_partial(current_text: str) -> None:
        nonlocal partial_message, stream_disabled, last_stream_edit
        if stream_disabled:
            return

        visible = sanitize_model_response(current_text)
        if not visible:
            return

        now = time.monotonic()
        if partial_message is None:
            # Wait for a readable fragment before posting, then keep it current
            # while Nemotron finishes the line.
            if len(visible) < 12:
                return
            try:
                partial_message = await message.reply(visible[:DISCORD_MAX_LEN])
                last_stream_edit = now
            except Exception as e:
                print("CHAT STREAM SEND ERROR:", repr(e))
                stream_disabled = True
        elif now - last_stream_edit >= 1.0:
            try:
                await partial_message.edit(content=visible[:DISCORD_MAX_LEN])
                last_stream_edit = now
            except Exception as e:
                print("CHAT STREAM EDIT ERROR:", repr(e))
                stream_disabled = True

    async def send_final_reply(text: str) -> None:
        if partial_message is not None:
            try:
                await partial_message.edit(content=text[:DISCORD_MAX_LEN])
                return
            except Exception as e:
                print("CHAT FINAL EDIT ERROR:", repr(e))
        await message.reply(text[:DISCORD_MAX_LEN])

    try:
        async with message.channel.typing():
            reply = await chat_reply(
                user_id,
                content,
                media,
                reply_context,
                extra_instruction,
                on_content=publish_partial,
            )
        await send_final_reply(reply)
    except ChatError as e:
        print("CHAT ERROR:", repr(e))
        if e.out_of_credits:
            reply_text = "out of brain power for today 💔"
        elif e.status == 429:
            reply_text = "nvidia is rate-limited rn, try again shortly 💔"
        else:
            reply_text = "brain lag."
        await send_final_reply(reply_text)
    except Exception as e:
        # repr() so empty-message errors (like timeouts) still show their type.
        print("CHAT ERROR:", repr(e))
        await send_final_reply("brain lag.")


# ─── COMMANDS ────────────────────────────────────────────
@bot.command()
@commands.has_permissions(administrator=True)
async def clearmemory(ctx, member: discord.Member):
    user_memory.pop(member.id, None)
    await ctx.reply(f"memory wiped for {member.display_name}")


@bot.command()
@commands.has_permissions(administrator=True)
async def nsfwfilter(ctx, mode: str):
    """+nsfwfilter on  -> filter ON (NSFW is blocked)
    +nsfwfilter off -> filter OFF (NSFW is allowed)"""
    global NSFW_ENABLED

    mode = mode.lower()
    if mode == "on":
        NSFW_ENABLED = True
        await ctx.reply("🔒 NSFW filter ON.")
    elif mode == "off":
        NSFW_ENABLED = False
        await ctx.reply("🔓 NSFW filter OFF.")
    else:
        await ctx.reply("Usage: +nsfwfilter on | off")


# ─── OWNER-ONLY SLASH COMMANDS (/vc, /stimme) ────────────
YOUTUBE_RE = re.compile(
    r"^https?://(?:www\.|m\.|music\.)?(?:youtube\.com|youtu\.be)/\S+$", re.IGNORECASE
)
# "play <song name>" searches YouTube, compares this many top results and plays the
# most viewed one. Set to 1 to always play YouTube's first result instead.
SEARCH_CANDIDATES = 5

# Axel's voice and music requests, as he types them after pinging Lexi.
JOIN_VC_RE = re.compile(
    r"\bjoin\s+(?:my\s+)?(?:vc|voice(?:\s+chat|\s+channel))\b", re.IGNORECASE
)
# "play fein" / "sing fein" / "queue fein": a song name to add to the queue.
MUSIC_ADD_RE = re.compile(
    r"^\s*(?:(?:please|pls)\s+)?(?:play|sing|queue)\s+(.+?)\s*$", re.IGNORECASE | re.DOTALL
)
# "play this" / "sing it": the song is a YouTube link in the message or the replied one.
MUSIC_THIS_RE = re.compile(r"\b(?:sing|play)\s+(?:this|it)\b", re.IGNORECASE)

_POLITE = r"(?:(?:please|pls)\s+)?"
_END = r"\s*[.!?]*\s*$"
_THE_SONG = r"(?:the\s+)?(?:music|song|track)"
_EXTRA = r"(?:rq|real\s+quick|now|please|pls|for\s+a\s+(?:sec|second|moment|minute|min))"

# Whole-message playback controls. They have to be the entire message, so chat like
# "stop yapping" does not match.
MUSIC_ACTIONS: list[tuple[str, re.Pattern]] = [
    # "pause", "pause rq", "pause this", "pause the music"
    ("pause", re.compile(
        rf"^\s*{_POLITE}pause(?:\s+(?:{_EXTRA}|this|it|that|{_THE_SONG}))*{_END}",
        re.IGNORECASE,
    )),
    # "play", "start playing again", "start singing again", "resume", "continue"
    ("resume", re.compile(
        rf"^\s*{_POLITE}(?:resume|unpause|continue|(?:start|keep)\s+(?:playing|singing)|play|sing)"
        rf"(?:\s+(?:{_EXTRA}|again|{_THE_SONG}))*{_END}",
        re.IGNORECASE,
    )),
    # "skip", "skip this", "next", "next song"
    ("skip", re.compile(
        rf"^\s*{_POLITE}(?:skip|next)(?:\s+(?:{_EXTRA}|this|it|that|one|{_THE_SONG}))*{_END}",
        re.IGNORECASE,
    )),
    # "stop", "stop playing", "stop singing", "stop the music"
    ("stop", re.compile(
        rf"^\s*{_POLITE}stop(?:\s+(?:{_EXTRA}|playing|singing|{_THE_SONG}))*{_END}",
        re.IGNORECASE,
    )),
    # "autoplay on", "turn on autoplay", "enable autoplay"
    ("autoplay_on", re.compile(
        rf"^\s*{_POLITE}(?:(?:turn\s+on|enable|start)\s+autoplay|(?:turn\s+)?autoplay\s+(?:on|enabled?))"
        rf"(?:\s+{_EXTRA})*{_END}",
        re.IGNORECASE,
    )),
    # "autoplay off", "turn off autoplay", "disable autoplay"
    ("autoplay_off", re.compile(
        rf"^\s*{_POLITE}(?:(?:turn\s+off|disable|stop)\s+autoplay|(?:turn\s+)?autoplay\s+(?:off|disabled?))"
        rf"(?:\s+{_EXTRA})*{_END}",
        re.IGNORECASE,
    )),
    # just "autoplay": flips it
    ("autoplay", re.compile(rf"^\s*{_POLITE}autoplay{_END}", re.IGNORECASE)),
    # "queue", "show the queue"
    ("queue", re.compile(rf"^\s*{_POLITE}(?:show\s+)?(?:the\s+)?queue{_END}", re.IGNORECASE)),
    # "now playing", "what's playing"
    ("nowplaying", re.compile(
        rf"^\s*{_POLITE}(?:now\s*playing|what(?:'s|\s+is)\s+playing){_END}", re.IGNORECASE
    )),
]


def parse_music_action(text: str) -> str | None:
    """pause / resume / skip / stop / queue / nowplaying, or None if the message
    isn't one of those playback controls."""
    for name, pattern in MUSIC_ACTIONS:
        if pattern.match(text):
            return name
    return None


def is_music_request(text: str) -> bool:
    """True when a message asks Lexi for voice chat or music. Anyone can ask, but only
    Axel is allowed to: everyone else gets turned down by the AI."""
    return bool(
        JOIN_VC_RE.search(text)
        or parse_music_action(text)
        or MUSIC_ADD_RE.match(text)
        or MUSIC_THIS_RE.search(text)
    )


MUSIC_REFUSAL_NOTE = (
    "IMPORTANT: this person just tried to make you do a voice chat or music thing "
    "(join vc, play, sing, queue, pause, resume, skip or stop a song). "
    "Only Axel can make you do that, and this person is not Axel. Do not agree and do "
    "not offer to do it. Reply with one short, dismissive, negative line in your usual "
    "style, like 'ur not him lol' or 'ur not axel'."
)

# Videos are downloaded before they are played, so refuse very long ones (and live
# streams, which never end). Raise this if you want to play longer videos.
MAX_TRACK_SECONDS = 3600

# Autoplay: when the queue runs out, Lexi picks a song similar to the last one.
AUTOPLAY_DEFAULT = False  # start with autoplay on? ("autoplay on" / "autoplay off" changes it live)
AUTOPLAY_MIN_SECONDS = 60  # skips clips and shorts
AUTOPLAY_MAX_SECONDS = 600  # skips mixes, compilations and long videos
AUTOPLAY_POOL = 5  # picks at random among the first N similar songs, so it doesn't repeat itself
AUTOPLAY_MAX_FAILURES = 3  # autoplay turns itself off after this many failed songs in a row

# Optional. YouTube often blocks hosting IPs unless yt-dlp has cookies exported from
# a browser (Netscape format) and a Deno binary to solve its JavaScript checks.
COOKIES_FILE = os.getenv("YTDLP_COOKIES", "cookies.txt")


def deno_works(path: str) -> bool:
    """True if this Deno binary actually starts (a file that exists can still be broken)."""
    try:
        result = subprocess.run(
            [path, "--version"],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=20,
            check=False,
        )
        return result.returncode == 0
    except Exception as exc:
        print("DENO CHECK ERROR:", repr(exc))
        return False


def download_deno() -> str | None:
    """Download the Deno binary from GitHub into ./.deno when the host doesn't have one.
    Only Linux is handled (that's what hosting platforms run)."""
    import platform
    import stat
    import urllib.request
    import zipfile

    if sys.platform != "linux":
        return None

    folder = os.path.join(os.getcwd(), ".deno")
    binary = os.path.join(folder, "deno")
    if os.path.isfile(binary) and deno_works(binary):
        return binary

    arch = "aarch64" if platform.machine().lower() in ("aarch64", "arm64") else "x86_64"
    url = f"https://github.com/denoland/deno/releases/latest/download/deno-{arch}-unknown-linux-gnu.zip"
    zip_path = os.path.join(folder, "deno.zip")

    try:
        os.makedirs(folder, exist_ok=True)
        print(f"Deno not found, downloading it ({arch})...")
        with urllib.request.urlopen(url, timeout=120) as response, open(zip_path, "wb") as out:
            shutil.copyfileobj(response, out)
        with zipfile.ZipFile(zip_path) as archive:
            archive.extract("deno", folder)
        os.chmod(binary, os.stat(binary).st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    except Exception as exc:
        print("DENO DOWNLOAD ERROR:", repr(exc))
        return None
    finally:
        try:
            os.remove(zip_path)
        except OSError:
            pass

    return binary if deno_works(binary) else None


def find_deno() -> str | None:
    """Where a working Deno binary is. YouTube only gives out audio formats once yt-dlp
    has run its JavaScript challenges with Deno, so without it downloads fail with
    "Requested format is not available".

    Checks DENO_PATH, then PATH, then the folders the pip "deno" package installs into.
    If none of those has a working Deno, it is downloaded into ./.deno."""
    candidates = [os.getenv("DENO_PATH"), shutil.which("deno")]
    for folder in (
        os.path.dirname(sys.executable),
        os.path.join(sys.prefix, "bin"),
        os.path.join(os.path.expanduser("~"), ".local", "bin"),
        os.path.join(os.getcwd(), ".local", "bin"),
    ):
        candidates.append(os.path.join(folder, "deno"))

    checked = set()
    for candidate in candidates:
        if not candidate or candidate in checked or not os.path.isfile(candidate):
            continue
        checked.add(candidate)
        if deno_works(candidate):
            return candidate

    return download_deno()


DENO_PATH = find_deno()


def find_ffmpeg() -> str | None:
    path = shutil.which("ffmpeg")
    if path:
        return path
    try:
        import imageio_ffmpeg  # pip package that ships its own ffmpeg binary
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


FFMPEG_PATH = find_ffmpeg()
_FFMPEG_LIBOPUS: bool | None = None


def ffmpeg_supports_libopus() -> bool:
    """Check whether this FFmpeg executable can encode Opus itself.

    Only needed as a fallback: YouTube's audio is normally already Opus and is
    passed to Discord untouched, which needs no encoder at all. A video whose best
    audio is some other codec has to be encoded, and that needs libopus.
    """
    global _FFMPEG_LIBOPUS
    if _FFMPEG_LIBOPUS is not None:
        return _FFMPEG_LIBOPUS
    if FFMPEG_PATH is None:
        _FFMPEG_LIBOPUS = False
        return False

    try:
        result = subprocess.run(
            [FFMPEG_PATH, "-hide_banner", "-encoders"],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=10,
            check=False,
        )
        _FFMPEG_LIBOPUS = result.returncode == 0 and bool(
            re.search(r"\blibopus\b", result.stdout)
        )
    except Exception as exc:
        print("FFMPEG ENCODER CHECK ERROR:", repr(exc))
        _FFMPEG_LIBOPUS = False

    print(f"FFmpeg libopus encoder available: {_FFMPEG_LIBOPUS}")
    return _FFMPEG_LIBOPUS


def audio_setup_missing() -> list[str]:
    """Return the audio dependencies that are unavailable on this host."""
    missing = []
    if yt_dlp is None:
        missing.append("yt-dlp")
    if FFMPEG_PATH is None:
        missing.append("FFmpeg (install imageio-ffmpeg)")
    return missing


if yt_dlp is None:
    print("WARNING: yt-dlp is not installed, /stimme is disabled.")
if FFMPEG_PATH is None:
    print("WARNING: ffmpeg not found (install imageio-ffmpeg), /stimme is disabled.")


def print_voice_versions() -> None:
    """Log the versions that decide whether voice audio works (shows up at startup)."""
    from importlib.metadata import PackageNotFoundError, version

    found = []
    for package in ("discord.py", "davey", "PyNaCl", "yt-dlp"):
        try:
            found.append(f"{package} {version(package)}")
        except PackageNotFoundError:
            found.append(f"{package} MISSING")
    print("Voice libraries:", ", ".join(found), "| ffmpeg:", FFMPEG_PATH)


print_voice_versions()
print(
    "yt-dlp setup:",
    f"deno={DENO_PATH or 'NOT FOUND (YouTube downloads will fail)'}",
    f"| cookies file={'found' if os.path.isfile(COOKIES_FILE) else 'NOT FOUND'}",
    f"({os.path.abspath(COOKIES_FILE)})",
)


def is_axel(interaction: discord.Interaction) -> bool:
    return interaction.user.id == AXEL_ID


async def refuse_non_axel(interaction: discord.Interaction) -> None:
    """Anyone but Axel who tries an owner-only command gets a negative reply from the
    AI, posted in the channel for everyone to see."""
    command_name = interaction.command.name if interaction.command else "a command"
    reply = "ur not him lol"  # used if the AI can't answer

    try:
        if not interaction.response.is_done():
            await interaction.response.defer()
        reply = await chat_reply(
            interaction.user.id,
            f"(tried to use your /{command_name} command)",
            None,
            None,
            MUSIC_REFUSAL_NOTE,
        )
    except Exception as e:
        print("REFUSAL ERROR:", repr(e))

    try:
        await interaction.followup.send(reply)
    except Exception as e:
        print("REFUSAL SEND ERROR:", repr(e))


@bot.tree.error
async def on_app_command_error(interaction: discord.Interaction, error: app_commands.AppCommandError):
    if isinstance(error, app_commands.CheckFailure):
        await refuse_non_axel(interaction)
        return

    print("SLASH ERROR:", repr(error))
    text = "something broke."

    if interaction.response.is_done():
        await interaction.followup.send(text)
    else:
        await interaction.response.send_message(text)


def member_voice_channel(interaction: discord.Interaction) -> discord.VoiceChannel | None:
    voice = getattr(interaction.user, "voice", None)
    channel = voice.channel if voice else None
    return channel if isinstance(channel, discord.VoiceChannel) else None


async def join_voice(guild: discord.Guild, channel: discord.VoiceChannel) -> None:
    """Move (or connect) the bot to this channel and make it the bot's spot for now."""
    home_id = stay_vc_id_for_guild(guild.id)

    # The watchdog keeps the bot in its configured channel, so point it at this one.
    # Joining the configured channel itself clears the override.
    if channel.id == home_id:
        vc_override.pop(guild.id, None)
    else:
        vc_override[guild.id] = channel.id

    async with _lock_for(home_id if home_id is not None else guild.id):
        voice_client = guild.voice_client

        if voice_client and voice_client.is_connected():
            if voice_client.channel is None or voice_client.channel.id != channel.id:
                await voice_client.move_to(channel)
            return

        if voice_client:
            try:
                await voice_client.disconnect(force=True)
            except Exception:
                pass

        await channel.connect(self_deaf=True)


class TrackRejected(Exception):
    """A video that is deliberately not played (too long, or a live stream)."""


def be_nice() -> None:
    """Give the calling thread (and any process it starts, like Deno) a lower CPU
    priority. On Linux the nice value belongs to a single thread, so this only slows
    down the yt-dlp work, never the audio player. Harmless where it isn't supported."""
    try:
        os.setpriority(os.PRIO_PROCESS, 0, 10)
    except Exception:
        pass


def ytdlp_base_options() -> dict:
    """Options shared by the YouTube search and download calls."""
    be_nice()  # every caller runs in a worker thread
    opts = {
        "quiet": True,
        "no_warnings": not YTDLP_DEBUG,
        "socket_timeout": 15,
    }
    if COOKIES_FILE and os.path.isfile(COOKIES_FILE):
        opts["cookiefile"] = COOKIES_FILE
    if DENO_PATH:
        opts["js_runtimes"] = {"deno": {"path": DENO_PATH}}
    return opts


def find_popular_youtube(query: str) -> tuple[str, str | None]:
    """Blocking (run it in a thread): search YouTube and return (link, title) of the
    most viewed match among the top results, skipping live streams and very long videos."""
    opts = ytdlp_base_options()
    opts.update({"extract_flat": "in_playlist", "skip_download": True})

    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(f"ytsearch{SEARCH_CANDIDATES}:{query}", download=False)

    entries = [e for e in ((info or {}).get("entries") or []) if e]
    playable = [
        e for e in entries
        if not e.get("is_live")
        and e.get("live_status") not in ("is_live", "is_upcoming")
        and (e.get("duration") or 0) <= MAX_TRACK_SECONDS
    ]
    if not playable:
        raise TrackRejected("couldn't find anything playable for that.")

    best = max(playable, key=lambda e: e.get("view_count") or 0)
    print(
        f"YOUTUBE SEARCH {query!r}: picked {best.get('title')!r} "
        f"({best.get('view_count')} views, {len(playable)} candidates)"
    )

    title = best.get("title") if isinstance(best.get("title"), str) else None
    video_id = best.get("id")
    if video_id:
        return f"https://www.youtube.com/watch?v={video_id}", title
    url = best.get("url")
    if isinstance(url, str) and url.startswith("http"):
        return url, title
    raise RuntimeError("yt-dlp search returned no link")


YOUTUBE_ID_RE = re.compile(r"(?:v=|youtu\.be/|/shorts/|/embed/|/live/)([A-Za-z0-9_-]{11})")
_TITLE_NOISE_RE = re.compile(
    r"\b(?:official|video|music|lyrics?|audio|visuali[sz]er|hd|hq|4k|remastered|ft|feat|featuring)\b"
)


def youtube_video_id(link: str | None) -> str | None:
    match = YOUTUBE_ID_RE.search(link or "")
    return match.group(1) if match else None


def song_key(title: str | None) -> str:
    """A title boiled down so "Artist - Song (Official Video)" and "Artist - Song (Lyrics)"
    come out the same. Used to avoid autoplaying a song that already played."""
    text = re.sub(r"[\(\[\{].*?[\)\]\}]", " ", (title or "").lower())
    text = _TITLE_NOISE_RE.sub(" ", text)
    return re.sub(r"[^a-z0-9]+", "", text)


def find_recommendation(
    seed_id: str | None,
    seed_title: str | None,
    skip_ids: set[str],
    skip_keys: set[str],
) -> tuple[str, str | None, str] | None:
    """Blocking (run it in a thread): a song similar to the one that just played, as
    (link, title, video id), or None.

    Uses YouTube's "Mix" (radio) for the song, which is built from what people listen to
    alongside it. If the mix can't be read it falls back to a search. Songs that already
    played (skip_ids / skip_keys), live streams and very short or very long videos are skipped."""
    opts = ytdlp_base_options()
    opts.update({"extract_flat": "in_playlist", "skip_download": True, "playlistend": 30})

    def entries_for(url: str) -> list[dict]:
        try:
            with yt_dlp.YoutubeDL(opts) as ydl:
                info = ydl.extract_info(url, download=False)
        except Exception as e:
            print("AUTOPLAY LOOKUP ERROR:", repr(e))
            return []
        return [e for e in ((info or {}).get("entries") or []) if e]

    source = "mix"
    candidates: list[dict] = []
    if seed_id:
        candidates = entries_for(f"https://www.youtube.com/watch?v={seed_id}&list=RD{seed_id}")
    if not candidates and seed_title:
        source = "search"
        candidates = entries_for(f"ytsearch15:songs like {seed_title}")

    eligible: list[tuple[str, str | None]] = []
    for entry in candidates:
        video_id = entry.get("id")
        title = entry.get("title") if isinstance(entry.get("title"), str) else None
        duration = entry.get("duration") or 0

        if not video_id or video_id in skip_ids:
            continue
        if title in ("[Private video]", "[Deleted video]"):
            continue
        if title and song_key(title) in skip_keys:
            continue
        if entry.get("is_live") or entry.get("live_status") in ("is_live", "is_upcoming"):
            continue
        if duration and not (AUTOPLAY_MIN_SECONDS <= duration <= AUTOPLAY_MAX_SECONDS):
            continue
        eligible.append((video_id, title))

    if not eligible:
        return None

    video_id, title = random.choice(eligible[:AUTOPLAY_POOL])
    print(f"AUTOPLAY ({source}): picked {title!r} ({len(eligible)} candidates)")
    return f"https://www.youtube.com/watch?v={video_id}", title, video_id


async def fetch_youtube_title(link: str) -> str | None:
    """The title of a video from YouTube's oEmbed endpoint. It is one small HTTP request,
    so unlike a full yt-dlp run it costs almost no CPU while a song is playing. Returns
    None if it can't be looked up (the queue then shows the link instead)."""
    video_id = youtube_video_id(link)
    if not video_id:
        return None

    try:
        async with aiohttp.ClientSession() as session:
            async with session.get(
                "https://www.youtube.com/oembed",
                params={"url": f"https://www.youtube.com/watch?v={video_id}", "format": "json"},
                timeout=aiohttp.ClientTimeout(total=8),
            ) as response:
                if response.status >= 400:
                    return None
                data = await response.json(content_type=None)
    except Exception as e:
        print("TITLE LOOKUP ERROR:", repr(e))
        return None

    title = (data or {}).get("title")
    return title if isinstance(title, str) and title else None


def download_youtube_audio(link: str) -> dict:
    """Blocking (run it in a thread): download the audio of one video into a temp
    folder with yt-dlp. Returns {"title", "path", "folder", "is_opus"}. The caller
    deletes the folder once the audio has been played."""
    folder = tempfile.mkdtemp(prefix="stimme_")
    opts = ytdlp_base_options()
    opts.update({
        # YouTube's best audio is Opus. Taking it as it is means it can be handed to
        # Discord untouched, with no encoder needed. Anything else is a fallback.
        "format": "bestaudio[acodec=opus]/bestaudio/best",
        "noplaylist": True,
        # A bare playlist link must not download the whole playlist.
        "playlist_items": "1",
        "outtmpl": os.path.join(folder, "audio.%(ext)s"),
        # Videos that fail this filter are skipped instead of downloaded.
        "match_filter": yt_dlp.utils.match_filter_func(
            f"duration <=? {MAX_TRACK_SECONDS} & !is_live"
        ),
    })

    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(link, download=True)

        # A bare playlist link comes back as a list holding the first video.
        if info and info.get("entries"):
            info = next((e for e in info["entries"] if e), None)
        info = info or {}

        files = [
            name for name in os.listdir(folder)
            if not name.endswith((".part", ".ytdl", ".temp"))
        ]
        if not files:
            if info.get("is_live") or (info.get("duration") or 0) > MAX_TRACK_SECONDS:
                raise TrackRejected(
                    f"that one is too long or live, i only play up to {MAX_TRACK_SECONDS // 60} minutes."
                )
            raise RuntimeError("yt-dlp downloaded no audio")

        downloads = info.get("requested_downloads") or []
        acodec = (downloads[0].get("acodec") if downloads else None) or info.get("acodec") or ""

        biggest = max(files, key=lambda name: os.path.getsize(os.path.join(folder, name)))
        return {
            "title": info.get("title") or "that",
            "path": os.path.join(folder, biggest),
            "folder": folder,
            "is_opus": "opus" in str(acodec).lower(),
            "id": info.get("id"),
            "duration": info.get("duration"),
        }
    except BaseException:
        shutil.rmtree(folder, ignore_errors=True)
        raise


def friendly_youtube_error(error: Exception) -> str:
    if isinstance(error, PermissionError):
        return f"i can't be heard in that channel: {error}."
    if isinstance(error, TrackRejected):
        return str(error)

    text = str(error).lower()
    if "confirm your age" in text or "age-restricted" in text or "age restricted" in text:
        return "that video is age restricted, it needs a cookies.txt."
    if "not a bot" in text or "sign in" in text:
        return "youtube blocked this server (bot check). it needs a cookies.txt."
    if "private" in text or "unavailable" in text:
        return "can't play that video."
    if "cannot encode" in text:
        return "that video's audio needs an encoder this host's ffmpeg doesn't have. try another one."
    if "ffmpeg stopped" in text:
        return "ffmpeg couldn't play the downloaded audio. check the host console logs."
    return "couldn't get the audio from that link. check the host console logs."


def check_can_speak(guild: discord.Guild, voice_client: discord.VoiceClient) -> None:
    """Raise PermissionError with the reason if Discord would keep the bot silent."""
    me = guild.me
    channel = voice_client.channel
    if me is None or channel is None:
        return

    permissions = channel.permissions_for(me)
    if not permissions.speak:
        raise PermissionError("i'm missing the Speak permission")
    # Bots can only talk by voice activity, so channels that disable it silence them.
    if not permissions.use_voice_activation:
        raise PermissionError("i'm missing the Use Voice Activation permission")

    voice_state = me.voice
    if voice_state is not None and voice_state.mute:
        raise PermissionError("i'm server-muted")


def read_log_tail(path: str, limit: int = 600) -> str:
    try:
        with open(path, "rb") as log:
            return log.read().decode("utf-8", errors="replace").strip()[-limit:]
    except Exception:
        return ""


# ─── MUSIC QUEUE ─────────────────────────────────────────
MAX_QUEUE = 25  # songs waiting in line, not counting the one that is playing
VOICE_RECONNECT_WAIT = 20  # seconds to wait for the bot to get back into voice between songs
# Download and pre-create the next track while the current song is playing.
# The ready-to-play track is handed to the player as soon as the current source ends.
# A larger value gives slow YouTube/Deno downloads more headroom; 10 seconds is the
# requested starting point and can be raised if prefetches occasionally finish late.
PREFETCH_SECONDS = 10


@dataclass
class QueueItem:
    link: str
    title: str | None = None  # filled in once known (search result, lookup or download)
    video_id: str | None = None  # YouTube id, used to ask YouTube for similar songs
    autoplay: bool = False  # True when autoplay picked this song


class MusicState:
    """Everything one server needs for its queue."""

    def __init__(self) -> None:
        self.queue: deque[QueueItem] = deque()
        self.current: QueueItem | None = None
        self.task: asyncio.Task | None = None
        # Where "playing: ..." and error messages are sent (the last channel used).
        self.channel: discord.abc.Messageable | None = None
        # Set by skip / stop so the player doesn't treat the early end as a failure.
        self.interrupted = False
        # Autoplay: keeps going with similar songs once the queue runs out.
        self.autoplay = AUTOPLAY_DEFAULT
        self.stopped = False  # "stop" was said: no autoplay until a new song is added
        self.last_item: QueueItem | None = None  # the song autoplay takes its recommendations from
        self.history_ids: deque[str] = deque(maxlen=50)  # recently played, so nothing repeats
        self.history_keys: deque[str] = deque(maxlen=50)
        self.autoplay_failures = 0
        # Seamless switching: the next song is downloaded while the current one plays.
        self.prefetch: Prefetch | None = None
        # (song, task): the autoplay lookup that started when that song began playing.
        self.recommendation: tuple[QueueItem, asyncio.Task] | None = None

    def is_busy(self) -> bool:
        return self.current is not None or bool(self.queue)

    def note_played(self, item: QueueItem) -> None:
        """Remember a song that is about to play (for autoplay and to avoid repeats)."""
        self.last_item = item
        if item.video_id:
            self.history_ids.append(item.video_id)
        if item.title:
            self.history_keys.append(song_key(item.title))

    async def say(self, text: str) -> None:
        if self.channel is None:
            return
        try:
            await self.channel.send(text)
        except Exception as e:
            print("MUSIC MESSAGE ERROR:", repr(e))


music_states: dict[int, MusicState] = {}


def music_state(guild_id: int) -> MusicState:
    state = music_states.get(guild_id)
    if state is None:
        state = MusicState()
        music_states[guild_id] = state
    return state


def get_voice_client(guild: discord.Guild) -> discord.VoiceClient | None:
    voice_client = guild.voice_client
    if voice_client is not None and voice_client.is_connected():
        return voice_client
    return None


async def wait_for_voice(guild: discord.Guild) -> bool:
    """Wait a little for the bot to be back in voice (the watchdog re-joins on its own)."""
    for _ in range(VOICE_RECONNECT_WAIT):
        if get_voice_client(guild) is not None:
            return True
        await asyncio.sleep(1)
    return False


@dataclass
class PreparedTrack:
    """A song that is already downloaded and has its FFmpeg process started, waiting to play."""

    item: QueueItem
    track: dict  # what download_youtube_audio returned
    source: "discord.FFmpegOpusAudio"
    err_log: object  # FFmpeg's log file, open for writing
    log_path: str

    def discard(self) -> None:
        """Throw it away without playing it."""
        try:
            self.source.cleanup()
        except Exception:
            pass
        try:
            self.err_log.close()
        except Exception:
            pass
        shutil.rmtree(self.track["folder"], ignore_errors=True)


@dataclass
class Prefetch:
    """A download running in the background for the song that plays next."""

    task: asyncio.Task  # resolves to a PreparedTrack
    item: QueueItem | None  # the queued song it is for, or None when autoplay is picking one


async def prepare_track(item: QueueItem) -> PreparedTrack:
    """Download a song and get its FFmpeg process ready (the blocking work runs in a
    thread). Playing a local file means FFmpeg never has to fetch YouTube's signed stream
    URLs itself, which is what usually fails on hosting IPs."""
    if yt_dlp is None:
        raise RuntimeError("yt-dlp is not installed")
    if FFMPEG_PATH is None:
        raise RuntimeError("FFmpeg executable was not found")

    track = await asyncio.to_thread(download_youtube_audio, item.link)
    folder = track["folder"]
    log_path = os.path.join(folder, "ffmpeg.log")
    err_log = None

    try:
        if not track["is_opus"] and not ffmpeg_supports_libopus():
            raise RuntimeError(
                "cannot encode that audio: it is not Opus and this FFmpeg build "
                "has no libopus encoder"
            )

        err_log = open(log_path, "wb")  # FFmpeg's warnings and errors go here
        if track["is_opus"]:
            # Already Opus (what YouTube normally serves): pass it to Discord as it is.
            # No encoder is involved, so this works on FFmpeg builds without libopus.
            source = discord.FFmpegOpusAudio(
                track["path"],
                executable=FFMPEG_PATH,
                codec="copy",
                options="-vn",
                stderr=err_log,
            )
        else:
            source = discord.FFmpegOpusAudio(
                track["path"],
                executable=FFMPEG_PATH,
                bitrate=128,
                options="-vn",
                stderr=err_log,
            )
    except Exception:
        if err_log is not None:
            err_log.close()
        shutil.rmtree(folder, ignore_errors=True)
        raise

    return PreparedTrack(item, track, source, err_log, log_path)


def discard_prefetch(prefetch: Prefetch | None) -> None:
    """Throw away a background download. The download itself can't be interrupted, so
    its files are deleted as soon as it finishes."""
    if prefetch is None:
        return

    def cleanup(task: asyncio.Task) -> None:
        try:
            prepared = task.result()
        except BaseException:
            return  # it failed or was cancelled: nothing left to clean up
        prepared.discard()

    prefetch.task.add_done_callback(cleanup)


async def settle(prefetch: Prefetch) -> PreparedTrack | None:
    """Wait for a background download. None if it failed."""
    try:
        return await prefetch.task
    except Exception as e:
        print("PREFETCH ERROR:", repr(e))
        return None


def start_recommendation(state: MusicState) -> None:
    """Start looking for a song similar to the one that is playing, so the answer is
    ready by the time it ends."""
    seed = state.last_item
    if not state.autoplay or state.stopped or seed is None:
        return

    task = asyncio.create_task(
        asyncio.to_thread(
            find_recommendation,
            seed.video_id or youtube_video_id(seed.link),
            seed.title,
            set(state.history_ids),
            set(state.history_keys),
        )
    )
    state.recommendation = (seed, task)


async def lookup_autoplay(state: MusicState) -> QueueItem | None:
    """A song similar to the last one that played, as a queue item (not queued yet).
    Uses the lookup that started together with that song when there is one."""
    seed = state.last_item
    if not state.autoplay or state.stopped or seed is None:
        return None

    if state.recommendation is None or state.recommendation[0] is not seed:
        start_recommendation(state)
    if state.recommendation is None:
        return None

    _, task = state.recommendation
    state.recommendation = None

    try:
        found = await task
    except Exception as e:
        print("AUTOPLAY ERROR:", repr(e))
        return None
    if found is None:
        return None

    link, title, video_id = found
    return QueueItem(link, title, video_id=video_id, autoplay=True)


async def add_autoplay_track(state: MusicState) -> bool:
    """Queue a song similar to the last one that played. True if the queue now has a song."""
    if not state.autoplay or state.stopped or state.last_item is None:
        return False

    item = await lookup_autoplay(state)

    # Songs may have been added, or autoplay stopped, while the lookup was running.
    if state.queue:
        return True
    if not state.autoplay or state.stopped:
        return False
    if item is None:
        await state.say("couldn't find anything similar to keep going.")
        return False

    state.queue.append(item)
    return True


async def prepare_autoplay(state: MusicState) -> PreparedTrack:
    """Pick a similar song and download it (for the background download)."""
    item = await lookup_autoplay(state)
    if item is None:
        raise RuntimeError("no similar song found")
    return await prepare_track(item)


def start_prefetch(state: MusicState) -> None:
    """Begin downloading whatever plays next, so the switch is instant."""
    if state.prefetch is not None:
        return

    if state.queue:
        item = state.queue[0]
        print("PREFETCH: downloading the next song in the queue")
        state.prefetch = Prefetch(asyncio.create_task(prepare_track(item)), item)
    elif state.autoplay and not state.stopped and state.last_item is not None:
        print("PREFETCH: downloading the autoplay pick")
        state.prefetch = Prefetch(asyncio.create_task(prepare_autoplay(state)), None)


async def next_song(state: MusicState) -> tuple[QueueItem, PreparedTrack | None] | None:
    """The song to play now, plus its already-downloaded copy if the background download
    got there first. None when there is nothing left to play."""
    prefetch, state.prefetch = state.prefetch, None

    if state.queue:
        head = state.queue[0]
        if prefetch is not None and prefetch.item is head:
            state.queue.popleft()
            return head, await settle(prefetch)
        discard_prefetch(prefetch)  # it was for something else, e.g. an autoplay pick
        return state.queue.popleft(), None

    if prefetch is not None and prefetch.item is None:
        prepared = await settle(prefetch)
        if prepared is not None:
            if not state.queue and state.autoplay and not state.stopped:
                return prepared.item, prepared
            prepared.discard()
            return await next_song(state)  # things changed while we waited
    elif prefetch is not None:
        discard_prefetch(prefetch)  # it was for a queued song that is gone ("stop")

    if await add_autoplay_track(state) and state.queue:
        return state.queue.popleft(), None
    return None


async def play_item(
    guild: discord.Guild,
    state: MusicState,
    item: QueueItem,
    prepared: PreparedTrack | None = None,
) -> None:
    """Play one song and return when it has finished (or was skipped). `prepared` is a
    copy that was already downloaded in the background. Without it the song is
    downloaded first. While the song plays, the next one starts downloading when about
    PREFETCH_SECONDS are left."""
    from_prefetch = prepared is not None

    voice_client = get_voice_client(guild)
    if voice_client is None:
        if prepared is not None:
            prepared.discard()
        raise RuntimeError("the bot is not connected to voice")

    # Joining and being heard are different things: check before spending time downloading.
    try:
        check_can_speak(guild, voice_client)
    except Exception:
        if prepared is not None:
            prepared.discard()
        raise

    if prepared is None:
        prepared = await prepare_track(item)

    track = prepared.track
    item.title = track["title"]
    item.video_id = track.get("id") or item.video_id
    state.note_played(item)

    # The song may have been skipped while it was still downloading.
    if state.interrupted:
        prepared.discard()
        return

    voice_client = get_voice_client(guild)
    if voice_client is None:
        prepared.discard()
        raise RuntimeError("the bot is not connected to voice")

    loop = asyncio.get_running_loop()
    done = asyncio.Event()
    result = {"tail": ""}

    def after(error: Exception | None) -> None:
        # Runs in the player's thread, so it must not touch asyncio objects directly.
        try:
            prepared.err_log.close()
        except Exception:
            pass
        result["tail"] = read_log_tail(prepared.log_path)
        if error:
            print("PLAYER ERROR:", repr(error))
        try:
            latency = f"{voice_client.average_latency * 1000:.0f}ms"
        except Exception:
            latency = "unknown"
        print(
            "PLAYER FINISHED. ffmpeg said:", result["tail"] or "(nothing)",
            f"| voice latency {latency}",
        )
        shutil.rmtree(track["folder"], ignore_errors=True)
        loop.call_soon_threadsafe(done.set)

    print(
        "STARTING VOICE PLAYBACK:",
        f"title={track['title']!r}",
        f"file={os.path.basename(track['path'])!r}",
        f"mode={'opus passthrough' if track['is_opus'] else 'encode'}",
        f"prefetched={from_prefetch}",
        f"channel={getattr(voice_client.channel, 'id', None)}",
    )

    try:
        voice_client.play(prepared.source, after=after)
    except Exception:
        prepared.discard()
        raise

    # If FFmpeg dies right away, say so instead of claiming the song is playing.
    try:
        await asyncio.wait_for(done.wait(), timeout=3)
    except asyncio.TimeoutError:
        pass
    else:
        if state.interrupted:
            return  # skipped or stopped within the first seconds, that's fine
        raise RuntimeError(
            f"ffmpeg stopped right away: {result['tail'] or 'no error output'}"
        )

    await state.say(f"autoplay: {item.title}" if item.autoplay else f"playing: {item.title}")

    # Last song in line and autoplay is on: start looking for the next one now.
    if state.autoplay and not state.queue:
        start_recommendation(state)

    # Wait until the song ends, is skipped, or the connection drops. Meanwhile keep track
    # of how long it has really played (not counting time spent paused) to know when
    # it's time to download the next song.
    duration = track.get("duration") or 0
    prefetch_at = max(duration - PREFETCH_SECONDS, 0) if duration else None
    elapsed = 3.0  # the seconds waited above
    last = loop.time()

    while not done.is_set():
        try:
            await asyncio.wait_for(done.wait(), timeout=0.5)
        except asyncio.TimeoutError:
            pass

        now = loop.time()
        if voice_client.is_playing():  # False while paused
            elapsed += now - last
        last = now

        if (
            prefetch_at is not None
            and elapsed >= prefetch_at
            and state.prefetch is None
            and not state.interrupted
        ):
            start_prefetch(state)


async def music_loop(guild: discord.Guild, state: MusicState) -> None:
    """Plays the queue one song after another. The next song is downloaded in the
    background while the current one plays, so the switch is instant. When the queue
    runs dry and autoplay is on, a song similar to the last one is added."""
    try:
        while True:
            upcoming = await next_song(state)
            if upcoming is None:
                break

            item, prepared = upcoming
            state.current = item
            state.interrupted = False

            try:
                if not await wait_for_voice(guild):
                    # Keep the song so it plays once the bot is back and a song is added.
                    if prepared is not None:
                        prepared.discard()
                    state.queue.appendleft(item)
                    await state.say("lost my voice connection. add a song to get the queue going again.")
                    break

                await play_item(guild, state, item, prepared)
                if item.autoplay:
                    state.autoplay_failures = 0
            except Exception as e:
                print("MUSIC ERROR:", repr(e))
                if item.autoplay:
                    # Don't pick the same broken song again, and don't spam the chat.
                    if item.video_id:
                        state.history_ids.append(item.video_id)
                    state.autoplay_failures += 1
                    if state.autoplay_failures >= AUTOPLAY_MAX_FAILURES:
                        state.autoplay = False
                        await state.say("autoplay keeps failing, i turned it off.")
                        break
                else:
                    await state.say(friendly_youtube_error(e))
            finally:
                state.current = None
    finally:
        discard_prefetch(state.prefetch)  # nothing is going to play it
        state.prefetch = None
        state.task = None


def start_music_loop(guild: discord.Guild, state: MusicState) -> None:
    if state.task is None or state.task.done():
        state.task = asyncio.create_task(music_loop(guild, state))


class QueueFull(Exception):
    """The queue already holds MAX_QUEUE songs."""


async def enqueue_track(
    guild: discord.Guild,
    voice_channel: discord.VoiceChannel,
    text_channel: discord.abc.Messageable | None,
    link: str | None,
    query: str | None,
) -> tuple[QueueItem, bool]:
    """Join the voice channel, add a song (a link or a search) to the queue and make
    sure the player is running. Returns (the queued song, True if it has to wait in
    line behind another song). When it doesn't wait, the player announces it as soon
    as it starts."""
    state = music_state(guild.id)
    if text_channel is not None:
        state.channel = text_channel
    state.stopped = False  # a new song cancels an earlier "stop", autoplay may continue after it

    if len(state.queue) >= MAX_QUEUE:
        raise QueueFull

    await join_voice(guild, voice_channel)

    title = None
    if query is not None:
        link, title = await asyncio.to_thread(find_popular_youtube, query)
    elif state.is_busy():
        # Waiting songs get a name in the queue. A song that starts now is named by its download.
        title = await fetch_youtube_title(link)

    if len(state.queue) >= MAX_QUEUE:
        raise QueueFull

    waits = state.is_busy()
    item = QueueItem(link, title, video_id=youtube_video_id(link))
    state.queue.append(item)
    start_music_loop(guild, state)
    return item, waits


def track_label(item: QueueItem) -> str:
    """A short, safe-to-post name for a song."""
    if item.title:
        text = discord.utils.escape_markdown(item.title)
        return text if len(text) <= 80 else text[:77] + "..."
    return f"<{item.link}>"  # <> stops Discord from embedding the link


def pause_music(guild: discord.Guild) -> str:
    voice_client = get_voice_client(guild)
    if voice_client is None:
        return "i'm not in a voice channel."
    if voice_client.is_paused():
        return "already paused."
    if not voice_client.is_playing():
        return "nothing is playing."

    voice_client.pause()
    return "ok."


def resume_music(guild: discord.Guild) -> str:
    voice_client = get_voice_client(guild)
    if voice_client is None:
        return "i'm not in a voice channel."
    if voice_client.is_paused():
        voice_client.resume()
        return "okk."
    if voice_client.is_playing():
        return "it's already playing."
    return "nothing is paused. tell me what to play."


def skip_track(guild: discord.Guild) -> str:
    state = music_states.get(guild.id)
    if state is None or state.current is None:
        return "nothing is playing."

    # Flag first: the song may still be downloading, in which case there is nothing
    # to stop yet and the player drops it as soon as the download finishes.
    state.interrupted = True
    voice_client = get_voice_client(guild)
    if voice_client is not None and (voice_client.is_playing() or voice_client.is_paused()):
        voice_client.stop()

    return "ok."


def stop_music(guild: discord.Guild) -> str:
    state = music_states.get(guild.id)
    if state is None or not state.is_busy():
        return "nothing to stop."

    state.queue.clear()
    state.stopped = True  # "stop" means stop: no autoplay either
    state.interrupted = True
    voice_client = get_voice_client(guild)
    if voice_client is not None and (voice_client.is_playing() or voice_client.is_paused()):
        voice_client.stop()

    return "ok stopped."


def format_queue(guild: discord.Guild) -> str:
    state = music_states.get(guild.id)
    if state is None or not state.is_busy():
        return "the queue is empty."

    voice_client = get_voice_client(guild)
    lines = []
    if state.current is not None:
        label = "paused" if voice_client is not None and voice_client.is_paused() else "now playing"
        lines.append(f"{label}: {track_label(state.current)}")

    upcoming = list(state.queue)
    for number, item in enumerate(upcoming[:10], start=1):
        lines.append(f"{number}. {track_label(item)}")
    if len(upcoming) > 10:
        lines.append(f"...and {len(upcoming) - 10} more")
    if not upcoming:
        lines.append("nothing queued after this.")

    return "\n".join(lines)


def format_now_playing(guild: discord.Guild) -> str:
    state = music_states.get(guild.id)
    if state is None or state.current is None:
        return "nothing is playing."

    voice_client = get_voice_client(guild)
    label = "paused" if voice_client is not None and voice_client.is_paused() else "now playing"
    return f"{label}: {track_label(state.current)}"


def set_autoplay(guild: discord.Guild, enabled: bool | None) -> str:
    """Turn autoplay on or off. None flips it."""
    state = music_state(guild.id)
    state.autoplay = (not state.autoplay) if enabled is None else enabled
    state.autoplay_failures = 0

    if state.autoplay:
        # Already played something and gone quiet? Carry on right away.
        if (
            not state.is_busy()
            and state.last_item is not None
            and not state.stopped
            and get_voice_client(guild) is not None
        ):
            start_music_loop(guild, state)
        return "ok autoplay is on."
    return "ok autoplay is off."


# ─── SLASH COMMANDS ──────────────────────────────────────
@bot.tree.command(name="vc", description="Make the bot join your voice channel")
@app_commands.guild_only()
@app_commands.check(is_axel)
async def vc_command(interaction: discord.Interaction):
    channel = member_voice_channel(interaction)
    if channel is None:
        await interaction.response.send_message("join a voice channel first.")
        return

    await interaction.response.defer()
    try:
        await join_voice(interaction.guild, channel)
    except discord.Forbidden:
        await interaction.followup.send("i'm not allowed to join that channel.")
    except Exception as e:
        print("VC COMMAND ERROR:", repr(e))
        await interaction.followup.send("couldn't join.")
    else:
        await interaction.followup.send(f"joined {channel.name}.")


@bot.tree.command(name="stimme", description="Add the audio of a YouTube link to the queue")
@app_commands.describe(link="YouTube video link")
@app_commands.guild_only()
@app_commands.check(is_axel)
async def stimme_command(interaction: discord.Interaction, link: str):
    await interaction.response.defer()

    missing = audio_setup_missing()
    if missing:
        await interaction.followup.send(
            "audio playback isn't set up. Missing: " + ", ".join(missing)
            + ". Add the packages to requirements.txt and redeploy."
        )
        return

    link = link.strip().strip("<>")
    if not YOUTUBE_RE.match(link):
        await interaction.followup.send("that's not a youtube link.")
        return

    channel = member_voice_channel(interaction)
    if channel is None:
        await interaction.followup.send("join a voice channel first.")
        return

    try:
        # Joins your channel if the bot isn't already there, then adds to the queue.
        item, waits = await enqueue_track(
            interaction.guild, channel, interaction.channel, link, None
        )
    except QueueFull:
        await interaction.followup.send("the queue is full.")
    except discord.opus.OpusNotLoaded:
        await interaction.followup.send(
            "discord voice could not send the audio; check the host console logs."
        )
    except discord.Forbidden:
        await interaction.followup.send("i'm not allowed to join that channel.")
    except Exception as e:
        print("STIMME ERROR:", repr(e))
        await interaction.followup.send(friendly_youtube_error(e))
    else:
        if waits:
            await interaction.followup.send(f"ok i will sing {track_label(item)} next.")
        else:
            await interaction.followup.send("ok.")


@bot.command()
async def sync(ctx):
    """+sync -> registers the slash commands in this server (owner only, run once)."""
    if ctx.author.id != AXEL_ID or ctx.guild is None:
        return

    bot.tree.copy_global_to(guild=ctx.guild)
    synced = await bot.tree.sync(guild=ctx.guild)
    await ctx.reply(f"synced {len(synced)} commands here.")


# ─── RUN ─────────────────────────────────────────────────
bot.run(DISCORD_TOKEN)
