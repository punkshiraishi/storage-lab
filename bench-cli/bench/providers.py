"""各社APIの呼び出し。どれも (テキスト, 使用量dict) を返す。

- images: 画像ファイルのパスのリスト。要素を {"text": "..."} にすると、その位置に説明文を挟める
          （「F1 チェストの上から2段目」「12秒目」などのラベル用）
- video:  動画ファイルのパス（動画をそのまま渡せる Gemini だけが対応）
"""
from __future__ import annotations

import base64
import io
import mimetypes
import time
from pathlib import Path

MAX_SIDE = 1568  # 長辺をこのピクセルまで縮小して送る（全社同条件にするため）


def _load_image(path: str | Path) -> tuple[bytes, str]:
    """画像を読み、長辺 MAX_SIDE に縮小して JPEG で返す。Pillow が無ければそのまま返す。"""
    data = Path(path).read_bytes()
    try:
        from PIL import Image, ImageOps
    except ImportError:
        return data, mimetypes.guess_type(str(path))[0] or "image/jpeg"
    img = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
    img.thumbnail((MAX_SIDE, MAX_SIDE))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=88)
    return buf.getvalue(), "image/jpeg"


# ---------------------------------------------------------------- Anthropic
def call_claude(model: str, prompt: str, images: list[str] | None = None, video: str | None = None, effort: str = "high"):
    if video:
        raise NotImplementedError("Claude は動画を直接受け取れません。フレーム抽出モードを使ってください。")
    import anthropic

    client = anthropic.Anthropic()
    content = []
    for p in images or []:
        if isinstance(p, dict):
            content.append({"type": "text", "text": p["text"]}); continue
        data, mime = _load_image(p)
        content.append({"type": "image", "source": {"type": "base64", "media_type": mime,
                                                     "data": base64.standard_b64encode(data).decode()}})
    content.append({"type": "text", "text": prompt})
    resp = client.beta.messages.create(
        model=model,
        max_tokens=16000,
        output_config={"effort": effort},
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
        messages=[{"role": "user", "content": content}],
    )
    if resp.stop_reason == "refusal":
        raise RuntimeError(f"refusal: {resp.stop_details}")
    text = "".join(b.text for b in resp.content if b.type == "text")
    return text, {"input_tokens": resp.usage.input_tokens, "output_tokens": resp.usage.output_tokens}


# ---------------------------------------------------------------- OpenAI
def call_openai(model: str, prompt: str, images: list[str] | None = None, video: str | None = None, **_):
    if video:
        raise NotImplementedError("OpenAI API は動画を直接受け取れません。フレーム抽出モードを使ってください。")
    from openai import OpenAI

    client = OpenAI()
    content = [{"type": "input_text", "text": prompt}]
    for p in images or []:
        if isinstance(p, dict):
            content.append({"type": "input_text", "text": p["text"]}); continue
        data, mime = _load_image(p)
        content.append({"type": "input_image",
                        "image_url": f"data:{mime};base64,{base64.b64encode(data).decode()}"})
    resp = client.responses.create(model=model, input=[{"role": "user", "content": content}])
    u = resp.usage
    return resp.output_text, {"input_tokens": u.input_tokens, "output_tokens": u.output_tokens}


# ---------------------------------------------------------------- Google
def call_gemini(model: str, prompt: str, images: list[str] | None = None, video: str | None = None,
                fps: float | None = None, **_):
    from google import genai
    from google.genai import types

    client = genai.Client()
    parts = []
    if video:
        f = client.files.upload(file=video)
        while f.state.name == "PROCESSING":
            time.sleep(3)
            f = client.files.get(name=f.name)
        if f.state.name != "ACTIVE":
            raise RuntimeError(f"動画のアップロードに失敗: {f.state.name}")
        part = types.Part(file_data=types.FileData(file_uri=f.uri, mime_type=f.mime_type))
        if fps:
            part.video_metadata = types.VideoMetadata(fps=fps)
        parts.append(part)
    for p in images or []:
        if isinstance(p, dict):
            parts.append(types.Part(text=p["text"])); continue
        data, mime = _load_image(p)
        parts.append(types.Part.from_bytes(data=data, mime_type=mime))
    parts.append(types.Part(text=prompt))
    resp = client.models.generate_content(model=model, contents=types.Content(role="user", parts=parts))
    um = resp.usage_metadata
    return resp.text, {"input_tokens": um.prompt_token_count, "output_tokens": um.candidates_token_count}


PROVIDERS = {"claude": call_claude, "openai": call_openai, "gemini": call_gemini}
