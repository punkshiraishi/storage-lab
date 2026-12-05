"""収納認識の精度比較ベンチ。

目標は「動画1本で、収納家具・段ごとの中身・移動提案まで出す」こと。
その究極形（レベル0）がどこまでできるかを測り、足りない所を特定してから条件を緩める（レベル1, 2）。

使い方:
  python -m bench.bench run   [--only kitchen] [--repeat 2] [--mock]
  python -m bench.bench score --results results/<日時> [--mock]

条件（config.yaml の conditions）:
  L0 自由に撮った動画1本（video.mp4）
    video-native:gemini@<fps>      動画をそのまま渡す（音声つき。動画を直接受け取れるのは Gemini のみ）
    video-frames:<provider>        一定間隔で切り出したフレームを画像で渡す（全社共通の同じフレーム）
  L1 段を声で言いながら撮った動画1本（video_narrated.mp4）
    narrated-native:gemini@<fps>   音声も手がかりにできる
    narrated-frames:<provider>     フレームだけ（声は使えない）。L0との差で「撮り方の差」を見る
  L2 家具ごとに正面＋段ごとの写真（photos/<家具>/front.jpg, 01.jpg, ...）
    photos:<provider>
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

import os

import yaml

from . import prompts
from .providers import PROVIDERS

IMG_EXT = {".jpg", ".jpeg", ".png", ".heic", ".webp"}
VID_EXT = [".mp4", ".mov", ".m4v"]
LEVEL = {"video": "L0 動画1本", "narrated": "L1 声で段を言う動画", "photos": "L2 段ごとの写真"}


# ------------------------------------------------------------------ APIキー
KEY_ENV = {"openai": ["OPENAI_API_KEY"], "gemini": ["GEMINI_API_KEY", "GOOGLE_API_KEY"]}


def load_dotenv(path: Path = Path(".env")):
    """recog-bench/.env の KEY=VALUE を環境変数に読み込む（既に設定済みの値は上書きしない）。"""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        v = v.strip().strip('"').strip("'")
        if v:
            os.environ.setdefault(k.strip(), v)


def has_key(prov: str) -> bool:
    # Claude は ant auth login のログインでも動くので、キーが無くても試す
    return any(os.environ.get(k) for k in KEY_ENV.get(prov, ["_always"])) if prov in KEY_ENV else True


# ------------------------------------------------------------------ 入力の読み込み
def find_video(case_dir: Path, stem: str) -> Path | None:
    return next((case_dir / f"{stem}{ext}" for ext in VID_EXT if (case_dir / f"{stem}{ext}").exists()), None)


def load_case(case_dir: Path) -> dict:
    photos = []
    pdir = case_dir / "photos"
    if pdir.is_dir():
        for fdir in sorted(d for d in pdir.iterdir() if d.is_dir()):
            imgs = sorted(p for p in fdir.iterdir() if p.suffix.lower() in IMG_EXT)
            front = [p for p in imgs if p.stem == "front"]
            shelves = [p for p in imgs if p.stem != "front"]
            photos.append({"name": fdir.name, "front": front[0] if front else None, "shelves": shelves})
    truth_path = case_dir / "truth.yaml"
    return {
        "name": case_dir.name,
        "video": find_video(case_dir, "video"),
        "narrated": find_video(case_dir, "video_narrated"),
        "photos": photos,
        "truth": yaml.safe_load(truth_path.read_text(encoding="utf-8")) if truth_path.exists() else None,
    }


def extract_frames(video: Path, out_dir: Path, fps: float, max_frames: int) -> list[tuple[float, Path]]:
    """ffmpeg で fps 間隔に切り出し、max_frames を超えたら等間隔に間引く。(秒, パス) のリストを返す。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(video), "-vf", f"fps={fps}",
                    "-q:v", "3", str(out_dir / "f_%05d.jpg")], check=True)
    frames = [((i + 0.5) / fps, p) for i, p in enumerate(sorted(out_dir.glob("f_*.jpg")))]
    if len(frames) > max_frames:
        step = len(frames) / max_frames
        frames = [frames[int(i * step)] for i in range(max_frames)]
    return frames


def frames_input(frames):
    """フレームの前に「12秒目」のラベルを挟む。"""
    parts = []
    for t, p in frames:
        parts += [{"text": f"{t:.0f}秒目"}, str(p)]
    return parts


def photos_input(photos):
    parts = []
    for i, f in enumerate(photos, 1):
        if f["front"]:
            parts += [{"text": f"家具{i}（{f['name']}）の正面"}, str(f["front"])]
        for j, s in enumerate(f["shelves"], 1):
            parts += [{"text": f"家具{i}（{f['name']}）の上から{j}段目を開けたところ"}, str(s)]
    return parts


def parse_json(text: str):
    text = text.strip()
    m = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if m:
        text = m.group(1)
    start, end = text.find("{"), text.rfind("}")
    return json.loads(text[start:end + 1])


# ------------------------------------------------------------------ モック（APIキー無しで配線を確かめる用）
def mock_call(model, prompt, images=None, video=None, **_):
    if "照合してください" in prompt:
        return json.dumps({"furniture_map": {"F1": "T1"},
                           "matches": [{"pred_furniture": "F1", "pred_compartment": 1, "pred_item": "単三電池",
                                        "truth_furniture": "T1", "truth_compartment": 1, "truth_item": "単三電池"}],
                           "suggestions": [{"item": "単三電池", "real": True, "useful": 4}]},
                          ensure_ascii=False), {"input_tokens": 0, "output_tokens": 0}
    pred = {"furniture": [{"id": "F1", "type": "チェスト", "where": "壁際", "compartments": [
        {"index": 1, "label": "上から1段目", "items": [{"name": "単三電池", "category": "電池", "count": 4}]},
        {"index": 2, "label": "上から2段目", "items": []}]}],
            "suggestions": [{"item": "単三電池", "from": {"furniture_id": "F1", "compartment": 1},
                             "to": {"furniture_id": "F1", "compartment": 2}, "reason": "テスト"}]}
    n = len([p for p in (images or []) if not isinstance(p, dict)]) or 1
    return json.dumps(pred, ensure_ascii=False), {"input_tokens": 1000 * n, "output_tokens": 300}


# ------------------------------------------------------------------ run
def run(args):
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    data = Path(args.data)
    out_root = Path(args.out) / datetime.now().strftime("%Y%m%d-%H%M%S")
    cases = [load_case(d) for d in sorted(data.iterdir())
             if d.is_dir() and not d.name.startswith("_") and (not args.only or d.name in args.only)]
    if not cases:
        sys.exit(f"{data}/ に家具のフォルダがありません（_ で始まるフォルダは見本として飛ばします）")
    tmp = Path(tempfile.mkdtemp(prefix="frames-"))
    fcfg = cfg.get("frames", {})
    for case in cases:
        frames = {}
        for src in ("video", "narrated"):
            if case[src] and any(c.startswith(f"{src}-frames") for c in cfg["conditions"]):
                frames[src] = extract_frames(case[src], tmp / case["name"] / src,
                                             fcfg.get("fps", 1), fcfg.get("max_frames", 40))
        for cond in cfg["conditions"]:
            kind, _, rest = cond.partition(":")
            prov, _, fps = rest.partition("@")
            src, _, mode = kind.partition("-")
            model = cfg["models"][prov]
            if not args.mock and not has_key(prov):
                print(f"[skip] {case['name']} {cond}: {prov} のAPIキーが .env にありません")
                continue
            if src in ("video", "narrated"):
                if not case[src]:
                    print(f"[skip] {case['name']} {cond}: {'video' if src == 'video' else 'video_narrated'}.mp4 がありません")
                    continue
                vprompt = prompts.VIDEO_PROMPT if src == "video" else prompts.NARRATED_PROMPT
                if mode == "native":
                    kw = {"video": str(case[src]), "prompt": vprompt, "fps": float(fps) if fps else None}
                elif mode == "frames":
                    fr = frames[src]
                    interval = f"{(fr[1][0] - fr[0][0]) if len(fr) > 1 else 1:.1f}"
                    kw = {"images": frames_input(fr),
                          "prompt": prompts.FRAMES_PROMPT.replace("{n}", str(len(fr))).replace("{interval}", interval)}
                else:
                    sys.exit(f"不明な条件: {cond}")
            elif kind == "photos":
                if not case["photos"]:
                    print(f"[skip] {case['name']} {cond}: photos/ がありません"); continue
                kw = {"images": photos_input(case["photos"]), "prompt": prompts.PHOTOS_PROMPT}
            else:
                sys.exit(f"不明な条件: {cond}")
            fn = mock_call if args.mock else PROVIDERS[prov]
            for rep in range(args.repeat):
                tag = f"{cond.replace(':', '_').replace('@', '_fps')}__r{rep + 1}"
                out = out_root / case["name"] / f"{tag}.json"
                out.parent.mkdir(parents=True, exist_ok=True)
                rec = {"case": case["name"], "condition": cond, "level": LEVEL[src if src != "photos" else "photos"],
                       "model": model, "repeat": rep + 1,
                       "n_images": len([p for p in (kw.get("images") or []) if not isinstance(p, dict)])}
                t0 = time.time()
                try:
                    text, usage = fn(model=model, **kw)
                    rec.update(latency_s=round(time.time() - t0, 1), usage=usage, raw=text)
                    rec["pred"] = parse_json(text)
                except Exception as e:  # 1条件の失敗で全体を止めない
                    rec.update(latency_s=round(time.time() - t0, 1), error=f"{type(e).__name__}: {e}")
                out.write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
                status = "ERROR " + rec["error"][:100] if "error" in rec else f"{rec['latency_s']}s"
                print(f"[done] {case['name']} {cond} r{rep + 1}: {status}")
    shutil.copy(args.config, out_root / "config.yaml")
    shutil.rmtree(tmp, ignore_errors=True)
    print(f"\n結果: {out_root}\n次: python -m bench.bench score --results {out_root}")


# ------------------------------------------------------------------ score
def fmt_house(furniture, prefix):
    lines = []
    for i, f in enumerate(furniture, 1):
        fid = f.get("id") or f"{prefix}{i}"
        lines.append(f"[{fid}] {f.get('type', '')}（{f.get('where', '')}）")
        for j, c in enumerate(f.get("compartments", []), 1):
            names = [it["name"] if isinstance(it, dict) else str(it) for it in c.get("items") or []]
            lines.append(f"  {c.get('index', j)}. {c.get('label', '')}: " + ("、".join(names) if names else "（なし）"))
    return "\n".join(lines)


def fmt_suggestions(sugs):
    return "\n".join(f"- {s.get('item')}: {s.get('from')} → {s.get('to')}（{s.get('reason', '')}）" for s in sugs) or "（なし）"


def score(args):
    res_root = Path(args.results)
    cfg = yaml.safe_load((res_root / "config.yaml").read_text(encoding="utf-8"))
    judge_model = cfg.get("judge_model", "claude-opus-5-5")
    judge = mock_call if args.mock else PROVIDERS["claude"]
    rows = []
    for f in sorted(res_root.glob("*/*.json")):
        if f.name.endswith(".judge.json"):
            continue
        rec = json.loads(f.read_text(encoding="utf-8"))
        truth = load_case(Path(args.data) / rec["case"])["truth"]
        row = {k: rec.get(k) for k in ("case", "level", "condition", "model", "repeat", "n_images", "latency_s")}
        row.update(input_tokens=(rec.get("usage") or {}).get("input_tokens"),
                   output_tokens=(rec.get("usage") or {}).get("output_tokens"))
        if "error" in rec or not truth:
            row["note"] = rec.get("error", "truth.yaml がありません")
            rows.append(row); continue
        t_furn = [{"id": t.get("id") or f"T{i}", **t} for i, t in enumerate(truth["furniture"], 1)]
        p_furn = rec["pred"].get("furniture", [])
        sugs = rec["pred"].get("suggestions", [])
        n_truth = sum(len(c.get("items") or []) for t in t_furn for c in t["compartments"])
        n_pred = sum(len(c.get("items") or []) for p in p_furn for c in p.get("compartments", []))
        jpath = f.with_suffix(".judge.json")
        if jpath.exists():
            j = json.loads(jpath.read_text(encoding="utf-8"))
        else:
            jp = prompts.JUDGE_PROMPT.format(
                truth=fmt_house(t_furn, "T"),
                pred=fmt_house(p_furn, "F") + "\n\n移動提案:\n" + fmt_suggestions(sugs))
            jtext, _ = judge(model=judge_model, prompt=jp, effort="medium")
            j = parse_json(jtext)
            jpath.write_text(json.dumps(j, ensure_ascii=False, indent=2), encoding="utf-8")
        fmap = {k: v for k, v in (j.get("furniture_map") or {}).items() if v}
        seen, matched, placed = set(), 0, 0
        for m in j.get("matches", []):
            key = (m.get("truth_furniture"), m.get("truth_compartment"), m.get("truth_item"))
            if key in seen:
                continue
            seen.add(key)
            matched += 1
            placed += int(fmap.get(m.get("pred_furniture")) == m.get("truth_furniture")
                          and m.get("pred_compartment") == m.get("truth_compartment"))
        # 段数が合っている家具の割合（対応付いた家具のみ）
        t_by_id = {t["id"]: t for t in t_furn}
        comp_ok = [int(len(p.get("compartments", [])) == len(t_by_id[fmap[p.get("id")]]["compartments"]))
                   for p in p_furn if fmap.get(p.get("id")) in t_by_id]
        js = j.get("suggestions") or []
        pct = lambda a, b: round(a / b, 3) if b else None
        row.update(
            furniture_truth=len(t_furn), furniture_pred=len(p_furn),
            furniture_found=pct(len(set(fmap.values()) & set(t_by_id)), len(t_furn)),  # 家具を見つけた割合
            compartments_ok=pct(sum(comp_ok), len(t_furn)),                            # 段数まで合った家具の割合
            item_recall=pct(matched, n_truth),        # 物を見つけた割合（場所は問わない）
            placement_acc=pct(placed, n_truth),       # 正しい家具・正しい段で見つけた割合 ← 本命
            precision=pct(matched, n_pred),           # 予測のうち実在した割合（幻覚の少なさ）
            misplaced=matched - placed,
            suggestions=len(sugs),
            sugg_real=pct(sum(1 for s in js if s.get("real")), len(js)),   # 提案の物が本当に移動元にあった割合
            sugg_useful=round(sum(s.get("useful", 0) for s in js) / len(js), 2) if js else None,  # 有用さ 1〜5
        )
        rows.append(row)

    fields = ["case", "level", "condition", "model", "repeat", "n_images", "latency_s", "input_tokens",
              "output_tokens", "furniture_truth", "furniture_pred", "furniture_found", "compartments_ok",
              "item_recall", "placement_acc", "precision", "misplaced", "suggestions", "sugg_real", "sugg_useful", "note"]
    with open(res_root / "scores.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields); w.writeheader(); w.writerows(rows)

    keys = ("furniture_found", "compartments_ok", "placement_acc", "item_recall", "precision",
            "sugg_real", "sugg_useful", "latency_s", "input_tokens")
    agg = {}
    for r in rows:
        a = agg.setdefault((r["level"], r["condition"]), {"n": 0, "err": 0, "vals": {}})
        a["n"] += 1
        if r.get("note"):
            a["err"] += 1; continue
        for k in keys:
            if r.get(k) is not None:
                a["vals"].setdefault(k, []).append(r[k])
    avg = lambda xs: sum(xs) / len(xs) if xs else None
    pct = lambda x: f"{x * 100:.0f}%" if x is not None else "-"
    num = lambda x, d=0: f"{x:.{d}f}" if x is not None else "-"
    lines = ["| レベル | 条件 | モデル | 家具を見つけた | 段数が合った | **正しい段で物を見つけた** | 物を見つけた（場所不問） | 予測の正確さ | 提案の物が実在 | 提案の有用さ(1-5) | 秒 | 入力トークン | 実行/失敗 |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for (level, cond), a in sorted(agg.items(), key=lambda kv: (kv[0][0], -(avg(kv[1]["vals"].get("placement_acc", [])) or 0))):
        v = {k: avg(x) for k, x in a["vals"].items()}
        prov = cond.split(":")[1].split("@")[0]
        lines.append(f"| {level} | {cond} | {cfg['models'][prov]} | {pct(v.get('furniture_found'))} | "
                     f"{pct(v.get('compartments_ok'))} | **{pct(v.get('placement_acc'))}** | {pct(v.get('item_recall'))} | "
                     f"{pct(v.get('precision'))} | {pct(v.get('sugg_real'))} | {num(v.get('sugg_useful'), 1)} | "
                     f"{num(v.get('latency_s'))} | {num(v.get('input_tokens'))} | {a['n']}/{a['err']} |")
    report = ("# 認識実験の結果\n\n"
              "「正しい段で物を見つけた」と「物を見つけた（場所不問）」の差が、段の取り違えです。"
              "L0で足りない指標を、L1・L2がどこまで補うかを見てください。\n\n" + "\n".join(lines) + "\n")
    (res_root / "report.md").write_text(report, encoding="utf-8")
    print(report)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--data", default="data"); r.add_argument("--config", default="config.yaml")
    r.add_argument("--out", default="results"); r.add_argument("--only", nargs="*")
    r.add_argument("--repeat", type=int, default=1); r.add_argument("--mock", action="store_true")
    s = sub.add_parser("score")
    s.add_argument("--results", required=True); s.add_argument("--data", default="data")
    s.add_argument("--mock", action="store_true")
    args = ap.parse_args()
    load_dotenv()
    run(args) if args.cmd == "run" else score(args)


if __name__ == "__main__":
    main()
