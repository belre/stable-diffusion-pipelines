#!/usr/bin/env python3
"""ComfyUI の `generation_log.json` を使って生成画像を簡易フィルタリング・振り分けするローカル CLI。

Python 標準ライブラリのみで動作します（追加パッケージ不要）。

使用例:
  # 1. スロット分布の確認（ファイル操作なし）
  python comfyui/filter_outputs.py --input-dir ./20261125_224144 --summary

  # 2. upper body かつ from below / from above の画像を抽出して framing/angle 別に仕分け
  python comfyui/filter_outputs.py ^
    --input-dir ./20261125_224144 ^
    --output-dir ./filtered_upper ^
    --framing "upper body" ^
    --angle "from below,from above" ^
    --group-by framing,angle

  # 3. 複数バッチフォルダをまとめて検索し、dry-run で件数だけ確認
  python comfyui/filter_outputs.py ^
    --input-dir ./maniol-elvish ^
    --framing "upper body" ^
    --orientation "from side,profile,looking back" ^
    --dry-run
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
from collections import Counter
from pathlib import Path

SLOT_NAMES = ("framing", "orientation", "angle", "emotion", "posture")


def _normalize_token(val: str | None) -> str:
    if val is None:
        return "none"
    s = str(val).strip().lower()
    return s if s else "none"


def _sanitize_dirname(val: str | None) -> str:
    s = _normalize_token(val)
    s = re.sub(r"[^a-z0-9_\-]+", "_", s)
    return s.strip("_") or "none"


def _parse_csv_values(raw: str | None) -> set[str] | None:
    if raw is None:
        return None
    vals = {_normalize_token(v) for v in raw.split(",") if v.strip()}
    # "eye_level" / "eye-level" を angle 未指定 ("none") の別名としても扱う
    if "eye_level" in vals or "eye-level" in vals:
        vals.add("none")
    return vals or None


def discover_logs(input_dir: Path) -> list[Path]:
    """単一バッチフォルダまたは親フォルダ配下の `generation_log.json` を列挙する。"""
    direct = input_dir / "generation_log.json"
    if direct.is_file():
        return [direct]
    return sorted(input_dir.rglob("generation_log.json"))


def load_entries(log_paths: list[Path]) -> list[dict]:
    """`generation_log.json` から画像単位のレコード一覧を読み込む。"""
    entries: list[dict] = []
    for log_path in log_paths:
        batch_dir = log_path.parent
        data = json.loads(log_path.read_text(encoding="utf-8"))
        run_tag = str(data.get("run_tag") or batch_dir.name)
        character = str(data.get("character") or "")

        for cyc in data.get("cycles", []):
            slots = cyc.get("selected_slots") or {}
            pos = str(cyc.get("positive_prompt") or "")
            neg = str(cyc.get("negative_prompt") or "")
            cycle_no = cyc.get("cycle")
            for fname in cyc.get("output_files", []):
                img_path = batch_dir / fname
                entries.append(
                    {
                        "character": character,
                        "run_tag": run_tag,
                        "cycle": cycle_no,
                        "file_name": fname,
                        "file_path": img_path,
                        "exists": img_path.is_file(),
                        "slots": {k: slots.get(k) for k in SLOT_NAMES},
                        "positive_prompt": pos,
                        "negative_prompt": neg,
                    }
                )
    return entries


def print_summary(entries: list[dict]) -> None:
    n_total = len(entries)
    n_exist = sum(1 for e in entries if e["exists"])
    print(f"=== generation_log サマリー: 全 {n_total} 枚 (実ファイル確認: {n_exist} 枚) ===")

    for slot in SLOT_NAMES:
        cnt = Counter(_normalize_token(e["slots"].get(slot)) for e in entries)
        print(f"\n[{slot}]")
        for k, v in cnt.most_common():
            print(f"  {k:24s}: {v:5d} ({v / max(n_total, 1) * 100:5.1f}%)")

    combo = Counter(
        (
            _normalize_token(e["slots"].get("framing")),
            _normalize_token(e["slots"].get("angle")),
        )
        for e in entries
    )
    print("\n[framing × angle]")
    for (fr, an), v in combo.most_common():
        print(f"  {fr:16s} × {an:14s}: {v:5d}")


def filter_entries(
    entries: list[dict],
    slot_filters: dict[str, set[str] | None],
    exclude_rules: list[tuple[str, set[str]]],
    prompt_contains: list[str],
    prompt_excludes: list[str],
    only_existing: bool = True,
) -> list[dict]:
    matched: list[dict] = []
    for e in entries:
        if only_existing and not e["exists"]:
            continue

        ok = True
        for slot_name, allowed in slot_filters.items():
            if allowed is not None:
                val = _normalize_token(e["slots"].get(slot_name))
                if val not in allowed:
                    ok = False
                    break
        if not ok:
            continue

        for slot_name, banned in exclude_rules:
            val = _normalize_token(e["slots"].get(slot_name))
            if val in banned:
                ok = False
                break
        if not ok:
            continue

        pos_lower = e["positive_prompt"].lower()
        if any(kw.lower() not in pos_lower for kw in prompt_contains):
            continue
        if any(kw.lower() in pos_lower for kw in prompt_excludes):
            continue

        matched.append(e)
    return matched


def export_filtered(
    entries: list[dict],
    output_dir: Path,
    group_by: list[str],
    mode: str = "copy",
    prefix_run_tag: bool = False,
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_rows = []
    used_dsts: set[Path] = set()

    for e in entries:
        src: Path = e["file_path"]
        sub_parts = [_sanitize_dirname(e["slots"].get(k)) for k in group_by]
        dst_dir = output_dir.joinpath(*sub_parts) if sub_parts else output_dir
        dst_dir.mkdir(parents=True, exist_ok=True)

        out_name = f"{e['run_tag']}__{src.name}" if prefix_run_tag else src.name
        dst = dst_dir / out_name
        if dst in used_dsts:
            stem, suf = dst.stem, dst.suffix
            idx = 1
            while (dst_dir / f"{stem}__{idx}{suf}") in used_dsts:
                idx += 1
            dst = dst_dir / f"{stem}__{idx}{suf}"
        used_dsts.add(dst)

        if mode == "copy":
            shutil.copy2(src, dst)
        elif mode == "move":
            shutil.move(str(src), str(dst))
        elif mode == "hardlink":
            if dst.exists():
                dst.unlink()
            os.link(src, dst)
        else:
            raise ValueError(f"Unknown mode: {mode}")

        manifest_rows.append(
            {
                "run_tag": e["run_tag"],
                "cycle": e["cycle"],
                "file_name": e["file_name"],
                "output_rel_path": str(dst.relative_to(output_dir)).replace("\\", "/"),
                **{k: e["slots"].get(k) or "" for k in SLOT_NAMES},
                "positive_prompt": e["positive_prompt"],
            }
        )

    manifest_path = output_dir / "filtered_manifest.csv"
    fieldnames = [
        "run_tag",
        "cycle",
        "file_name",
        "output_rel_path",
        *SLOT_NAMES,
        "positive_prompt",
    ]
    with manifest_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(manifest_rows)

    return manifest_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="ComfyUI generation_log.json を使った生成画像の簡易フィルタリングツール"
    )
    parser.add_argument(
        "--input-dir",
        required=True,
        type=Path,
        help="generation_log.json を含むフォルダ（親フォルダ指定で再帰検索も可）",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="抽出した画像の出力先フォルダ（未指定時は件数確認のみ）",
    )
    parser.add_argument(
        "--summary",
        action="store_true",
        help="スロット別の件数サマリーを表示して終了する",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="ファイルコピーせずマッチ件数と先頭サンプルのみ表示する",
    )

    # スロット一致条件（カンマ区切りで OR、複数フラグ併用で AND）
    for slot in SLOT_NAMES:
        parser.add_argument(
            f"--{slot}",
            default=None,
            help=f"{slot} スロットの許可値（カンマ区切りで複数指定可。未指定一致は 'none'）",
        )

    parser.add_argument(
        "--exclude",
        action="append",
        default=[],
        help="除外条件を `slot=val1,val2` 形式で指定（複数回指定可。例: --exclude framing=portrait）",
    )
    parser.add_argument(
        "--prompt-contains",
        action="append",
        default=[],
        help="positive_prompt に含むべきキーワード（複数回指定可）",
    )
    parser.add_argument(
        "--prompt-excludes",
        action="append",
        default=[],
        help="positive_prompt に含まれてはいけないキーワード（複数回指定可）",
    )
    parser.add_argument(
        "--group-by",
        default="",
        help="出力先をスロット別にサブフォルダ分けする軸（例: framing,angle / orientation,framing,angle）",
    )
    parser.add_argument(
        "--mode",
        choices=("copy", "move", "hardlink"),
        default="copy",
        help="出力時のファイル操作モード（デフォルト: copy）",
    )
    parser.add_argument(
        "--prefix-run-tag",
        action="store_true",
        help="出力ファイル名の先頭に `<run_tag>__` を付与する（複数バッチ時は自動有効）",
    )
    parser.add_argument(
        "--include-missing",
        action="store_true",
        help="実ファイルが存在しないログエントリも集計・dry-run に含める",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_dir: Path = args.input_dir
    if not input_dir.exists():
        raise SystemExit(f"入力フォルダが見つかりません: {input_dir}")

    log_paths = discover_logs(input_dir)
    if not log_paths:
        raise SystemExit(f"generation_log.json が見つかりません: {input_dir}")

    print(f"検出した generation_log.json: {len(log_paths)} 件")
    entries = load_entries(log_paths)

    if args.summary:
        print_summary(entries)
        return

    slot_filters = {slot: _parse_csv_values(getattr(args, slot)) for slot in SLOT_NAMES}

    exclude_rules: list[tuple[str, set[str]]] = []
    for raw_ex in args.exclude:
        if "=" not in raw_ex:
            raise SystemExit(f"--exclude は `slot=val1,val2` 形式で指定してください: {raw_ex}")
        k, v = raw_ex.split("=", 1)
        k = k.strip()
        if k not in SLOT_NAMES:
            raise SystemExit(f"未知のスロット名です: {k} (候補: {', '.join(SLOT_NAMES)})")
        vals = _parse_csv_values(v)
        if vals:
            exclude_rules.append((k, vals))

    only_existing = not args.include_missing and not (args.output_dir is None and args.dry_run)
    if args.output_dir is not None and not args.dry_run:
        only_existing = True

    matched = filter_entries(
        entries=entries,
        slot_filters=slot_filters,
        exclude_rules=exclude_rules,
        prompt_contains=args.prompt_contains,
        prompt_excludes=args.prompt_excludes,
        only_existing=only_existing,
    )

    print(f"フィルタ結果: {len(matched)} / {len(entries)} 枚が一致")
    if matched:
        combo = Counter(
            (
                _normalize_token(e["slots"].get("framing")),
                _normalize_token(e["slots"].get("orientation")),
                _normalize_token(e["slots"].get("angle")),
            )
            for e in matched
        )
        print("\n一致内訳 (framing / orientation / angle 上位 15):")
        for (fr, ori, an), cnt in combo.most_common(15):
            print(f"  {fr:14s} / {ori:20s} / {an:12s}: {cnt:4d}")

    if args.dry_run or args.output_dir is None:
        if args.output_dir is None and not args.dry_run:
            print("\n※ --output-dir 未指定のためファイル出力はスキップしました。")
        return

    group_by = [g.strip() for g in args.group_by.split(",") if g.strip()]
    for g in group_by:
        if g not in SLOT_NAMES:
            raise SystemExit(f"--group-by に未知のスロット名があります: {g}")

    prefix = args.prefix_run_tag or (len(log_paths) > 1)
    manifest_path = export_filtered(
        entries=matched,
        output_dir=args.output_dir,
        group_by=group_by,
        mode=args.mode,
        prefix_run_tag=prefix,
    )
    print(f"\n✅ 出力完了 ({args.mode}): {args.output_dir} ({len(matched)} 枚)")
    print(f"📄 マニフェスト: {manifest_path}")


if __name__ == "__main__":
    main()
