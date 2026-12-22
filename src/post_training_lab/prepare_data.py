"""Download MASSIVE vi-VN (CC BY 4.0), verify its checksum, write chat-formatted JSONL files."""

from __future__ import annotations

import hashlib
import json
import tarfile
import urllib.request
from pathlib import Path

from .config import config_parser, load_config
from .formatting import assistant, build_prompt, build_schema, row_to_gold, split_rows, target_json
from .runlog import write_json, write_jsonl


def download(url: str, sha256: str, target: Path) -> Path:
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_suffix(".part")
        print(f"downloading {url}")
        urllib.request.urlretrieve(url, partial)
        partial.rename(target)
    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    if digest != sha256:
        raise RuntimeError(f"{target}: checksum mismatch, got {digest}. Delete it and retry.")
    return target


def read_locale(archive: Path, member: str) -> list[dict]:
    with tarfile.open(archive) as tar:
        return [json.loads(line) for line in tar.extractfile(member)]


def main() -> None:
    args = config_parser(__doc__, "configs/data.yaml").parse_args()
    cfg = load_config(
        args.config, {"seed", "url", "sha256", "member", "raw_dir", "out_dir", "n_sft"}
    )
    archive = download(cfg["url"], cfg["sha256"], Path(cfg["raw_dir"]) / "massive-1.1.tar.gz")
    rows = read_locale(archive, cfg["member"])
    golds = {r["id"]: row_to_gold(r) for r in rows}
    schema = build_schema(list(golds.values()))
    splits = split_rows(rows, cfg["n_sft"], cfg["seed"])

    out = Path(cfg["out_dir"])
    write_json(out / "schema.json", schema)
    for name, part in splits.items():
        examples = []
        for row in part:
            gold = golds[row["id"]]
            examples.append(
                {
                    "id": row["id"],
                    "utterance": row["utt"],
                    "gold": gold,
                    "prompt": build_prompt(row["utt"], schema),
                    "completion": assistant(target_json(gold)),
                }
            )
        write_jsonl(out / f"{name}.jsonl", examples)
        print(f"{name:>9}: {len(examples)} rows")


if __name__ == "__main__":
    main()
