"""Explicit, revision-pinned download of ProLong MDS assets; not called by training."""

import argparse
import json

from prepare_data import HOME, REPO, REVISION, SUBSETS


def verify_snapshot(destination):
    count = total = 0
    for subset in SUBSETS:
        directory = destination / subset
        index = json.loads((directory / "index.json").read_text())
        for shard in index["shards"]:
            raw = shard["raw_data"]
            path = directory / raw["basename"]
            if not path.is_file() or path.stat().st_size != raw["bytes"]:
                raise ValueError(f"Missing/incomplete ProLong shard: {path}")
            count += 1
            total += raw["bytes"]
    return {"shards": count, "bytes": total}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata-only", action="store_true",
                        help="Download README and indices, not the ~31B-token corpus")
    args = parser.parse_args()
    from huggingface_hub import HfApi, hf_hub_download

    destination = HOME / "experiments/prolong128k/data/source"
    destination.mkdir(parents=True, exist_ok=True)
    if args.metadata_only:
        files = ["README.md", *[f"{subset}/index.json" for subset in SUBSETS]]
    else:
        files = HfApi().list_repo_files(REPO, repo_type="dataset", revision=REVISION)
    for number, filename in enumerate(files, 1):
        hf_hub_download(repo_id=REPO, repo_type="dataset", revision=REVISION,
                        filename=filename, local_dir=destination)
        if number % 25 == 0 or number == len(files):
            print(f"[DOWNLOAD] {number}/{len(files)} repository files verified/reused", flush=True)
    verified = {} if args.metadata_only else verify_snapshot(destination)
    temporary = destination / "SOURCE.json.tmp"
    temporary.write_text(json.dumps({
        "repo": REPO, "revision": REVISION, "metadata_only": args.metadata_only,
        **verified,
    }, indent=2) + "\n")
    temporary.replace(destination / "SOURCE.json")
    print(f"{'Metadata only' if args.metadata_only else 'Full snapshot'}: {destination}")


if __name__ == "__main__":
    main()
