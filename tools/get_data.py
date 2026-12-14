"""Download the public test texts into data/, at the exact revisions the results were measured with.

    python tools/get_data.py

Each line of data-manifest.txt is: dataset, revision, file in the dataset, size in bytes.
The local name is the dataset with "/" turned into "_", two underscores, and the file path with "/" turned into "_",
minus the shard suffix, which is how tany looks the files up.
"""
import os
import re
import shutil

from huggingface_hub import hf_hub_download

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(os.path.dirname(HERE), "data")


def local_name(repo, path):
    stem = re.sub(r"-\d{5}-of-\d{5}(-[0-9a-f]+)?\.parquet$", ".parquet", path)
    return f"{repo.replace('/', '_')}__{stem.replace('/', '_')}"


def main():
    os.makedirs(DATA, exist_ok=True)
    for line in open(os.path.join(HERE, "data-manifest.txt"), encoding="utf-8"):
        if not line.strip():
            continue
        repo, rev, path, size = line.split()
        out = os.path.join(DATA, local_name(repo, path))
        if os.path.exists(out) and os.path.getsize(out) == int(size):
            print("have", os.path.basename(out))
            continue
        got = hf_hub_download(repo, path, repo_type="dataset", revision=rev)
        if os.path.getsize(got) != int(size):
            raise SystemExit(f"{repo} {path}: size {os.path.getsize(got)}, expected {size}")
        shutil.copyfile(got, out)
        print("got ", os.path.basename(out))


if __name__ == "__main__":
    main()
