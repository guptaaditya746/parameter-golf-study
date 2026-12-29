"""Stage the single training shard, tokenizer and complete validation input."""
from argparse import ArgumentParser
import hashlib
import json
from pathlib import Path
import subprocess


def stage(root):
    root.mkdir(exist_ok=True,parents=True)
    metadata=json.loads(Path("results/inputs.json").read_text())
    for name,file in metadata["files"].items():
        target=root/name
        url=f"https://huggingface.co/datasets/{metadata['id']}/resolve/{metadata['revision']}/{file['path']}"
        if target.exists():
            if hashlib.sha256(target.read_bytes()).hexdigest()!=file["sha256"]:
                raise ValueError(f"{name} already exists with different contents")
            continue
        partial=target.with_suffix(".part")
        subprocess.run(["curl","-fsSL","--retry","1","--max-filesize",str(file["bytes"]),
                        "--max-time","180",url,"-o",str(partial)],check=True,timeout=375)
        if hashlib.sha256(partial.read_bytes()).hexdigest()!=file["sha256"]:
            raise ValueError(f"unverified {name}")
        partial.replace(target)


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("folder",type=Path)
    stage(p.parse_args().folder)
