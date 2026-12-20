# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "huggingface_hub>=0.30,<1.0",
#   "torch>=2.4",
# ]
# [tool.hf-jobs]
# flavor = "a10g-small"
# timeout = "4h"
# secrets = ["HF_TOKEN"]
# ///
"""Hugging Face GPU Job: train ChrissyGPT from random initialization."""
from __future__ import annotations
import argparse, os, subprocess, sys, tempfile
from pathlib import Path
from huggingface_hub import HfApi, hf_hub_download

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--dataset-repo",required=True)
    p.add_argument("--train-file",default="train.txt")
    p.add_argument("--validation-file",default="validation.txt")
    p.add_argument("--model-repo",required=True)
    p.add_argument("--revision",default="main",help="Pinned Chrissy Git commit SHA")
    p.add_argument("--epochs",type=int,default=1)
    p.add_argument("--context",type=int,default=256)
    p.add_argument("--width",type=int,default=256)
    p.add_argument("--layers",type=int,default=4)
    p.add_argument("--heads",type=int,default=4)
    p.add_argument("--batch-size",type=int,default=8)
    p.add_argument("--steps",type=int,default=0)
    p.add_argument("--private",action="store_true")
    a=p.parse_args()
    token=os.environ.get("HF_TOKEN")
    if not token: raise SystemExit("HF_TOKEN secret was not provided to this Job.")
    with tempfile.TemporaryDirectory(prefix="chrissy-from-scratch-") as tmp:
        root=Path(tmp); source=root/"Chrissy-Ai"
        subprocess.run(["git","clone","--no-checkout","https://github.com/mamabebeto001-dotcom/Chrissy-Ai.git",str(source)],check=True)
        subprocess.run(["git","-C",str(source),"checkout",a.revision],check=True)
        data=root/"data"; data.mkdir()
        train=hf_hub_download(repo_id=a.dataset_repo,repo_type="dataset",filename=a.train_file,local_dir=str(data),token=token)
        val=hf_hub_download(repo_id=a.dataset_repo,repo_type="dataset",filename=a.validation_file,local_dir=str(data),token=token)
        out=root/"chrissy-model"
        command=[sys.executable,str(source/"scripts"/"train_from_scratch.py"),"--train",train,"--validation",val,"--output",str(out),"--epochs",str(a.epochs),"--context",str(a.context),"--width",str(a.width),"--layers",str(a.layers),"--heads",str(a.heads),"--batch-size",str(a.batch_size)]
        if a.steps: command.extend(["--steps",str(a.steps)])
        subprocess.run(command,cwd=source,check=True)
        api=HfApi(token=token)
        api.create_repo(repo_id=a.model_repo,repo_type="model",private=a.private,exist_ok=True)
        api.upload_folder(repo_id=a.model_repo,repo_type="model",folder_path=str(out),commit_message="Publish ChrissyGPT from-scratch checkpoint, tokenizer and manifest")
        print(f"ChrissyGPT checkpoint uploaded to https://huggingface.co/{a.model_repo}")
if __name__=="__main__": main()
