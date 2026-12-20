# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "huggingface_hub>=0.30",
#   "torch>=2.4",
# ]
# [tool.hf-jobs]
# flavor = "a10g-small"
# timeout = "4h"
# secrets = ["HF_TOKEN"]
# ///
"""Launch a complete ChrissyGPT training run from random initialization."""
from __future__ import annotations
import argparse, os, subprocess, sys, tempfile
from pathlib import Path
from huggingface_hub import HfApi, hf_hub_download

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--dataset-repo",required=True)
    p.add_argument("--train-file",default="train.jsonl")
    p.add_argument("--validation-file",default="validation.jsonl")
    p.add_argument("--model-repo",required=True)
    p.add_argument("--epochs",type=int,default=3)
    p.add_argument("--batch-size",type=int,default=8)
    p.add_argument("--context",type=int,default=256)
    p.add_argument("--width",type=int,default=256)
    p.add_argument("--layers",type=int,default=4)
    p.add_argument("--heads",type=int,default=4)
    p.add_argument("--revision",default="main")
    p.add_argument("--private",action="store_true")
    a=p.parse_args()
    token=os.environ.get("HF_TOKEN")
    if not token: raise SystemExit("HF_TOKEN secret was not provided to this Hugging Face Job.")
    with tempfile.TemporaryDirectory(prefix="chrissy-from-scratch-") as tmp:
        root=Path(tmp); source=root/"Chrissy-Ai"
        subprocess.run(["git","clone","--no-checkout","--depth","1","https://github.com/mamabebeto001-dotcom/Chrissy-Ai.git",str(source)],check=True)
        subprocess.run(["git","-C",str(source),"checkout",a.revision],check=True)
        data=root/"data"; data.mkdir()
        train=hf_hub_download(repo_id=a.dataset_repo,repo_type="dataset",filename=a.train_file,local_dir=str(data),token=token)
        validation=hf_hub_download(repo_id=a.dataset_repo,repo_type="dataset",filename=a.validation_file,local_dir=str(data),token=token)
        output=root/"chrissy-model"
        cmd=[sys.executable,str(source/"scripts"/"train_from_scratch.py"),"--data",train,"--data",validation,"--output",str(output),"--epochs",str(a.epochs),"--batch-size",str(a.batch_size),"--context",str(a.context),"--width",str(a.width),"--layers",str(a.layers),"--heads",str(a.heads)]
        subprocess.run(cmd,cwd=source,check=True)
        api=HfApi(token=token)
        api.create_repo(repo_id=a.model_repo,repo_type="model",private=a.private,exist_ok=True)
        api.upload_folder(repo_id=a.model_repo,repo_type="model",folder_path=str(output),commit_message="Upload ChrissyGPT model trained from random initialization")
        print(f"ChrissyGPT training run uploaded to Hugging Face: {a.model_repo}")
if __name__=="__main__": main()
