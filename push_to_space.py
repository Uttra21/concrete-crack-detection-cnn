"""Publish the Gradio app to a Hugging Face Space.

    pip install huggingface_hub
    huggingface-cli login            # paste a token with "write" access
    python deploy/push_to_space.py YOUR_HF_USERNAME/concrete-crack-detection

Creates the Space if needed and uploads only what the app needs:
app.py, src/, models/crack_cnn.pth, examples/, requirements and the Space card.
"""

import shutil
import sys
import tempfile
from pathlib import Path

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parent.parent

SPACE_REQUIREMENTS = """\
torch
torchvision
numpy
Pillow
gradio>=4.44
"""


def main():
    if len(sys.argv) != 2 or "/" not in sys.argv[1]:
        sys.exit("Usage: python deploy/push_to_space.py <hf-username>/<space-name>")
    repo_id = sys.argv[1]

    model = ROOT / "models" / "crack_cnn.pth"
    if not model.exists():
        sys.exit("models/crack_cnn.pth is missing. Run the notebook first and copy the file in.")

    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        shutil.copy(ROOT / "app.py", out)
        shutil.copytree(ROOT / "src", out / "src", ignore=shutil.ignore_patterns("__pycache__"))
        (out / "models").mkdir()
        shutil.copy(model, out / "models")
        if (ROOT / "examples").exists():
            shutil.copytree(ROOT / "examples", out / "examples")
        (out / "requirements.txt").write_text(SPACE_REQUIREMENTS)
        shutil.copy(ROOT / "deploy" / "space_README.md", out / "README.md")

        api = HfApi()
        api.create_repo(repo_id, repo_type="space", space_sdk="gradio", exist_ok=True)
        api.upload_folder(repo_id=repo_id, repo_type="space", folder_path=out,
                          commit_message="Deploy crack detection app")

    print(f"Done. The Space builds in a minute or two: https://huggingface.co/spaces/{repo_id}")


if __name__ == "__main__":
    main()
