"""
Deploy the AI Assistant Arena to HuggingFace Spaces.

Usage:
    python deploy_to_hf.py --token YOUR_HF_TOKEN --username YOUR_HF_USERNAME

This script:
  1. Creates a new HF Space (or updates if it exists)
  2. Uploads all files from deployment/hf_space/
  3. Sets API key secrets (GROQ_API_KEY, GEMINI_API_KEY)
"""

import argparse
import os
import sys
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()


def main():
    parser = argparse.ArgumentParser(description="Deploy to HuggingFace Spaces")
    parser.add_argument("--token", required=True, help="HuggingFace access token")
    parser.add_argument("--username", required=True, help="HuggingFace username")
    parser.add_argument("--space-name", default="ai-assistant-arena", help="Space name")
    args = parser.parse_args()

    from huggingface_hub import HfApi, SpaceHardware

    api = HfApi(token=args.token)
    repo_id = f"{args.username}/{args.space_name}"
    space_dir = Path(__file__).parent / "deployment" / "hf_space"

    # Step 1: Create Space
    print(f"📦 Creating Space: {repo_id}")
    try:
        api.create_repo(
            repo_id=repo_id,
            repo_type="space",
            space_sdk="gradio",
            private=False,
            exist_ok=True,
        )
        print(f"✅ Space created/verified: https://huggingface.co/spaces/{repo_id}")
    except Exception as e:
        print(f"❌ Failed to create space: {e}")
        sys.exit(1)

    # Step 2: Upload files
    print(f"📤 Uploading files from {space_dir}...")
    try:
        api.upload_folder(
            folder_path=str(space_dir),
            repo_id=repo_id,
            repo_type="space",
        )
        print("✅ Files uploaded successfully")
    except Exception as e:
        print(f"❌ Upload failed: {e}")
        sys.exit(1)

    # Step 3: Set secrets
    groq_key = os.getenv("GROQ_API_KEY", "")
    gemini_key = os.getenv("GEMINI_API_KEY", "")

    if groq_key:
        print("🔑 Setting GROQ_API_KEY secret...")
        try:
            api.add_space_secret(repo_id=repo_id, key="GROQ_API_KEY", value=groq_key)
            print("✅ GROQ_API_KEY set")
        except Exception as e:
            print(f"⚠️ Could not set GROQ_API_KEY secret: {e}")
    else:
        print("⚠️ GROQ_API_KEY not found in .env — set it manually in Space settings")

    if gemini_key:
        print("🔑 Setting GEMINI_API_KEY secret...")
        try:
            api.add_space_secret(repo_id=repo_id, key="GEMINI_API_KEY", value=gemini_key)
            print("✅ GEMINI_API_KEY set")
        except Exception as e:
            print(f"⚠️ Could not set GEMINI_API_KEY secret: {e}")
    else:
        print("⚠️ GEMINI_API_KEY not found in .env — set it manually in Space settings")

    print(f"\n🚀 Deployment complete!")
    print(f"   🌐 URL: https://huggingface.co/spaces/{repo_id}")
    print(f"   ⏳ The Space will take 1-2 minutes to build and start.")
    print(f"\n   If secrets were not set automatically, add them at:")
    print(f"   https://huggingface.co/spaces/{repo_id}/settings")


if __name__ == "__main__":
    main()
