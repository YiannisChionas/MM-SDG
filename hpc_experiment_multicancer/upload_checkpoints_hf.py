"""Upload the final stage-1 (RNA -> 64x64) and stage-2 (SR -> 256x256)
checkpoints to a single Hugging Face Hub model repo, under stage1/ and
stage2/ subfolders. Uses the cached huggingface-cli login on this machine
(no token handled by this script)."""

import argparse

from huggingface_hub import HfApi


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-id", type=str, required=True)
    parser.add_argument("--stage1-checkpoint", type=str, required=True)
    parser.add_argument("--stage2-checkpoint", type=str, required=True)
    args = parser.parse_args()

    api = HfApi()
    api.create_repo(repo_id=args.repo_id, repo_type="model", exist_ok=True)

    print(f"Uploading stage-1 checkpoint from {args.stage1_checkpoint}", flush=True)
    api.upload_file(
        path_or_fileobj=args.stage1_checkpoint,
        path_in_repo="stage1/checkpoint.pt",
        repo_id=args.repo_id,
        repo_type="model",
    )
    print("Stage-1 checkpoint uploaded.", flush=True)

    print(f"Uploading stage-2 checkpoint from {args.stage2_checkpoint}", flush=True)
    api.upload_file(
        path_or_fileobj=args.stage2_checkpoint,
        path_in_repo="stage2/checkpoint.pt",
        repo_id=args.repo_id,
        repo_type="model",
    )
    print("Stage-2 checkpoint uploaded.", flush=True)
    print("Done.", flush=True)


if __name__ == "__main__":
    main()
