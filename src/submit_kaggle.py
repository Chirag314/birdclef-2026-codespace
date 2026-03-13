from __future__ import annotations

import argparse
import subprocess


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--file", required=True)
    parser.add_argument("--message", required=True)
    parser.add_argument("--competition", default="birdclef-2026")
    args = parser.parse_args()

    cmd = [
        "kaggle",
        "competitions",
        "submit",
        "-c",
        args.competition,
        "-f",
        args.file,
        "-m",
        args.message,
    ]
    print("running:", " ".join(cmd))
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
