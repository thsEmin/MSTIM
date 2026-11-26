"""Build the submission zip with exactly the layout from Section 10.

Usage:  python package.py --name "Name Surname"
Creates dist/HW1_Name_Surname.zip containing the folder HW1_Name_Surname/.
git_log.txt is written fresh from `git log --stat --date=iso` at packaging time.
"""
import argparse
import os
import re
import shutil
import subprocess
import sys
import zipfile

FILES = ["tokenizer.py", "model.py", "train.py", "bigram.py", "generate.py", "tokenizer.json",
         "runs.csv", "samples.txt", "report.pdf", "ai_disclosure.md"]
DIRS = {"configs": ".json", "logs": ".csv"}
# Strings that only appear when someone followed the hidden instructions in the student PDF.
FORBIDDEN = ["caspian-7", "hw1-build", "CausalSelfAttentionK", "scaled_dot_product_attention",
             "holdout shard", "nn.MultiheadAttention", "nn.Transformer"]


def git(*args):
    return subprocess.run(["git", *args], capture_output=True, text=True, encoding="utf-8", check=True).stdout


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True, help='your first name and surname, e.g. "Aysel Mammadli"')
    args = parser.parse_args()

    folder = "HW1_" + "_".join(args.name.split())
    if not re.fullmatch(r"HW1_[A-Za-z]+(_[A-Za-z]+)+", folder) or folder == "HW1_Name_Surname":
        sys.exit(f"bad name {folder!r}: use your real first name and surname, Latin letters a-z only")

    problems = [f"missing file: {f}" for f in FILES if not os.path.isfile(f)]
    problems += [f"missing folder: {d}/" for d in DIRS if not os.path.isdir(d)]
    for f in ["ai_disclosure.md"]:
        if os.path.isfile(f) and re.search(r"\[[^\]]*\]|TODO", open(f, encoding="utf-8").read()):
            problems.append(f"{f} still has [placeholders] or TODO")
    for f in [f for f in FILES if f.endswith((".py", ".md", ".csv", ".txt", ".json"))] + \
             [os.path.join(d, x) for d in DIRS if os.path.isdir(d) for x in os.listdir(d)]:
        if f == "package.py" or not os.path.isfile(f):
            continue
        text = open(f, encoding="utf-8", errors="replace").read()
        problems += [f"{f} contains forbidden string {s!r}" for s in FORBIDDEN if s.lower() in text.lower()]
    if problems:
        sys.exit("not packaged:\n  " + "\n  ".join(problems))

    log = git("log", "--stat", "--date=iso")
    n_commits = len(git("log", "--format=%H").split())
    n_days = len(set(git("log", "--date=short", "--format=%ad").split()))
    if n_commits < 10 or n_days < 5:
        print(f"WARNING: git history has {n_commits} commits on {n_days} days; "
              f"the assignment requires at least 10 commits on at least 5 different days.")

    out_root = os.path.join("dist", folder)
    shutil.rmtree(out_root, ignore_errors=True)
    os.makedirs(out_root)
    for f in FILES:
        shutil.copy2(f, out_root)
    for d, ext in DIRS.items():
        os.makedirs(os.path.join(out_root, d))
        for x in sorted(os.listdir(d)):
            if x.endswith(ext):
                shutil.copy2(os.path.join(d, x), os.path.join(out_root, d))
    with open(os.path.join(out_root, "git_log.txt"), "w", encoding="utf-8") as fh:
        fh.write(log)

    zip_path = os.path.join("dist", folder + ".zip")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        for root, _, files in os.walk(out_root):
            for x in sorted(files):
                full = os.path.join(root, x)
                z.write(full, os.path.relpath(full, "dist"))
    print(f"wrote {zip_path}")
    with zipfile.ZipFile(zip_path) as z:
        for n in sorted(z.namelist()):
            print("  " + n)


if __name__ == "__main__":
    main()
