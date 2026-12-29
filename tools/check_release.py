"""Offline checks for a clean release checkout. No experiment imports."""
from pathlib import Path
import subprocess
import hashlib
import re
import json
import sys
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[1]


def require(ok, problem):
    if not ok:
        raise SystemExit(problem)


def files():
    out = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT)
    return sorted(x.decode() for x in out.split(b"\0") if x and x != b"SHA256SUMS")


def main():
    paths = files()
    require("research/paper/manuscript.pdf" in paths, "Missing manuscript")
    checks = []
    for name in paths:
        p = ROOT/name
        require(not p.is_symlink() and p.is_file(), "Invalid path: "+name)
        require(not set(p.parts).intersection({"data", ".venv", "outputs", "__pycache__"})
                and not p.name.startswith(".env")
                and p.suffix in {"", ".py", ".md", ".txt", ".json", ".tex", ".csv",
                                 ".cff", ".bib", ".png", ".pdf", ".toml"}, "Review path: "+name)
        data = p.read_bytes()
        require(len(data)<5_000_000,"Unexpected file size: "+name)
        checks.append(hashlib.sha256(data).hexdigest()+"  "+name+"\n")
        if p.suffix in (".png",".pdf"):
            continue
        text = data.decode()
        if p.suffix == ".json":
            json.loads(text)
        if p.suffix == ".py":
            compile(text, name, "exec")
        require(not re.search(r"/(?:Users|home)/[\w.-]+/|[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}",text),
                "Local path or email requires review: "+name)
        if p.suffix == ".md":
            for uri in re.findall(r'\]\(([^)]+)\)',text):
                if uri.startswith(("https://","http://","#")):
                    continue
                target = (p.parent/unquote(uri.split("#")[0])).resolve()
                require(target.is_relative_to(ROOT) and target.exists(),"Broken local link: "+name+" "+uri)
    sums = ROOT/"SHA256SUMS"
    if sys.argv[1:]==["--write"]:
        sums.write_text("".join(checks))
    require(sums.read_text()=="".join(checks),"Manifest mismatch")
    print("Verified",len(paths),"files and local Markdown links.")


if __name__ == "__main__":
    main()
