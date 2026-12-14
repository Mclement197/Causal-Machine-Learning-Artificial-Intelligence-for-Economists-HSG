"""Build the public deck and the private speaker guide with XeLaTeX."""

from pathlib import Path
import importlib.util
import hashlib
import os
import shutil
import subprocess
import sys
sys.dont_write_bytecode = True
from tempfile import NamedTemporaryFile, TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]


def publish_pdf(source, destination):
    # On Windows a rename preserves the private ACL of TemporaryDirectory.
    # Stage next to the public file so it inherits the deck directory's access.
    if os.name != "nt":
        source.replace(destination)
        return
    with NamedTemporaryFile(dir=destination.parent, delete=False) as staged:
        path = Path(staged.name)
    try:
        shutil.copyfile(source, path)
        path.replace(destination)
    finally:
        path.unlink(missing_ok=True)


def compile_pdf(engine, options, root, work, jobname, source):
    command = [
        engine, *options, "-interaction=nonstopmode", "-halt-on-error", "-file-line-error",
        f"-output-directory={work.relative_to(root).as_posix()}", f"-jobname={jobname}", source,
    ]
    tex_log = work / f"{jobname}.log"
    saved_log = work.parent / tex_log.name
    # Pass two resolves TikZ page anchors, slide totals and navigation links.
    for pass_number in (1, 2):
        result = subprocess.run(command, cwd=root, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        if tex_log.is_file():
            tex_log.replace(saved_log)
        else:
            # An engine startup error can occur before TeX opens its log.
            saved_log.write_bytes(result.stdout)
        if result.returncode:
            tail = result.stdout.decode("utf-8", errors="replace").splitlines()[-20:]
            raise SystemExit("\n".join(tail) + f"\n{jobname}: pass {pass_number} failed. Log: {saved_log}"
                             "\nFor a missing .sty, install its package with MiKTeX Console or TeX Live Manager.")
    return work / f"{jobname}.pdf"


def main(check_only=False, root=ROOT, final=False):
    engine = shutil.which("xelatex")
    if not engine:
        raise SystemExit("Install MiKTeX or TeX Live and add xelatex to PATH.")
    version = subprocess.check_output([engine, "--version"])
    options = ["--disable-installer"] if b"MiKTeX" in version else []
    build = root / "build"
    scratch = build / "work"
    scratch.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=scratch) as directory:
        work = Path(directory)
        prefix = ""
        adapter = build/"results.py"
        selection = root/"generated"/"selected.json"
        def binding():
            return hashlib.sha256(selection.read_bytes()).digest() if selection.is_file() else None
        selected = binding()
        if adapter.is_file():
            spec = importlib.util.spec_from_file_location("deck_results", adapter)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            prefix = module.prepare(root, work, final)
            import evidence
            evidence.generate()
        elif final:
            raise ValueError("--final needs the real-exam results adapter")
        source = prefix + r"\input{presentation.tex}"
        slides = compile_pdf(engine, options, root, work, "presentation", source)
        notes = compile_pdf(engine, options, root, work, "speaker-notes",
                            r"\def\HSGNotes{1}"+source)
        if adapter.is_file() and selected != binding():
            raise ValueError("The selected run changed during compilation; rebuild for the new run")
        # Keep the last good PDFs in place if either TeX job fails.
        if check_only:
            print("Verified both XeLaTeX documents (two passes each).")
            return
        audience = root/"presentation.pdf"
        previous = work/"previous.pdf"
        if audience.is_file():
            shutil.copyfile(audience, previous)
        publish_pdf(slides, audience)
        try:
            publish_pdf(notes, build/"speaker-notes.pdf")
        except OSError:
            if previous.is_file():
                publish_pdf(previous, audience)
            else:
                audience.unlink()
            raise
    print(f"Built {root / 'presentation.pdf'} and {build / 'speaker-notes.pdf'}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--final", action="store_true")
    args = parser.parse_args()
    main(check_only=args.check, final=args.final)
