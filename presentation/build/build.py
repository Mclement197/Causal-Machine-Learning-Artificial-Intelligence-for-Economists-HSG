"""Build the public deck and the private speaker guide with XeLaTeX."""

from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

BUILD = Path(__file__).resolve().parent
ROOT = BUILD.parent
WORK = BUILD / "work"


def compile_pdf(engine, options, work, jobname, source):
    command = [
        engine, *options, "-interaction=nonstopmode", "-halt-on-error", "-file-line-error",
        f"-output-directory={work.relative_to(ROOT).as_posix()}", f"-jobname={jobname}", source,
    ]
    tex_log = work / f"{jobname}.log"
    saved_log = WORK / tex_log.name
    # Pass two resolves TikZ page anchors, slide totals and navigation links.
    for pass_number in (1, 2):
        result = subprocess.run(command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        if tex_log.is_file():
            tex_log.replace(saved_log)
        else:
            # An engine startup error can occur before TeX opens its log.
            saved_log.write_bytes(result.stdout)
        if result.returncode:
            tail = result.stdout.decode("utf-8", errors="replace").splitlines()[-20:]
            raise SystemExit("\n".join(tail) + f"\n{jobname}: pass {pass_number} failed. Log: {saved_log}")
    return work / f"{jobname}.pdf"


def main():
    engine = shutil.which("xelatex")
    if not engine:
        raise SystemExit("Install MiKTeX or TeX Live and add xelatex to PATH.")
    version = subprocess.check_output([engine, "--version"])
    options = ["--disable-installer"] if b"MiKTeX" in version else []
    WORK.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=WORK) as directory:
        work = Path(directory)
        slides = compile_pdf(engine, options, work, "presentation", "presentation.tex")
        notes = compile_pdf(engine, options, work, "speaker-notes",
                            r"\def\HSGNotes{1}\input{presentation.tex}")
        # Keep the last good PDFs in place if either TeX job fails.
        slides.replace(ROOT / "presentation.pdf")
        notes.replace(BUILD / "speaker-notes.pdf")
    print("Built presentation.pdf and build/speaker-notes.pdf")


if __name__ == "__main__":
    main()
