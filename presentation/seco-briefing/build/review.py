"""QA for the two published PDFs, including all remote page links. No estimation."""
from pathlib import Path
import sys
sys.dont_write_bytecode=True
import re
import subprocess
import zlib
import hashlib
import json
from evidence import DECK, RUN, load
from PIL import Image, ImageDraw

DIR=DECK/"build/review"
DIR.mkdir(exist_ok=True)

def command(args):
    job=subprocess.run(args, capture_output=True)
    if job.returncode:
        raise RuntimeError(job.stderr.decode("utf8","replace"))
    return job.stdout

def render(pdf, name, size):
    command(["pdftoppm","-scale-to",str(size),"-png",str(pdf),str(DIR/name)])

def sources():
    m=load(RUN/"manifest.json")
    exports=[q["export"] for q in m["questions"].values()]
    exports += [load(RUN/k/"export.json") for k in ["mcf","trees"]]
    files=[RUN/e["directory"]/fn for e in exports for fn in e["files"] if fn.endswith(".pdf")]
    summary=Image.new("RGB",(4*330,((len(files)+3)//4)*212),"white")
    for i,pdf in enumerate(files):
        name=f"evidence{i:02d}"
        render(pdf,name,330)
        pic=Image.open(next(DIR.glob(name+"-*.png")))
        pic.thumbnail((327,186))
        x=330*(i%4)
        y=(i//4)*212
        summary.paste(pic,(x,y))
        ImageDraw.Draw(summary).text((x,y+188),pdf.parent.parent.name+" / "+pdf.name, fill="black")
    summary.save(DIR/"sources.png")

def links(notes):
    data=notes.read_bytes()
    objects = b"\n".join(re.findall(rb"<<[^\n<>]+>>",data))
    for match in re.finditer(rb"(?:\r|\n)stream\r?\n(.*?)\r?\nendstream", data, re.S):
        try:
            obj=zlib.decompress(match.group(1))
        except zlib.error:
            continue
        if b"GoToR" in obj:
            objects+=obj
    targets=[int(x) for x in re.findall(rb"/D\s*\[\s*(\d+)\s*/(?:Fit|XYZ)",objects)]
    print("Remote links:",len(targets))
    expected=list(range(32))+list(range(32,50))*2
    if targets!=expected:
        print("Remote destination sample", re.findall(rb".{0,100}GoToR.{0,150}",objects)[:1])
    assert targets==expected

def inspect():
    for log in (DECK/"build/work").glob("*.log"):
        warnings=[s for s in log.read_text("utf-8",errors="replace").splitlines()
                  if re.search(r"Overfull|Underfull|Warning|Missing character|undefined|Output written",s)]
        print(log.name,len(warnings),"\n"+"\n".join(warnings)[:1300])
    for name,pdf,width in [("slide",DECK/"presentation.pdf",960),("note",DECK/"build/speaker-notes.pdf",1040)]:
        raw=command(["pdftotext","-enc","UTF-8","-layout",str(pdf),"-"]).decode("utf-8")
        pages=raw.rstrip().split("\f")
        (DIR/(name+".txt")).write_text(raw,"utf-8")
        print(name,len(pages),"pages. Text flags",[(i+1,flag) for i,page in enumerate(pages)
                for flag in ("pending", "TODO", "awaiting", "\ufffd","—","??") if flag.lower() in page.lower()])
        if name=="note":
            cues=list(map(int,re.findall(r"SLIDE\s+(\d+)",raw)))
            assert cues==list(range(1,51)),cues
            print("All 50 speaker cues present in order.")
            links(pdf)
        else:
            assert len(pages)==50
            assert "Who entered each programme?" in pages[32]
            assert "SECO should pilot a referral rule before expanding it" not in raw
            for n,heading in [(2,"Data"),(6,"Causal assumptions"),(11,"Average programme effects"),
                              (17,"Who benefits?"),(23,"Referral policy"),(32,"Conclusion")]:
                assert " ".join(pages[n-1].split())==heading, (n,pages[n-1])
            for n,tag in [(9,"46,720"),(14,"Five random forest classifiers"),(14,"L2 penalty of 2"),
                          (15,"16.99"),(15,"22.84"),(20,"25.60"),(21,"17.24"),
                          (22,"28.08"),(27,"20.69"),(27,"21.79"),(28,"17.81"),(29,"6,782"),
                          (30,"10,104"),(31,"79.64"),(39,"25.65"),(44,"2,512"),
                          (15,"17.24"),(15,"17.14"),(16,"1,289"),(16,"467"),(16,"1,083"),
                          (20,"29,143"),(20,"17,577"),(20,"25.97"),(47,"20.80"),
                          (48,"26.62"),(48,"24.85"),(49,"1,985")]:
                assert tag in pages[n-1],(n,tag)
            print("Six title-only slides and results checked.")
        old={f.name:hashlib.sha256(f.read_bytes()).digest() for f in DIR.glob(name+"-*.png")}
        # On the first rebuild after adding the closing title, check every original slide
        # against its new position. Exclude only the header with page numbers.
        def body(path):
            with Image.open(path) as im:
                return hashlib.sha256(im.crop((0,30,im.width,im.height)).tobytes()).digest()
        if name=="slide" and len(old)==49:
            before=[body(DIR/f"slide-{i:02d}.png") for i in range(1,50)]
        else:
            before=[]
        render(pdf,name,width)
        if before:
            after=[body(DIR/f"slide-{i:02d}.png") for i in range(1,51) if i != 32]
            print("Differences within original slide bodies:", [i+1 for i,(a,b) in enumerate(zip(before,after,strict=True)) if a!=b])
        # Drop obsolete page previews only when the corresponding PDF has shrunk.
        for i in range(len(pages)+1, len(old)+1):
            (DIR/f"{name}-{i:02d}.png").unlink(missing_ok=True)
        print("Changed previews", sum(old.get(f.name)!=hashlib.sha256(f.read_bytes()).digest()
              for f in DIR.glob(name+"-*.png")))
if __name__=="__main__":
    inspect()
    if "--sources" in sys.argv:
        sources()
