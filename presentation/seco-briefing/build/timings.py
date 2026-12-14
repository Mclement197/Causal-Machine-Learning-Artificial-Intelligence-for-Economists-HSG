"""Count script words, never background material or technical backups."""
import re


def argument(s, start):
    i = start
    while s[i].isspace():
        i += 1
    assert s[i] == "{", s[start:start+50]
    level = 1
    for j in range(i+1,len(s)):
        if s[j-1] != "\\":
            level += (s[j]=="{") - (s[j]=="}")
        if level==0:
            return s[i+1:j], j+1
    raise ValueError("Unclosed script argument")


def generate(deck, run):
    slides=deck/"slides"
    reviewed=slides/run
    order=["question-q01","question-q02","question-q03","question-q04","question-q05","forest",
           "question-q06","question-q07","trees","question-q08"]
    counts=[]
    for path in [slides/"opening.tex",*(reviewed/(title+".tex") for title in order),slides/"appendix.tex"]:
        s = path.read_text("utf-8")
        seq=re.findall(r"\\(Slide|Cue|Source)\s*\{",s)
        if not seq or seq != ["Slide","Cue","Source"]*seq.count("Slide"):
            raise ValueError("Slide/cue/source mismatch in "+str(path))
        for cue in re.finditer(r"\\Cue\s*(?=\{)",s):
            pos=cue.end()
            for _ in range(3):
                script, pos=argument(s,pos)
            script=re.sub(r"\\[a-zA-Z]+","",script)
            counts.append(len(re.findall(r"\b\w+(?:[’'\-.,]\w+)*", script)))
    assert len(counts)==50
    def clock(n):
        seconds=round(n*60/125)
        return f"{seconds//60} min {seconds%60:02d} sec"
    short = [1,2,3,6,7,8,9,10,11,13,15,16,17,20,22,23,25,26,27,29,30,31,32]
    words=sum(counts[:32])
    minutes=clock(words)
    print("Main scripts",counts[:32],words,minutes)
    (deck/"derived/timing.tex").write_text(
        rf"\newcommand{{\TalkWords}}{{{words:,}}}"+ "\n" +
        rf"\newcommand{{\TalkTime}}{{{minutes}}}" + "\n"+
        rf"\newcommand{{\Route}}{{{', '.join(map(str,short))}}}" + "\n"+
        rf"\newcommand{{\RouteTime}}{{{clock(sum(counts[i-1] for i in short))}}}"+"\n","utf-8")
