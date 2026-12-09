"""Nemotron 輸出（postprocess_document 的 blocks）→ units：任何含 <table> 的區塊（Table，或被當成 Chart 的表格）
拆成儲存格；其他區塊轉純文字後逐行。也可單獨執行：從存好的 <id>.json 重建 <id>.units.json。
python units_nemotron.py <out_dir>"""
import json, re, sys
from pathlib import Path
from bs4 import BeautifulSoup

TAGS = re.compile(r"</?(chart|caption)[^>]*>")


def plain(text):
    text = re.sub(r"<br\s*/?>", "\n", text, flags=re.I)
    text = re.sub(r"(?m)^ {0,3}#{1,6}[ \t]+", "", text)
    text = re.sub(r"\*\*(.*?)\*\*", r"\1", text)
    return TAGS.sub("", text)


def units_of(doc):
    out = []
    for b in doc.get("blocks", []):
        c = b.get("content") or ""
        tables = re.findall(r"<table\b.*?</table>", c, flags=re.S | re.I)
        for tb in tables:
            soup = BeautifulSoup(tb, "html.parser")
            cap = soup.find("caption")
            if cap and cap.get_text(strip=True):
                out.append(cap.get_text(" ", strip=True))
            for cell in soup.find_all(["td", "th"]):
                t = cell.get_text(" ", strip=True)
                if t and not re.fullmatch(r"column_\d+", t):
                    out.append(t)
        rest = re.sub(r"<table\b.*?</table>", "\n", c, flags=re.S | re.I)
        for line in plain(rest).splitlines():
            line = re.sub(r"^(subtitle|note|title):\s*", "", line.strip())
            if line:
                out.append(line)
    return out


if __name__ == "__main__":
    d = Path(sys.argv[1])
    for p in sorted(d.glob("n[0-9][0-9].json")):
        doc = json.loads(p.read_text(encoding="utf-8"))
        (d / f"{p.stem}.units.json").write_text(json.dumps(units_of(doc), ensure_ascii=False, indent=0), encoding="utf-8")
