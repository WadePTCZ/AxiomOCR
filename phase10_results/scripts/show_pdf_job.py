"""列出伺服器 job 每一頁（單據）的角色欄位。python show_pdf_job.py <job.json>"""
import json, sys
sys.stdout.reconfigure(encoding="utf-8")
j = json.load(open(sys.argv[1], encoding="utf-8"))
print(j["status"], j.get("elapsed"), len(j["pages"]))
for i, p in enumerate(j["pages"]):
    sm = p["summary"]
    t = sum(v for k, v in sm["timing"].items() if "次數" not in k)
    groups = {}
    for f in p["fields"]:
        groups[f["group"]] = groups.get(f["group"], 0) + 1
    print(f"== {i + 1}: fields {sm['n_fields']} {groups} rows {sm['n_rows']} cells {sm['n_cells']} header {sm['header_found']} "
          f"doc_ok {sm['doc_ok_E4']} {t:.0f}s")
    for f in p["fields"]:
        if f["group"] in ("header", "table", "totals"):
            g = f["gate"].get("E5") or {}
            v = f["values"]
            print(f"   {f['label']:<10} E1={v['E1']!s:<16} E4={v['E4']!s:<16} E5={v['E5']!s:<16} {'自動' if g.get('accept') else '人工'}")
