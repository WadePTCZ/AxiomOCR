from urllib.parse import urlsplit
dom = lambda u: ".".join(urlsplit(u).netloc.lower().split(":")[0].split(".")[-3:])       # 和 web_sget.py、web_cand.py 相同
