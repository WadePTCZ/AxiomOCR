"""印出每個 E1 文字行的墨水紅色比例。python line_red.py <webapp_dir> <image> <lines.pkl> ..."""
import sys, pickle
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, sys.argv[1])
import cv2
from layout import _ink, _bbox
args = sys.argv[2:]
for img_p, pkl in zip(args[::2], args[1::2]):
    img = cv2.imread(img_p)
    print("==", img_p)
    for p, t, s in pickle.loads(open(pkl, "rb").read()):
        r = _ink(img, _bbox(p))[1]
        if r > 0.05:
            print(f"   {r:.2f} {t}")
