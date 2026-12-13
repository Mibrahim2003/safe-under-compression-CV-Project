import sys, pathlib, time
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from safe_oel.acquire import list_train_members
t = time.time(); p = list_train_members(); print(p, f"{time.time()-t:.1f}s")
