"""One-off look at the routes Fahrt_05 and Fahrt_05_v1: clip count, maps and lengths."""
from pathlib import Path
from collections import Counter
from recogdrive_ft.dataset import read_index

V = Path("/bulk/users/swagner/carla_szenarien")
L = Path("/bulk/users/swagner/carla_szenarien_labels")
rows = read_index(V)
avail = {"div1000_r1", "div1000_r2", "div1000_r3", "div1000_r4",
         "yuan_edgar_replay_sft", "yuan_edgar_replay_v1", "yuan_route1_odd"}
av = [r for r in rows if r["train_eligible"] == "True" and r["origin"] in avail]

for gid in ["Fahrt_05", "Fahrt_05_v1"]:
    rs = [r for r in av if r["group_id"] == gid]
    print(gid, len(rs), Counter(r["map"] for r in rs), Counter(r["n_steps"] for r in rs).most_common(3))
    print([r["stem"] for r in rs[:3]])
    r = rs[0]
    p = L / r["clip_dir"] / f'{r["stem"]}_ego.csv'
    print(p.read_text().splitlines()[:3])
