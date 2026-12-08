import json, os
import numpy as np, pandas as pd
R = []
for p in range(12):
    f = f"/home/user/out_local/ap1b_placebo2/p{p}/ap1b_result_synth.json"
    if not os.path.exists(f):
        continue
    r = json.load(open(f))
    for per in ("u_main_P1", "u_main_P2"):
        m = r["rows"][per]
        R.append(dict(real=p, per=per, D=m["D"].get("est"), D_t=m["D"].get("t"), C0_t=m["C1"][0].get("t"), C0=m["C1"][0].get("est"),
                      B5=m["B2_5"].get("est"), B15=m["B2_15"].get("est"),
                      c1=r["conditions"]["main"] if per == "u_main_P1" else None,
                      c3=r["conditions"]["better_than_random_all_seeds"] if per == "u_main_P1" else None,
                      c3_k0=((m["C1"][0].get("est") or -1) > 0 and (m["C1"][0].get("t") or -9) > 2),
                      word=r["word"]))
df = pd.DataFrame(R)
pd.set_option("display.width", 250)
print(df.round(4).to_string())
for per in ("u_main_P1", "u_main_P2"):
    g = df[df.per == per]
    print(per, "n", len(g), "D_t mean", round(g.D_t.mean(), 2), "sd", round(g.D_t.std(ddof=1), 2), "D mean", round(g.D.mean(), 4),
          "| C0_t mean", round(g.C0_t.mean(), 2), "sd", round(g.C0_t.std(ddof=1), 2), "C0 mean", round(g.C0.mean(), 4))
g = df[df.per == "u_main_P1"]
print("условие 1 прошло:", int(g.c1.sum()), "из", len(g), "| условие 3 (все зёрна):", int(g.c3.sum()), "| C k=0 > 0 и t > 2:", int(g.c3_k0.sum()),
      "| слово «прошло»:", int(g.word.str.startswith("прошло").sum()))
