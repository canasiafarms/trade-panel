"""AP1b — калибровка плацебо (просьба аудита 08.12 12:13Z, правило чтения Fable): 12 реализаций синтетики 4
(тела 5m-баров переставлены по всей истории монеты и центрированы, путь без гэпов, тени — множители того же бара;
lt1.shuffle_nogap(whole=True, center=True)). Код AP1b не меняется: подменяется только перестановка пути.

    AP1B_PROCS=2 python3 own/ap1b_placebo.py 0 1 2 … 11     # реализации; итоги в /home/user/out_local/ap1b_placebo/p{N}/

События и уровни (t2, L, atr1h, вселенные) — настоящие из ap1_events; на перемешанном пути k0, реакции Т3 на 5m и 15m
определяются заново (15m-бар Т3 собирается из перемешанного 5m-пути, как в синтетике AP1b). Событие без k0 теряет голос."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ["AP1B_SYNTH"] = "1"
import ap1b as A          # noqa: E402
import lt1                # noqa: E402


def main(perms):
    for p in perms:
        os.environ["LT1_PERM"] = str(p)
        A.k15 = lambda sym: A.pd.DataFrame(columns=["o", "h", "l", "c"]).rename_axis("ts")   # в синтетике 15m-бар Т3 из 5m-пути; klines15 перенесены на ноутбук 08.12
        A.shuffle = lambda sym, ts, o, h, l, c: lt1.shuffle_nogap(sym, ts, o, h, l, c, whole=True, center=True)
        A.OUT = f"/home/user/out_local/ap1b_placebo/p{p}"
        os.makedirs(A.OUT, exist_ok=True)
        A.run()


if __name__ == "__main__":
    main([int(x) for x in sys.argv[1:]])
