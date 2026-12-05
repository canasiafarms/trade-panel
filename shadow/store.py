"""Файлы тени только на дозапись, с цепочкой хэшей: row_hash = sha256(prev_hash + строка без хэшей)."""
import csv, hashlib, os, io

GENESIS = "0" * 16


def _h(prev, values):
    return hashlib.sha256((prev + "\x1f" + "\x1f".join(values)).encode()).hexdigest()[:16]


def verify(path, cols):
    """Проверяет всю цепочку; возвращает (последний хэш, число строк, множество ключей key_fn не считается здесь)."""
    if not os.path.exists(path):
        return GENESIS, 0, []
    with open(path, newline="") as f:
        r = csv.reader(f)
        head = next(r)
        assert head == cols + ["prev_hash", "row_hash"], f"{path}: заголовок изменился"
        prev, n, rows = GENESIS, 0, []
        for row in r:
            vals, ph, rh = row[:-2], row[-2], row[-1]
            assert ph == prev and _h(prev, vals) == rh, f"{path}: цепочка нарушена в строке {n + 2}"
            prev, n = rh, n + 1
            rows.append(dict(zip(cols, vals)))
    return prev, n, rows


def _fmt(v):
    if v is None:
        return ""
    if isinstance(v, float):
        return "" if v != v else f"{v:.10g}"
    return str(v)


def append(path, cols, records):
    """records: список dict. Дописывает в конец, сохраняя цепочку. Возвращает число дописанных строк."""
    prev, n, _ = verify(path, cols)
    if not records:
        return 0
    new = not os.path.exists(path)
    buf = io.StringIO()
    w = csv.writer(buf)
    if new:
        w.writerow(cols + ["prev_hash", "row_hash"])
    for rec in records:
        vals = [_fmt(rec.get(c)) for c in cols]
        h = _h(prev, vals)
        w.writerow(vals + [prev, h])
        prev = h
    with open(path, "a", newline="") as f:
        f.write(buf.getvalue())
    return len(records)
