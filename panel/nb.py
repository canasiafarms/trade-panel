"""Быстрые циклы (numba). Все функции причинные: значение на баре i зависит только от баров <= i,
кроме явно помеченных функций исходов (first_passage), которые смотрят ВПЕРЁД по определению."""
import numpy as np
from numba import njit


@njit(cache=True)
def pivots(h, l, k):
    """Фрактальные пивоты как в paper/core.py: ph[i] — h[i] >= k левых и > k правых (NaN не пивот).
    Подтверждение пивота i — на закрытии бара i+k."""
    n = len(h)
    ph = np.zeros(n, np.bool_)
    pl = np.zeros(n, np.bool_)
    for i in range(k, n - k):
        if np.isnan(h[i]):
            continue
        okh = True
        okl = True
        for j in range(i - k, i + k + 1):
            if j == i:
                continue
            if np.isnan(h[j]):
                okh = False
                okl = False
                break
            if j < i:
                if h[j] > h[i]:
                    okh = False
                if l[j] < l[i]:
                    okl = False
            else:
                if h[j] >= h[i]:
                    okh = False
                if l[j] <= l[i]:
                    okl = False
        ph[i] = okh
        pl[i] = okl
    return ph, pl


@njit(cache=True)
def bos(h, l, c, k):
    """Направление последнего BOS (закрытие за последним подтверждённым непробитым свингом), как mr-v0.2
    в paper/market_read.py; и возраст BOS в барах. 0 = BOS ещё не было."""
    n = len(c)
    ph, pl = pivots(h, l, k)
    d = np.zeros(n, np.int8)
    age = np.full(n, np.nan)
    sh = np.nan
    sl = np.nan
    cur = 0
    ci = -1
    for i in range(n):
        j = i - k
        if j >= 0:
            if ph[j]:
                sh = h[j]
            if pl[j]:
                sl = l[j]
        if not np.isnan(c[i]):
            if not np.isnan(sh) and c[i] > sh:
                cur = 1
                ci = i
                sh = np.nan
            elif not np.isnan(sl) and c[i] < sl:
                cur = -1
                ci = i
                sl = np.nan
        d[i] = cur
        if ci >= 0:
            age[i] = i - ci
    return d, age


@njit(cache=True)
def structure(h, l, k):
    """Структура HH/HL (как structure_labels в paper/core.py, k=2 на D и 4h): +1 вверх, -1 вниз, 0 диапазон,
    NaN — мало пивотов. Это определение режима «BTC D+4H» из прошлых отчётов (+0.08R за / −0.12R против)."""
    n = len(h)
    ph, pl = pivots(h, l, k)
    out = np.full(n, np.nan)
    h1 = np.nan
    h2 = np.nan
    l1 = np.nan
    l2 = np.nan
    for i in range(n):
        j = i - k
        if j >= 0:
            if ph[j]:
                h2 = h1
                h1 = h[j]
            if pl[j]:
                l2 = l1
                l1 = l[j]
        if not (np.isnan(h2) or np.isnan(l2)):
            if h1 > h2 and l1 > l2:
                out[i] = 1.0
            elif h1 < h2 and l1 < l2:
                out[i] = -1.0
            else:
                out[i] = 0.0
    return out


@njit(cache=True)
def unswept(h, l, c, k, max_age):
    """Ближайший неснятый подтверждённый свинг сверху и снизу (цена уровня; NaN если нет).
    Свинг снят, когда после подтверждения хай любого бара выше уровня (для лоёв — ниже).
    Свинги старше max_age баров забываются."""
    n = len(h)
    ph, pl = pivots(h, l, k)
    up = np.full(n, np.nan)
    dn = np.full(n, np.nan)
    hs = np.empty(4096)
    hi_ = np.empty(4096, np.int64)
    nh = 0
    ls = np.empty(4096)
    li_ = np.empty(4096, np.int64)
    nl = 0
    for i in range(n):
        j = i - k
        if j >= 0:
            if ph[j] and nh < 4096:
                hs[nh] = h[j]
                hi_[nh] = j
                nh += 1
            if pl[j] and nl < 4096:
                ls[nl] = l[j]
                li_[nl] = j
                nl += 1
        if np.isnan(h[i]):
            continue
        # снять пройденные и забыть старые (подтверждённый на этом баре свинг этим же баром не снимается:
        # его хай уже был максимумом окна)
        m = 0
        best = np.inf
        for q in range(nh):
            if (hs[q] >= h[i] or hi_[q] == j) and i - hi_[q] <= max_age:
                hs[m] = hs[q]
                hi_[m] = hi_[q]
                if hs[q] < best and hs[q] > c[i]:
                    best = hs[q]
                m += 1
        nh = m
        if best < np.inf:
            up[i] = best
        m = 0
        best = -np.inf
        for q in range(nl):
            if (ls[q] <= l[i] or li_[q] == j) and i - li_[q] <= max_age:
                ls[m] = ls[q]
                li_[m] = li_[q]
                if ls[q] > best and ls[q] < c[i]:
                    best = ls[q]
                m += 1
        nl = m
        if best > -np.inf:
            dn[i] = best
    return up, dn


@njit(cache=True)
def poc(h, l, c, qv, win, bins):
    """Цена POC (максимум оборота) профиля последних win баров, оборот кладётся в бин типичной цены."""
    n = len(c)
    out = np.full(n, np.nan)
    acc = np.zeros(bins)
    for i in range(win - 1, n):
        lo = np.inf
        hi = -np.inf
        for j in range(i - win + 1, i + 1):
            if not np.isnan(l[j]):
                if l[j] < lo:
                    lo = l[j]
                if h[j] > hi:
                    hi = h[j]
        if not (hi > lo):
            continue
        acc[:] = 0.0
        w = (hi - lo) / bins
        for j in range(i - win + 1, i + 1):
            if np.isnan(c[j]) or np.isnan(qv[j]):
                continue
            tp = (h[j] + l[j] + c[j]) / 3.0
            b = int((tp - lo) / w)
            if b >= bins:
                b = bins - 1
            if b < 0:
                b = 0
            acc[b] += qv[j]
        b = np.argmax(acc)
        out[i] = lo + (b + 0.5) * w
    return out


@njit(cache=True)
def tb_kernel(o, h, l, c, atrf, fcum, n_valid, delisted, ks, rs, hs, fee_in, fee_stop, fee_tgt, fee_time):
    """ИСХОДЫ (смотрят вперёд по определению). Строка i = решение на закрытии бара i, вход по open бара i+1.
    Для каждой комбинации (сторона L/S, стоп k*ATR, цель r*стоп, срок hh баров) — чистый R и код выхода:
      1 цель, -1 стоп, -2 стоп при касании цели и стопа в одном баре (считаем стоп), 0 по времени,
      2 конец данных у делистнутой монеты (выход по последнему close), -9 нет исхода (NaN R).
    Издержки: вход taker+проскальзывание, стоп taker+проскальзывание (гэп за стоп — по open бара),
    цель лимиткой maker, по времени taker+проскальзывание; funding = fcum[выход] - fcum[вход]
    (fcum[t] — сумма ставок, рассчитанных не позже начала бара t), лонг платит, шорт получает."""
    n = len(o)
    nk = len(ks)
    nr = len(rs)
    nh = len(hs)
    ncfg = 2 * nk * nr * nh
    R = np.full((n, ncfg), np.nan, np.float32)
    code = np.full((n, ncfg), -9, np.int8)
    hmax = 0
    for q in range(nh):
        if hs[q] > hmax:
            hmax = hs[q]
    # уникальные уровни в единицах ATR: стопы k, цели k*r
    nlv = nk + nk * nr
    lv = np.empty(nlv)
    for a in range(nk):
        lv[a] = ks[a]
        for b in range(nr):
            lv[nk + a * nr + b] = ks[a] * rs[b]
    for i in range(n - 1):
        e = i + 1
        if e >= n_valid or np.isnan(o[e]) or np.isnan(atrf[i]) or atrf[i] <= 0:
            continue
        en = o[e]
        a = atrf[i]
        tu = np.full(nlv, -1, np.int64)
        td = np.full(nlv, -1, np.int64)
        left = 2 * nlv
        end = min(e + hmax, n_valid)
        for t in range(e, end):
            if np.isnan(h[t]):
                continue
            for q in range(nlv):
                if tu[q] < 0 and h[t] >= en * (1.0 + lv[q] * a):
                    tu[q] = t - e
                    left -= 1
                if td[q] < 0 and l[t] <= en * (1.0 - lv[q] * a):
                    td[q] = t - e
                    left -= 1
            if left == 0:
                break
        col = 0
        for side in range(2):          # 0 = лонг, 1 = шорт
            for ka in range(nk):
                s = ks[ka] * a
                for rb in range(nr):
                    for hq in range(nh):
                        hh = hs[hq]
                        # для лонга стоп внизу (td[ka]), цель вверху (tu[nk+ka*nr+rb]); для шорта наоборот
                        if side == 0:
                            ts_ = td[ka]
                            tt_ = tu[nk + ka * nr + rb]
                        else:
                            ts_ = tu[ka]
                            tt_ = td[nk + ka * nr + rb]
                        if ts_ >= hh:
                            ts_ = -1
                        if tt_ >= hh:
                            tt_ = -1
                        gross = np.nan
                        fee = 0.0
                        cd = -9
                        texit = -1
                        if ts_ >= 0 and (tt_ < 0 or ts_ <= tt_):
                            t = e + ts_
                            if side == 0:
                                px = en * (1.0 - s)
                                if ts_ > 0 and o[t] < px:
                                    px = o[t]
                                gross = px / en - 1.0
                            else:
                                px = en * (1.0 + s)
                                if ts_ > 0 and o[t] > px:
                                    px = o[t]
                                gross = -(px / en - 1.0)
                            fee = fee_in + fee_stop
                            cd = -2 if ts_ == tt_ else -1
                            texit = t
                        elif tt_ >= 0:
                            gross = rs[rb] * s
                            fee = fee_in + fee_tgt
                            cd = 1
                            texit = e + tt_
                        else:
                            last = e + hh - 1
                            if last < n_valid:
                                t = last
                                while t >= e and np.isnan(c[t]):
                                    t -= 1
                                if t >= e:
                                    gross = c[t] / en - 1.0 if side == 0 else -(c[t] / en - 1.0)
                                    fee = fee_in + fee_time
                                    cd = 0
                                    texit = t
                            elif delisted:
                                t = n_valid - 1
                                while t >= e and np.isnan(c[t]):
                                    t -= 1
                                if t >= e:
                                    gross = c[t] / en - 1.0 if side == 0 else -(c[t] / en - 1.0)
                                    fee = fee_in + fee_time
                                    cd = 2
                                    texit = t
                        if cd != -9:
                            fund = fcum[texit] - fcum[e]
                            if side == 1:
                                fund = -fund
                            R[i, col] = (gross - fee - fund) / s
                            code[i, col] = cd
                        col += 1
    return R, code


@njit(cache=True)
def fwd_kernel(o, h, l, c, n_valid, delisted, fh, mh):
    """ИСХОДЫ: доходность close бара e+h-1 к open бара e (e = i+1) и MFE/MAE лонга (макс. high / мин. low
    за бары e..e+h-1 к входу). Шорт: MFE_S = -MAE_L, MAE_S = -MFE_L. NaN, если окно не помещается в данные
    (у делистнутой монеты окно обрезается концом данных)."""
    n = len(o)
    F = np.full((n, len(fh)), np.nan, np.float32)
    MF = np.full((n, len(mh)), np.nan, np.float32)
    MA = np.full((n, len(mh)), np.nan, np.float32)
    for i in range(n - 1):
        e = i + 1
        if e >= n_valid or np.isnan(o[e]):
            continue
        en = o[e]
        for q in range(len(fh)):
            t = e + fh[q] - 1
            if t < n_valid and not np.isnan(c[t]):
                F[i, q] = c[t] / en - 1.0
        for q in range(len(mh)):
            last = e + mh[q] - 1
            if last >= n_valid and not delisted:
                continue
            last = min(last, n_valid - 1)
            mx = -np.inf
            mn = np.inf
            for t in range(e, last + 1):
                if not np.isnan(h[t]):
                    if h[t] > mx:
                        mx = h[t]
                    if l[t] < mn:
                        mn = l[t]
            if mx > -np.inf:
                MF[i, q] = mx / en - 1.0
                MA[i, q] = mn / en - 1.0
    return F, MF, MA


@njit(cache=True)
def tb_custom(o, h, l, c, fcum, n_valid, delisted, e_idx, side, stop_px, tgt_px, hz, fee_in, fee_stop, fee_tgt, fee_time):
    """Тройной барьер с заданными ценами стопа и цели на событие (стоп за свечой и т.п.). Вход — open бара e_idx.
    side: 1 лонг, −1 шорт. tgt_px NaN = без цели. Стоп и цель в одном баре = стоп (−2); гэп за стоп = выход по open.
    Коды: 1 цель, −1 стоп, −2 стоп и цель в одном баре, 0 время, 2 делистинг, −8 стоп по неверную сторону от входа,
    −7 нет бара входа в сетке, −9 срок не поместился в данные (до 01.12.2026). Гэп за цель исполняется по цене цели
    (консервативно, как лимитная цель и как в y_tb_*), гэп за стоп — по open. R = (доходность − комиссии − funding) / риск, риск = |вход − стоп| / вход."""
    m = len(e_idx)
    R = np.full(m, np.nan)
    G = np.full(m, np.nan)
    CST = np.full(m, np.nan)
    code = np.full(m, -9, np.int8)
    tex = np.full(m, -1, np.int64)
    MFE = np.full(m, np.nan)
    MAE = np.full(m, np.nan)
    for j in range(m):
        e = e_idx[j]
        if e < 0 or e >= n_valid or np.isnan(o[e]):
            code[j] = -7
            continue
        en = o[e]
        sp = stop_px[j]
        tp = tgt_px[j]
        sd = side[j]
        risk = (en - sp) / en if sd == 1 else (sp - en) / en
        if not risk > 0:
            code[j] = -8
            continue
        end = e + hz[j]
        cd = -9
        texit = -1
        gross = np.nan
        fee = 0.0
        mfe = 0.0
        mae = 0.0
        stop_end = min(end, n_valid)
        for t in range(e, stop_end):
            if np.isnan(h[t]):
                continue
            hit_s = l[t] <= sp if sd == 1 else h[t] >= sp
            hit_t = False
            if not np.isnan(tp):
                hit_t = h[t] >= tp if sd == 1 else l[t] <= tp
            if sd == 1:
                mfe = max(mfe, h[t] / en - 1.0)
                mae = min(mae, l[t] / en - 1.0)
            else:
                mfe = max(mfe, 1.0 - l[t] / en)
                mae = min(mae, 1.0 - h[t] / en)
            if hit_s:
                px = sp
                if t > e and ((sd == 1 and o[t] < sp) or (sd == -1 and o[t] > sp)):
                    px = o[t]
                gross = (px / en - 1.0) * sd
                fee = fee_in + fee_stop
                cd = -2 if hit_t else -1
                texit = t
                break
            if hit_t:
                gross = (tp / en - 1.0) * sd
                fee = fee_in + fee_tgt
                cd = 1
                texit = t
                break
        if cd == -9:
            if end <= n_valid:
                t = end - 1
                while t >= e and np.isnan(c[t]):
                    t -= 1
                if t >= e:
                    gross = (c[t] / en - 1.0) * sd
                    fee = fee_in + fee_time
                    cd = 0
                    texit = t
            elif delisted:
                t = n_valid - 1
                while t >= e and np.isnan(c[t]):
                    t -= 1
                if t >= e:
                    gross = (c[t] / en - 1.0) * sd
                    fee = fee_in + fee_time
                    cd = 2
                    texit = t
        if cd != -9:
            fund = (fcum[texit] - fcum[e]) * sd
            R[j] = (gross - fee - fund) / risk
            G[j] = gross / risk
            CST[j] = (fee + fund) / risk
            code[j] = cd
            tex[j] = texit
            MFE[j] = mfe / risk
            MAE[j] = mae / risk
    return R, G, CST, code, tex, MFE, MAE


@njit(cache=True)
def tb_custom_px(o, h, l, c, fcum, n_valid, delisted, e_idx, en_px, side, stop_px, tgt_px, hz, fee_in, fee_stop, fee_tgt, fee_time):
    """Как tb_custom, но цена входа задана (en_px, напр. close сигнальной свечи = вход по рынку на закрытии),
    исход считается с бара e_idx (следующего за сигнальной); гэп за стоп уже на баре e_idx выходит по open.
    Тройной барьер с заданными ценами стопа и цели на событие (стоп за свечой и т.п.). Вход — open бара e_idx.
    side: 1 лонг, −1 шорт. tgt_px NaN = без цели. Стоп и цель в одном баре = стоп (−2); гэп за стоп = выход по open.
    Коды: 1 цель, −1 стоп, −2 стоп и цель в одном баре, 0 время, 2 делистинг, −8 стоп по неверную сторону от входа,
    −7 нет бара входа в сетке, −9 срок не поместился в данные (до 01.12.2026). Гэп за цель исполняется по цене цели
    (консервативно, как лимитная цель и как в y_tb_*), гэп за стоп — по open. R = (доходность − комиссии − funding) / риск, риск = |вход − стоп| / вход."""
    m = len(e_idx)
    R = np.full(m, np.nan)
    G = np.full(m, np.nan)
    CST = np.full(m, np.nan)
    code = np.full(m, -9, np.int8)
    tex = np.full(m, -1, np.int64)
    MFE = np.full(m, np.nan)
    MAE = np.full(m, np.nan)
    for j in range(m):
        e = e_idx[j]
        if e < 0 or e >= n_valid or np.isnan(o[e]) or np.isnan(en_px[j]):
            code[j] = -7
            continue
        en = en_px[j]
        sp = stop_px[j]
        tp = tgt_px[j]
        sd = side[j]
        risk = (en - sp) / en if sd == 1 else (sp - en) / en
        if not risk > 0:
            code[j] = -8
            continue
        end = e + hz[j]
        cd = -9
        texit = -1
        gross = np.nan
        fee = 0.0
        mfe = 0.0
        mae = 0.0
        stop_end = min(end, n_valid)
        for t in range(e, stop_end):
            if np.isnan(h[t]):
                continue
            hit_s = l[t] <= sp if sd == 1 else h[t] >= sp
            hit_t = False
            if not np.isnan(tp):
                hit_t = h[t] >= tp if sd == 1 else l[t] <= tp
            if sd == 1:
                mfe = max(mfe, h[t] / en - 1.0)
                mae = min(mae, l[t] / en - 1.0)
            else:
                mfe = max(mfe, 1.0 - l[t] / en)
                mae = min(mae, 1.0 - h[t] / en)
            if hit_s:
                px = sp
                if ((sd == 1 and o[t] < sp) or (sd == -1 and o[t] > sp)):
                    px = o[t]
                gross = (px / en - 1.0) * sd
                fee = fee_in + fee_stop
                cd = -2 if hit_t else -1
                texit = t
                break
            if hit_t:
                gross = (tp / en - 1.0) * sd
                fee = fee_in + fee_tgt
                cd = 1
                texit = t
                break
        if cd == -9:
            if end <= n_valid:
                t = end - 1
                while t >= e and np.isnan(c[t]):
                    t -= 1
                if t >= e:
                    gross = (c[t] / en - 1.0) * sd
                    fee = fee_in + fee_time
                    cd = 0
                    texit = t
            elif delisted:
                t = n_valid - 1
                while t >= e and np.isnan(c[t]):
                    t -= 1
                if t >= e:
                    gross = (c[t] / en - 1.0) * sd
                    fee = fee_in + fee_time
                    cd = 2
                    texit = t
        if cd != -9:
            fund = (fcum[texit] - fcum[e]) * sd
            R[j] = (gross - fee - fund) / risk
            G[j] = gross / risk
            CST[j] = (fee + fund) / risk
            code[j] = cd
            tex[j] = texit
            MFE[j] = mfe / risk
            MAE[j] = mae / risk
    return R, G, CST, code, tex, MFE, MAE
