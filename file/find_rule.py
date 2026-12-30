"""自动找规律：从一道题的历史数据里搜索规则，并排除碰巧的结果。

用法:  python find_rule.py 历史数据文件夹            找规律，结果存为该文件夹里的 rule.json
       python find_rule.py 历史数据文件夹 --shuffle-check 200    打乱数据，看会误报多少次

流程：
  1. 按时间切成 训练 60% / 验证 20% / 测试 20%
  2. 候选 = 信号（早上的新闻、盘中新闻、价格走势、纯日期）× 日期范围 × 持有时间
     早上的信号有两种做法：没出现时反着做，或者没出现就空着
     也试两个早上的信号同时出现（价格+新闻、新闻+新闻），以及出现后连续拿 2、3、5 天
  3. 训练集 p < 0.001 才留下；训练+验证合起来 p < 0.05/候选总数，且验证集也赚钱，才算过关
  4. 同一个信号的同一种做法只留最好的一条，最多 8 条进入期末考
  5. 期末考：每条规则单独用最近 20% 的数据考一次，p < 0.05/条数，且最近 10% 也赚钱
     （题目里会埋"过期规律"：前几年很强，最近已经失效。所以必须逐条考，不能合起来考）

找不到的规律：三个以上条件叠加、开盘 1 小时内的细节等。
"""

import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np
from scipy import stats

from bot import BARS, COST, PERIODS, PRICE_NAMES, WARMUP, describe, load_history, make_days, target_side

SCREEN = 0.001
MIN_DAYS = 20
MAX_FINAL = 8
SWING_DAYS = (2, 3, 5)
MIN_SIGNALS = 10
MIN_TRADES = 8
LIVE_DAYS = 170


def hourly_pnl(pos, hourly):
    """pos、hourly 都是 天×12。只在仓位变化时付成本。"""
    p = pos.ravel().astype(float)
    pnl = p * hourly.ravel() - COST * np.abs(np.diff(np.r_[0.0, p]))
    pnl[-1] -= COST * abs(p[-1])
    return pnl


def sharpe(pos, hourly):
    r = hourly_pnl(pos, hourly)
    sd = r.std(ddof=1)
    return float(r.mean() / sd * np.sqrt(252 * BARS)) if sd > 0 else 0.0


def count_trades(pos):
    p = np.r_[0, pos.ravel(), 0]
    return int(((p[1:] != p[:-1]) & (p[1:] != 0)).sum())


def welch(y, a, b):
    """a、b 是 天×候选 的 0/1 矩阵，比较两组 y 的均值。返回 p、两组均值、两组 t 值。"""
    def group(m):
        n = m.sum(0)
        k = np.maximum(n, 2)
        mean = (y @ m) / k
        var = np.maximum((y ** 2) @ m - k * mean ** 2, 1e-18) / (k - 1)
        return n, mean, var / k
    na, ma, va = group(a)
    nb, mb, vb = group(b)
    t = (ma - mb) / np.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / np.maximum(na - 1, 1) + vb ** 2 / np.maximum(nb - 1, 1))
    p = 2 * stats.t.sf(np.abs(t), df)
    p[(na < MIN_DAYS) | (nb < MIN_DAYS)] = 1.0
    return p, ma, mb, ma / np.sqrt(va), mb / np.sqrt(vb)


def one_sample(x, m):
    """x：天×候选 的当日收益，m：哪些天有仓位。检验平均收益是不是 0。"""
    n = m.sum(0)
    k = np.maximum(n, 2)
    mean = (x * m).sum(0) / k
    var = np.maximum(((x * m) ** 2).sum(0) - k * mean ** 2, 1e-18) / (k - 1)
    t = mean / np.sqrt(var / k)
    p = 2 * stats.t.sf(np.abs(t), k - 1)
    p[n < MIN_DAYS] = 1.0
    return p, mean


def side(mean, t):
    return int(np.sign(mean)) if abs(mean) > 2 * COST and abs(t) > 1 else 0


class Candidates:
    def __init__(self, days, hourly):
        self.hourly = hourly
        period = {p: np.array([p in d.periods for d in days]) for p in PERIODS}
        logs = np.log1p(hourly)
        # 早上就能决定的信号
        names = sorted({s for d in days for s in d.morning} | set(PRICE_NAMES))
        self.day_meta, on, off = [], [], []
        for s in names:
            has = np.array([s in d.morning for d in days])
            for p in PERIODS:
                self.day_meta.append((s, p))
                on.append(has & period[p])
                off.append(~has & period[p])
        # 两个条件同时出现才交易：价格 + 早上新闻，或两类早上新闻。只看全月，没出现就空着
        table = {s: np.array([s in d.morning for d in days]) for s in names}
        news = [s for s in names if s.count("|") == 2]
        pairs = [(a, b) for a in PRICE_NAMES for b in news] + list(combinations(news, 2))
        self.pair_meta = [f"{a}&{b}" for a, b in pairs]
        self.pair = np.array([table[a] & table[b] for a, b in pairs], float).T
        self.on, self.off = np.array(on, float).T, np.array(off, float).T
        self.y = {h: np.expm1(logs[:, :h].sum(1)) for h in (3, BARS)}
        # 盘中新闻和纯日期：直接算每天的收益
        self.ev_meta, held = [], []
        for p in PERIODS:
            self.ev_meta.append(dict(kind="calendar", period=p))
            held.append(np.repeat(period[p][:, None], BARS, 1))
        for s in sorted({s for d in days for _, e in d.events for s in e}):
            for h in (3, BARS):
                grid = np.zeros((len(days), BARS), bool)
                for i, d in enumerate(days):
                    for b, e in d.events:
                        if s in e:
                            grid[i, b:b + h] = True
                for p in PERIODS:
                    self.ev_meta.append(dict(kind="intraday", signal=s, period=p, hold=h))
                    held.append(grid & period[p][:, None])
        held = np.array(held)
        self.ev_x = np.einsum("cdb,db->dc", held, hourly)
        self.ev_m = held.any(2).T.astype(float)
        # 早上信号出现后连续拿几天
        self.swing = {}
        for k in SWING_DAYS:
            held = self.on.copy()
            for j in range(1, k):
                held[j:] = np.maximum(held[j:], self.on[:-j])
            self.swing[k] = held
        self.total = (4 + len(SWING_DAYS)) * len(self.day_meta) + 2 * len(self.pair_meta) + len(self.ev_meta)

    def test(self, part):
        """对 part 这段数据检验全部候选，返回 [(p, 规则)]，顺序固定。"""
        out = []
        for h, y in self.y.items():
            p, ma, mb, ta, tb = welch(y[part], self.on[part], self.off[part])
            for i, (s, per) in enumerate(self.day_meta):
                out.append((p[i], lambda i=i, s=s, per=per, h=h, ma=ma, mb=mb, ta=ta, tb=tb: dict(
                    kind="day", signal=s, period=per, hold=h, on=side(ma[i], ta[i]), off=side(mb[i], tb[i]))))
            # 同样的信号，但没出现就空着
            p1, m1 = one_sample(y[part][:, None], self.on[part])
            for i, (s, per) in enumerate(self.day_meta):
                out.append((p1[i], lambda i=i, s=s, per=per, h=h, m1=m1: dict(
                    kind="day", signal=s, period=per, hold=h,
                    on=int(np.sign(m1[i])) if abs(m1[i]) > 2 * COST else 0, off=0)))
            p2, m2 = one_sample(y[part][:, None], self.pair[part])
            for i, s in enumerate(self.pair_meta):
                out.append((p2[i], lambda i=i, s=s, h=h, m2=m2: dict(
                    kind="day", signal=s, period="全月", hold=h,
                    on=int(np.sign(m2[i])) if abs(m2[i]) > 2 * COST else 0, off=0)))
        for k, held in self.swing.items():
            p3, m3 = one_sample(self.y[BARS][part][:, None], held[part])
            p3[self.on[part].sum(0) < MIN_SIGNALS] = 1.0
            for i, (s, per) in enumerate(self.day_meta):
                out.append((p3[i], lambda i=i, s=s, per=per, k=k, m3=m3: dict(
                    kind="swing", signal=s, period=per, days=k,
                    on=int(np.sign(m3[i])) if abs(m3[i]) * k > 2 * COST else 0)))
        p, mean = one_sample(self.ev_x[part], self.ev_m[part])
        for i, meta in enumerate(self.ev_meta):
            out.append((p[i], lambda i=i, meta=meta, mean=mean: dict(meta, on=int(np.sign(mean[i])))))
        return out


def positions(rules, days):
    return np.array([[target_side(rules, d, b) for b in range(BARS)] for d in days])


def search(days, hourly):
    n = len(days)
    a, b = int(n * 0.6), int(n * 0.8)
    train, valid, both, test = slice(0, a), slice(a, b), slice(0, b), slice(b, n)
    cand = Candidates(days, hourly)
    first, second = cand.test(train), cand.test(both)
    limit = 0.05 / cand.total
    order = sorted(range(len(second)), key=lambda i: second[i][0])
    top = [(first[i][0], second[i][0], second[i][1]()) for i in order[:10]]

    passed = []
    for i in order:
        if second[i][0] >= limit:
            break
        rule = second[i][1]()
        if first[i][0] < SCREEN and (rule["on"] or rule.get("off")):
            pos = positions([rule], days)
            if sharpe(pos[train], hourly[train]) > 0 and sharpe(pos[valid], hourly[valid]) > 0:
                passed.append((second[i][0], rule))
    # 同一个信号、同一种做法（没出现时反着做 / 空着 / 拿几天）只留 p 值最小的一条，进入"期末考"
    finalists, seen = [], set()
    for _, rule in passed:
        base = (rule.get("signal", rule["period"]).replace("|强", ""), bool(rule.get("off")), rule["kind"])
        if base not in seen and len(finalists) < MAX_FINAL:
            seen.add(base)
            finalists.append(rule)
    exam = []
    for rule in finalists:
        pos = positions([rule], days)
        daily = hourly_pnl(pos[test], hourly[test]).reshape(-1, BARS).sum(1)
        on = (pos[test] != 0).any(1)
        active, half = daily[on], len(daily) // 2
        p = float(stats.ttest_1samp(active, 0, alternative="greater").pvalue) if len(active) > 2 else 1.0
        recent = float(daily[half:].sum())
        exam.append(dict(rule=rule, p=p, mean=float(active.mean()) if len(active) else 0.0,
                         before=sharpe(pos[both], hourly[both]), after=sharpe(pos[test], hourly[test]),
                         ok=p < 0.05 / len(finalists) and recent > 0))
    chosen = [e["rule"] for e in exam if e["ok"]]
    result = None
    if chosen:
        pos = positions(chosen, days)
        result = dict(sharpe=sharpe(pos[test], hourly[test]), trades=count_trades(pos[test]),
                      per_live=count_trades(pos) * LIVE_DAYS / n)
    return dict(total=cand.total, limit=limit, top=top, passed=passed, exam=exam, chosen=chosen, result=result)


def prepare(folder):
    days, opens, closes, news = load_history(folder)
    hourly = np.array(closes) / np.array(opens) - 1
    return days, hourly, float(opens[0][0]), news


def build(days, hourly, start, news):
    daily = (start * np.cumprod((1 + hourly).prod(1))).tolist()
    return make_days(days, daily, news)[WARMUP:], hourly[WARMUP:]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--shuffle-check", type=int, default=0, metavar="次数")
    args = parser.parse_args()
    days, hourly, start, news = prepare(args.folder)

    if args.shuffle_check:
        rng = np.random.default_rng(0)
        chosen = final = 0
        for _ in range(args.shuffle_check):
            r = search(*build(days, hourly[rng.permutation(len(days))], start, news))
            chosen += bool(r["exam"])
            final += len(r["exam"]) > 0 and bool(r["chosen"])
        print(f"打乱 {args.shuffle_check} 次：进入期末考 {chosen} 次，最终误报 {final} 次")
        return

    r = search(*build(days, hourly, start, news))
    print(f"共 {len(days)} 天，{days[0]} 到 {days[-1]}；候选 {r['total']} 种，过关标准 p < {r['limit']:.1e}")
    print("\np 值最小的 10 种（训练 / 训练+验证）：")
    for p1, p2, rule in r["top"]:
        print(f"  {p1:.0e} / {p2:.0e}  {describe(rule)}")
    print(f"\n过关 {len(r['passed'])} 种，去重后 {len(r['exam'])} 条进入期末考（最近 20% 的数据）：")
    for e in r["exam"]:
        print(f"  {'通过' if e['ok'] else '淘汰'}  Sharpe 以前 {e['before']:.2f} → 最近 {e['after']:.2f}，"
              f"平均每天 {e['mean']:+.2%}，p={e['p']:.1e}  {describe(e['rule'])}")
    rules, ok = r["chosen"], bool(r["chosen"])
    if ok:
        t = r["result"]
        print(f"\n结论：采用 {len(rules)} 条。最近 20% 数据上合起来 Sharpe {t['sharpe']:.2f}，"
              f"预计比赛中约 {t['per_live']:.0f} 次交易"
              + ("。" if t["per_live"] >= MIN_TRADES else "（少于 8 次，会扣分！）"))
    else:
        pool = [e["rule"] for e in sorted(r["exam"], key=lambda e: -e["after"])] or [x[2] for x in r["top"]]
        rules = [next((x for x in pool if x["on"] or x.get("off")), pool[0])]
        print("\n结论：没有找到可信的规律。rule.json 里存的只是保底，避免 0 交易得 0 分：")
        print("  ? " + describe(rules[0]))
    path = args.folder / "rule.json"
    path.write_text(json.dumps(dict(confirmed=ok, last_day=days[-1], rules=rules), ensure_ascii=False, indent=2))
    print(f"\n已保存 {path}")


if __name__ == "__main__":
    main()
