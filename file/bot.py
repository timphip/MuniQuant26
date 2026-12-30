"""下单机器人：按 rule.json 里的规则自动交易一道题。

用法（分析的 60 分钟内启动，保持运行到结束）:
    python bot.py 历史数据文件夹 --check     只检查密钥、账户和规则，不下单
    python bot.py 历史数据文件夹             正式运行

密钥启动后再粘贴，不显示、不保存。不要把密钥写进命令、代码或聊天。
muniquant_client.py 放在本文件夹或上一级文件夹。
"""

import argparse
from collections import defaultdict
import csv
from datetime import date, timedelta
import getpass
import json
from pathlib import Path
import sys
from typing import Tuple

import pandas as pd

sys.path.append(str(Path(__file__).resolve().parent.parent))
from muniquant_client import APIError, Client  # noqa: E402

# ========== 第一部分：规则怎么算（原 rules.py） ==========
# 一天 12 根小时线，编号 0-11（08:00-19:00）。第 t 根线的仓位在它开盘时建立。
# 今天早上的判断只用昨天收盘价和 tradable_from_bar 为今天 08:00 的新闻。

BARS = 12
STRONG = 0.5
COST = 0.00025  # 每次成交 2.5 个基点
PERIODS = ("全月", "月初(1-5)", "月末(26-)", "月初+月末", "月中(6-25)",
           "星期一", "星期二", "星期三", "星期四", "星期五")
WARMUP = 60  # 前 60 天只用来算技术指标
MAX_SWING = 5  # 多日规则最多拿几天
KEEP = 250  # 算指标时最多往回看这么多天。MACD 需要较长的历史，分析和实盘必须一样


def periods_of(day):
    d = date.fromisoformat(day)
    out = {"全月", "星期" + "一二三四五六日"[d.weekday()]}
    if d.day <= 5:
        out |= {"月初(1-5)", "月初+月末"}
    elif d.day >= 26:
        out |= {"月末(26-)", "月初+月末"}
    else:
        out.add("月中(6-25)")
    return out


def news_signals(items):
    out = set()
    for n in items:
        name = f"{n.get('window')}|{n.get('category')}|{n.get('sentiment')}"
        out.add(name)
        if float(n.get("strength") or 0) >= STRONG:
            out.add(name + "|强")
    return out


def _rsi(values, n=14):
    changes = [b - a for a, b in zip(values[-n - 1:], values[-n:])]
    gain, loss = sum(max(c, 0) for c in changes), sum(max(-c, 0) for c in changes)
    return 50.0 if gain == loss == 0 else 100 * gain / (gain + loss)


# 下面这个类里的公式原样摘自 PandaAI 的 panda_factor（factor_utils.py，版本 a783e69），一字未改。
# 来源 https://github.com/PandaAI-Tech/panda_factor ，许可证 AGPL-3.0。
class FactorUtils:
    @staticmethod
    def SUM(series: pd.Series, window: int = 20) -> pd.Series:
        """Calculate rolling sum"""
        # Handle FactorSeries type
        if hasattr(series, 'series'):
            series = series.series

        return series.groupby(level='symbol').rolling(window=window, min_periods=1).sum().droplevel(0)

    @staticmethod
    def RD(S: pd.Series, D=3) -> pd.Series:
        """Round to D decimal places while preserving index"""
        return S.round(D)

    @staticmethod
    def REF(S: pd.Series, N=1) -> pd.Series:
        """Shift entire series by N periods (generates NAN), preserving index"""
        # Handle FactorSeries type
        if hasattr(S, 'series'):
            S = S.series

        return S.shift(N)

    @staticmethod
    def MA(S: pd.Series, N: int) -> pd.Series:
        """Calculate N-period simple moving average"""
        return S.rolling(N).mean()

    @staticmethod
    def EMA(S: pd.Series, N: int) -> pd.Series:
        """Calculate exponential moving average, requires S>4*N periods for accuracy, EMA needs at least 120 periods, alpha=2/(span+1)"""
        return S.ewm(span=N, adjust=False).mean()

    @staticmethod
    def COUNT(S: pd.Series, N: int) -> pd.Series:
        """COUNT(CLOSE>O, N): Count number of True values in last N days"""
        return FactorUtils.SUM(S, N)

    @staticmethod
    def MACD(CLOSE: pd.Series, SHORT: int = 12, LONG: int = 26, M: int = 9) -> Tuple[pd.Series, pd.Series, pd.Series]:
        """Calculate MACD indicator using EMA, requires 120 days for accuracy

        Args:
            CLOSE: Close price series
            SHORT: Short period EMA, default 12
            LONG: Long period EMA, default 26
            M: Signal line period, default 9

        Returns:
            Tuple[pd.Series, pd.Series, pd.Series]: DIF (MACD line), DEA (signal line), MACD histogram
        """
        DIF = FactorUtils.EMA(CLOSE, SHORT) - FactorUtils.EMA(CLOSE, LONG)
        DEA = FactorUtils.EMA(DIF, M)
        MACD = (DIF - DEA) * 2
        return DIF, DEA, FactorUtils.RD(MACD)

    @staticmethod
    def BIAS(CLOSE: pd.Series, L1: int = 6, L2: int = 12, L3: int = 24) -> pd.Series:
        """Calculate BIAS indicator, returns BIAS1 line"""
        BIAS1 = (CLOSE - FactorUtils.MA(CLOSE, L1)) / FactorUtils.MA(CLOSE, L1) * 100
        return FactorUtils.RD(BIAS1)

    @staticmethod
    def PSY(CLOSE: pd.Series, N: int = 12, M: int = 6) -> pd.Series:
        """Calculate PSY indicator, returns PSY line"""
        PSY = FactorUtils.COUNT(CLOSE > FactorUtils.REF(CLOSE, 1), N) / N * 100
        return FactorUtils.RD(PSY)


def panda_signals(closes):
    """PandaAI 的 3 个指标到多少算信号。标准是我们定的，不是 PandaAI 的。"""
    index = pd.MultiIndex.from_product([range(len(closes)), ["X"]], names=["date", "symbol"])
    close = pd.Series(closes, index=index, dtype=float)
    macd = FactorUtils.MACD(close)[2].iloc[-1]
    psy = FactorUtils.PSY(close).iloc[-1]
    bias = FactorUtils.BIAS(close).iloc[-1]
    checks = (macd > 0, psy >= 66, psy <= 34, bias > 2, bias < -2)
    return {name for name, hit in zip(PANDA_NAMES, checks) if hit}


def price_signals(closes):
    """closes：到昨天为止的每日收盘价。"""
    if len(closes) < WARMUP:
        return set()
    last, out = closes[-1], set()
    for n in (1, 3, 5, 10, 20):
        if last > closes[-1 - n]:
            out.add(f"过去{n}天上涨")
    for n in (20, 50):
        if last > sum(closes[-n:]) / n:
            out.add(f"高于{n}日均线")
    if last >= max(closes[-20:]):
        out.add("20日新高")
    if last <= min(closes[-20:]):
        out.add("20日新低")
    r = _rsi(closes)
    if r > 70:
        out.add("RSI超过70")
    if r < 30:
        out.add("RSI低于30")
    tail = closes[-4:]
    if tail[0] < tail[1] < tail[2] < tail[3]:
        out.add("连涨3天")
    if tail[0] > tail[1] > tail[2] > tail[3]:
        out.add("连跌3天")
    return out | panda_signals(closes)


PANDA_NAMES = ("MACD大于0", "PSY高(≥66)", "PSY低(≤34)", "BIAS高于+2%", "BIAS低于-2%")
PRICE_NAMES = PANDA_NAMES + tuple([f"过去{n}天上涨" for n in (1, 3, 5, 10, 20)]
                    + ["高于20日均线", "高于50日均线", "20日新高", "20日新低",
                       "RSI超过70", "RSI低于30", "连涨3天", "连跌3天"])


class Day:
    """一天里到目前为止知道的信息。"""

    def __init__(self, day, closes, morning, past=()):
        self.day = day
        self.periods = periods_of(day)
        self.morning = news_signals(morning) | price_signals(closes)
        # 今天和前几天早上的情况，今天在最前面。多日规则要用
        self.recent = [(self.periods, self.morning), *past][:MAX_SWING]
        self.events = []  # 盘中新闻：(从第几根线可以交易, 信号)

    def add_news(self, bar, items):
        if items:
            self.events.append((bar, news_signals(items)))


def rule_side(rule, day, bar):
    """某条规则在某天第 bar 根线想要的方向：1 买，-1 卖空，0 空仓。"""
    if rule["kind"] == "swing":  # 信号出现后连续拿几天，隔夜不平仓；期间再出现就重新计时
        need = set(rule["signal"].split("&"))
        hit = any(rule["period"] in p and need <= m for p, m in day.recent[:rule["days"]])
        return rule["on"] if hit else 0
    if rule.get("delay"):  # 隔几天才做：看的是 delay 个交易日之前早上的信号和日期
        if len(day.recent) <= rule["delay"] or bar >= rule["hold"]:
            return 0
        periods, morning = day.recent[rule["delay"]]
        return rule["on"] if rule["period"] in periods and morning.issuperset(rule["signal"].split("&")) else 0
    if rule["period"] not in day.periods:
        return 0
    if rule["kind"] == "calendar":
        return rule["on"]
    if rule["kind"] == "day":
        if bar >= rule["hold"]:
            return 0
        # 信号里有 & 表示几个条件要同时出现
        return rule["on"] if day.morning.issuperset(rule["signal"].split("&")) else rule["off"]
    if rule.get("hour"):  # 只拿某一小时：那天到这个钟点为止出现过这条新闻，才买卖这一小时
        hit = bar == rule["hour"] - 8 and any(b <= bar and rule["signal"] in s for b, s in day.events)
        return rule["on"] if hit else 0
    hit = any(b <= bar < b + rule["hold"] and rule["signal"] in s for b, s in day.events)
    return rule["on"] if hit else 0


def target_side(rules, day, bar):
    total = sum(rule_side(r, day, bar) for r in rules)
    return (total > 0) - (total < 0)


def next_bar(bar):
    """'2026-12-25 19:00' -> '2026-12-28 08:00'（跳过周末）。"""
    day, hour = bar[:10], int(bar[11:13])
    if hour < 19:
        return f"{day} {hour + 1:02d}:00"
    d = date.fromisoformat(day) + timedelta(days=1)
    while d.weekday() >= 5:
        d += timedelta(days=1)
    return f"{d} 08:00"


def load_history(folder):
    """返回 (日期列表, 每天 12 根线的开盘价, 收盘价, 新闻字典[可交易的小时线])。"""
    folder = Path(folder)
    with open(folder / "prices_hourly.csv", encoding="utf-8-sig", newline="") as f:
        prices = list(csv.DictReader(f))
    news = defaultdict(list)
    with open(folder / "news.csv", encoding="utf-8-sig", newline="") as f:
        for n in csv.DictReader(f):
            if n["timestamp"][:16] > n["tradable_from_bar"]:
                raise ValueError("有新闻的发布时间晚于可交易时间")
            news[n["tradable_from_bar"]].append(n)
    if len(prices) % BARS or any(int(p["timestamp"][11:13]) != 8 + i % BARS for i, p in enumerate(prices)):
        raise ValueError("小时线不完整")
    days = [p["timestamp"][:10] for p in prices[::BARS]]
    opens = [[float(p["open"]) for p in prices[i:i + BARS]] for i in range(0, len(prices), BARS)]
    closes = [[float(p["close"]) for p in prices[i:i + BARS]] for i in range(0, len(prices), BARS)]
    return days, opens, closes, news


def make_days(days, daily_closes, news):
    out = []
    for i, d in enumerate(days):
        day = Day(d, daily_closes[max(0, i - KEEP):i], news.get(f"{d} 08:00", []), out[-1].recent if out else ())
        for b in range(1, BARS):
            day.add_news(b, news.get(f"{d} {8 + b:02d}:00", []))
        out.append(day)
    return out


def describe(rule):
    word = {1: "买入", -1: "卖空", 0: "不交易"}
    if rule["kind"] == "calendar":
        return f"{rule['period']}：每天{word[rule['on']]}"
    if rule["kind"] == "swing":
        return f"{rule['period']}，出现「{rule['signal'].replace('&', ' 且 ')}」→ {word[rule['on']]}，连续拿{rule['days']}天"
    span = "到当天收盘" if rule["hold"] >= BARS else f"持有{rule['hold']}小时"
    text = f"{rule['period']}，出现「{rule['signal'].replace('&', ' 且 ')}」→ {word[rule['on']]}"
    if rule["kind"] == "day":
        text += f"，没出现 → {word[rule['off']]}"
    if rule.get("delay"):
        text += f"，隔{rule['delay']}个交易日才做"
    if rule.get("hour"):
        span = f"只拿 {rule['hour']}:00 那一小时"
    return text + f"，{span}"


# ========== 第二部分：接收行情、下单 ==========

SERVER = "https://qualifier.muniquant.org"
LOTS = 5  # 每次 5 手 = 一笔订单。Sharpe 基本不受手数影响，手数小更稳


class Brain:
    """只负责想要什么方向，不碰网络。"""

    def __init__(self, rules, days, closes, news=None):
        self.rules = rules
        ends = [c[-1] for c in closes]
        self.past = ()  # 开盘前几天早上的情况，多日规则开盘第一天就要用
        for i in range(max(0, len(days) - MAX_SWING), len(days)):
            self.past = Day(days[i], ends[max(0, i - KEEP):i], (news or {}).get(f"{days[i]} 08:00", []), self.past).recent
        self.closes = [c[-1] for c in closes][-KEEP:]
        self.next = next_bar(f"{days[-1]} 19:00")
        self.day = None
        self.waiting = []  # 已收到、下一根线才能交易的新闻
        self.step = -1

    def add_news(self, items):
        self.waiting += items

    def on_tick(self, msg):
        """处理一根刚走完的小时线，返回下一根线想要的方向。"""
        bar = (msg.get("qualifier") or {}).get("bar") or self.next
        if bar != self.next:
            raise ValueError(f"时间对不上：收到 {bar}，应该是 {self.next}。历史文件夹是不是这道题的？")
        if self.day is None:  # 第一根线：开盘前没有机会下单，但要先登记当天的新闻
            self._open(bar)
        self.step = msg.get("step", self.step + 1)
        self.add_news(msg.get("news") or [])
        if bar.endswith("19:00"):
            self.closes = (self.closes + [float(msg["mid"])])[-KEEP:]
        self.next = next_bar(bar)
        self._open(self.next)
        return target_side(self.rules, self.day, int(self.next[11:13]) - 8)

    def _open(self, bar):
        due = [n for n in self.waiting if (n.get("tradable_from_bar") or "") <= bar]
        self.waiting = [n for n in self.waiting if (n.get("tradable_from_bar") or "") > bar]
        t = int(bar[11:13]) - 8
        if t == 0 or self.day is None:
            past = self.day.recent if self.day else self.past
            self.day = Day(bar[:10], self.closes, due, past)
        else:
            self.day.add_news(t, due)


def trade(client, have, want):
    """把仓位从 have 调到 want。仓位已知时直接下单、之后再核对，省掉下单前的两次查询。"""
    if have is None:
        return client.target_position(want)
    while have != want:
        qty = min(abs(want - have), 5)
        client.order("buy" if want > have else "sell", qty)
        have += qty if want > have else -qty
    return client.position()


def run(client, brain, lots=LOTS, say=print):
    have, want, total, started = None, 0, None, False
    for msg in client.stream():
        kind = msg["type"]
        if kind == "snapshot":
            total = msg.get("total_steps") or total
            if msg.get("state") == "ready":
                brain.waiting = [n for n in msg.get("news") or [] if n.get("step") == -1]
                have = client.position()
                say(f"已连接，等待开盘。开盘前新闻 {len(brain.waiting)} 条")
            elif msg.get("state") == "running":  # 中途启动或重连：补上错过的部分，不补下单
                if not started and brain.step < 0:
                    brain.waiting = [n for n in client.news() if n.get("step") == -1]
                for t in client.ticks(brain.step)["ticks"]:
                    if t["step"] > brain.step:
                        want = brain.on_tick(t) * lots
                started, have = True, None
                say(f"补上历史进度到第 {brain.step} 步")
            continue
        if kind == "finished":
            try:
                a = client.account()
                say(f"结束。权益 {a['equity']:,.0f}，完成交易 {a.get('completed_trades', '见网页')}")
            except APIError as exc:
                say(f"结束。账户读取失败：{exc}")
            return
        if kind != "tick" or msg.get("step", 0) <= brain.step:
            continue
        started = True
        want = brain.on_tick(msg) * lots
        last = total is not None and msg.get("step") >= total - 1
        if msg.get("recovered") or last:
            have = None if msg.get("recovered") else have
            continue
        if have != want:
            try:
                have = trade(client, have, want)
                say(f"{brain.next}  目标 {want:+d} 手，现有 {have:+d} 手")
            except APIError as exc:
                have = None  # 下一根线重新核对再试
                say(f"{brain.next}  下单失败，下一根线重试：{exc}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--fallback", action="store_true", help="规则没通过检验也照样交易（保底）")
    args = parser.parse_args()
    plan = json.loads((args.folder / "rule.json").read_text())
    days, _, closes, news = load_history(args.folder)
    if plan["last_day"] != days[-1]:
        sys.exit("rule.json 和历史数据不是同一道题，请重新运行 find_rule.py")
    print("规则：")
    for rule in plan["rules"]:
        print("  " + describe(rule))
    if not plan["confirmed"] and not (args.fallback or args.check):
        sys.exit("这条规则没有通过检验。确定要保底交易，请加 --fallback")
    key = getpass.getpass("粘贴机器人密钥（不会显示），回车：").strip()
    with Client(SERVER, key) as client:
        a, m = client.account(), client.market()
        print(f"账户正常：权益 {a['equity']:,.0f}，全队持仓 {a['position']} 手，市场状态 {m.get('state')}")
        if a["position"]:
            print("注意：账户里已有持仓，先确认是不是队友或其他机器人在交易")
        if not args.check:
            run(client, Brain(plan["rules"], days, closes, news), plan.get("lots", LOTS))


if __name__ == "__main__":
    main()
