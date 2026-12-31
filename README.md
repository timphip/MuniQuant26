# MuniQuant26

My strategy for the online qualifier of the Munich Quant Championship 2026/27. I had almost no finance background before this, so I learned most of this along the way. Everything here is simulated trading on synthetic data, no real money.

The basic idea is to let a bot trade as long as I have a rule that passed my tests. If it doesn't work in the live session, I turn the bot off and trade by hand.

My team finished 236th out of 333 ranked teams with 560.36 points. The top 32 went to the final, so we didn't make it.

## What's in here

- `results.md`: the results of all 12 challenges we played
- `analysis_12-19.html`: all the calculations for the 12-19 challenge. GitHub only shows the code, so download it and open it in a browser.
- `file/find_rule.py`: searches the price and news history for rules
- `file/bot.py`: trades the rule during the live session
- `file/muniquant_client.py`: the API client from the organisers

The comments in the Python files are in Chinese. The price and news data is not included because it was only meant for participants.

## How a challenge works

For each challenge you get about six years of hourly prices and news. After you press Start you have 60 minutes to look at the data, and then the live trading starts on its own. It runs for about 17 minutes, which is 170 trading days in the simulation. You can't pause it or play it again.

## What I do

**Finding a rule.** I go through a fixed list of simple ideas: weekday, time of the month, hour, type of news, and some combinations. In one challenge I made this list a lot longer, and the rules I got from it did badly on new data. After that I went back to the short list.

I only search in the first 80% of the data. To keep a rule, I want it to make money after fees, have a p-value below 0.05 divided by the number of ideas I tested, and still have at least half of its effect in the last year. I added the last one because many rules looked great for years and then just stopped working.

**Testing it.** Then I try the rule on the last 20%, which I haven't looked at until then. If it loses money there, I don't use it.

**Running the bot.** If the rule survives, the bot trades it with a fixed size and I watch.

**Switching to manual.** If orders fail, or the bot does nothing for much longer than it should, or it loses a lot more than in my tests, I take over. I stop the bot first, then close its position, and only then start trading myself. Otherwise the bot and I would be trading on the same account at the same time.

A couple of losing trades is not a reason to switch. The rule I used on 12-19 lost money on 38% of its days in the training data and was still profitable overall.

If I don't find any rule in the 60 minutes, I trade by hand from the start.

## Results

These are four of the challenges, picked because they show the different cases. The full list is in [results.md](results.md).

| Challenge | How I traded | Return | Sharpe | Trades |
|---|---|---:|---:|---:|
| 12-19 | bot | +3.43% | 1.63 | 13 |
| 12-23 | started with the bot, then manual | +5.01% | 1.96 | 18 |
| 12-27 | manual | -5.67% | -1.10 | 16 |
| 12-28 | manual, no rule found | +2.15% | 0.75 | 18 |

**12-19** went the way I wanted. The rule was: if there is negative inventory news before the market opens, buy at the open and sell at the end of the day, but only at the start or end of the month (1st to 5th, or from the 26th). After fees it made 0.34% per day on the training data and 0.28% on the last 20%. The details are in [analysis_12-19.html](analysis_12-19.html).

On **12-23** the bot didn't place a single order for the first few minutes, so I took over and did the rest by hand.

**12-27** was my worst one. The price went down for the first seven minutes or so and I thought it would keep going down. It went up instead, and I was on the wrong side for a lot of it.

My team played 12 challenges in total, 6 with a profit and 6 with a loss. The average Sharpe was 0.37. I don't think 12 sessions are enough to say if that was skill or luck.

## What I would change

- Decide before the session at what loss I switch to manual. I decided it while trading, and that's hard to do calmly.
- Let the bot print why it isn't trading. On 12-23 I couldn't tell if it was waiting for a signal or if something was broken.
- Practice manual trading more. My three manual results are all over the place.

## Credits

The indicator formulas in `bot.py` (MACD, BIAS, PSY) are from [panda_factor](https://github.com/PandaAI-Tech/panda_factor), which is under AGPL-3.0. `muniquant_client.py` belongs to the organisers. The MIT license in this repo does not cover these two parts.
