# Do Insider Cluster Buys Beat the Market?

A Python project that scrapes insider stock purchases from OpenInsider, measures how each stock performed afterward compared to the market, and tests whether purchases made as a **cluster** (3 or more different insiders buying the same stock within 30 days) did better than purchases by fewer insiders.

Built for my Master of Science in Business Analytics coursework at the University of Notre Dame.

## Question

Do stocks that insiders buy as a cluster beat the S&P 500 by more than stocks with only one or two insider buyers?

## What the project does

1. Scrapes insider purchases from [OpenInsider](http://openinsider.com) with `requests` and `BeautifulSoup`.
2. Cleans the table (keeps purchases, converts text like `$54,910` to numbers).
3. Downloads daily prices from Yahoo Finance with `yfinance` and calculates each stock's return 1 month, 6 months, and 1 year after the purchase.
4. Subtracts the market's return over the same dates (SPY for the S&P 500, IWM for small companies) to get the **excess return**.
5. Labels each purchase as a cluster or non-cluster purchase.
6. Compares the two groups with summary tables, a t-test, and boxplots.

## Files

- `insider_project_v6.qmd`: the full analysis (Quarto document with Python code and written explanations)
- `README.md`: this file

## How to run it

1. Install [Quarto](https://quarto.org/) and Python 3.
2. Install the packages:
   ```
   pip install requests beautifulsoup4 pandas yfinance seaborn matplotlib scipy jupyter
   ```
3. Open `insider_project_v6.qmd` in VS Code (or another editor) and run the cells from the top, or render it from a terminal:
   ```
   quarto render insider_project_v6.qmd
   ```
4. The first run downloads prices for every ticker, so it can take several minutes. Prices are saved in a `cache` folder, and later runs reuse them.

The first code cell saves files to `~/Documents/insider_project`. Change `project_dir` if you want a different folder.

## Summary of results

The search link returned 195 purchases, with trade dates from December 2021 to November 2024. 141 had price data. Only 14 purchases were cluster buys (11 with price data), and they came from 4 companies.

In this sample, cluster purchases did not beat the market. Their average excess return against the S&P 500 was lower than the other group's at 1 month, 6 months, and 1 year, though only the 1-month gap was statistically significant (p = 0.034).

## Limitations

- **Small sample.** The cluster group is only a few companies, so one bad stock can move the average.
- **Large purchases only.** The search's minimum value filter appears to be in thousands of dollars, so the sample is mostly very large purchases by major shareholders, not typical executive buying.
- **Survivorship bias.** Purchases in delisted, acquired, or renamed companies have no price data and are left out.
- **One time period.** The trades come from a single market regime.

This is a class project and not investment advice.

## Data sources

- Insider purchases: [OpenInsider](http://openinsider.com) (public SEC Form 4 filings)
- Prices: Yahoo Finance via the `yfinance` package
