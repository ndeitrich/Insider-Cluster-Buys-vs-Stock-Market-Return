# Do Insider Cluster Buys Beat the Market?
Noah Deitrich

When executives and large shareholders buy their own company’s stock
with their own money, they are betting that the price will go up. U.S.
law requires them to report these trades to the SEC, and the reports are
public within two business days. Some investors watch for **cluster
buys**, where several different insiders buy the same stock in a short
window, on the theory that several informed people agreeing is a
stronger signal than one person buying.

This project tests that theory. Do stocks that insiders buy as a cluster
beat the S&P 500 afterward by more than stocks with only one or two
insider buyers?

## How the project works

The data comes from two places. OpenInsider lists insider purchases, and
I scrape it with `requests` and `BeautifulSoup`. Yahoo Finance supplies
daily stock prices through the `yfinance` package. The steps are:

1.  Set up the folder and packages.
2.  Scrape the insider purchases.
3.  Clean the table.
4.  Measure each stock’s return after the purchase and compare it to the
    market.
5.  Label each purchase as part of a cluster or not.
6.  Compare the two groups.
7.  Chart the result.

A purchase is part of a **cluster** if at least 3 different insiders
bought the same stock in the 30 days up to that purchase. Returns are
measured over 1 month (30 days), 6 months (180 days), and 1 year (365
days) after the trade. **Excess return** is the stock’s return minus the
market’s return over the same dates, so a positive number means the
stock beat the market.

## Step 1: Setup

The first cell moves Python into a folder where it can save files. The
second cell loads the packages.

``` python
import os

project_dir = os.path.expanduser('~/Documents/insider_project')
os.makedirs(project_dir, exist_ok=True)
os.chdir(project_dir)
os.makedirs('cache', exist_ok=True)
```

``` python
import time
import logging

import requests
import pandas as pd
import yfinance as yf
import seaborn as sns
import matplotlib.pyplot as plt
from bs4 import BeautifulSoup
from scipy import stats

logging.getLogger('yfinance').setLevel(logging.CRITICAL)
```

## Step 2: Scrape the purchases

The link below is a saved OpenInsider search. It asks for open-market
purchases, filed between 12/07/2022 and 12/05/2024, with a minimum value
of 25000 and up to 1000 results per page. OpenInsider’s value filter is
in thousands of dollars, so this minimum is about \$25 million, not
\$25,000. The first rows scraped below are all tens of millions of
dollars, which fits that reading. That means this sample is large
purchases only, which matters in the conclusion.

``` python
link = 'http://openinsider.com/screener?s=&o=&pl=&ph=&ll=&lh=&fd=-1&fdr=12%2F07%2F2022+-+12%2F05%2F2024&td=0&tdr=&fdlyl=&fdlyh=&daysago=&xp=1&vl=25000&vh=&ocl=&och=&sic1=-1&sicl=100&sich=9999&grp=0&nfl=&nfh=&nil=&nih=&nol=&noh=&v2l=&v2h=&oc2l=&oc2h=&sortcol=0&cnt=1000'

headers = {
    'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/158.0.0.0 Safari/537.36',
    'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8',
    'Accept-Language': 'en-US,en;q=0.9',
    'Connection': 'keep-alive',
    'Upgrade-Insecure-Requests': '1',
}
```

The results are in an HTML table with the class `tinytable`. The
function below requests one page, finds that table, and reads every row
of cells into a data frame. The header row has no `td` cells, so it is
skipped automatically.

``` python
column_names = ['x', 'filing_date', 'trade_date', 'ticker', 'company', 'insider', 'title', 'trade_type', 'price', 'qty', 'owned', 'owned_change', 'value', 'ret_1d', 'ret_1w', 'ret_1m', 'ret_6m']

def scrape_page(page):
    response = requests.get(link + '&page=' + str(page), headers=headers, timeout=20)
    response.raise_for_status()
    soup = BeautifulSoup(response.text, 'html.parser')
    table = soup.find('table', {'class': 'tinytable'})
    rows = []
    if table is not None:
        for tr in table.find_all('tr'):
            cells = [td.get_text(strip=True) for td in tr.find_all('td')]
            if len(cells) == len(column_names):
                rows.append(cells)
    return pd.DataFrame(rows, columns=column_names)
```

Each page holds up to 1000 rows. The loop keeps asking for the next page
until a page comes back with fewer than 1000 rows, and it waits a few
seconds between requests to be polite to the site.

``` python
pages = []
for page in range(1, 6):
    page_data = scrape_page(page)
    pages.append(page_data)
    time.sleep(3)
    if len(page_data) < 1000:
        break

raw = pd.concat(pages, ignore_index=True)
print(raw.shape)
raw.head()
```

    (195, 17)

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead th {
        text-align: right;
    }
</style>

|  | x | filing_date | trade_date | ticker | company | insider | title | trade_type | price | qty | owned | owned_change | value | ret_1d | ret_1w | ret_1m | ret_6m |
|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|
| 0 |  | 2024-11-15 16:02:39 | 2024-11-13 | GRBK | Green Brick Partners, Inc. | Einhorn David | Dir, 10% | P - Purchase | \$69.16 | +1,017,163 | 9,511,617 | +12% | +\$70,346,993 |  |  |  |  |
| 1 |  | 2024-11-14 17:15:44 | 2024-11-12 | SATS | Echostar Corp | Ergen Charles W | COB, 10% | P - Purchase | \$28.04 | +1,551,355 | 16,042,800 | +11% | +\$43,499,994 |  |  |  |  |
| 2 | M | 2024-11-12 21:15:38 | 2024-11-07 | CPNG | Coupang, Inc. | Greenoaks Capital Partners LLC | See Remarks | P - Purchase | \$24.28 | +2,250,199 | 52,994,063 | +4% | +\$54,632,027 |  |  |  |  |
| 3 | M | 2024-11-08 14:31:56 | 2024-11-06 | NE | Noble Corp Plc | Apmh Invest A/S | 10% | P - Purchase | \$34.67 | +1,330,000 | 30,350,703 | +5% | +\$46,104,795 |  |  |  |  |
| 4 | M | 2024-11-04 06:00:20 | 2024-10-30 | LCID | Lucid Group, Inc. | Public Investment Fund | Dir, 10% | P - Purchase | \$2.59 | +396,188,386 | 2,147,483,647 | +22% | +\$1,026,524,108 |  |  |  |  |

</div>

## Step 3: Clean the table

I keep only the columns I need, keep only purchases, and turn text like
`$54,910` into numbers.

``` python
def to_number(column):
    return pd.to_numeric(column.str.replace('[$,+]', '', regex=True), errors='coerce')

purchases = raw[['trade_date', 'ticker', 'insider', 'trade_type', 'price', 'value']].copy()
purchases = purchases[purchases['trade_type'].str.startswith('P')].copy()
purchases['trade_date'] = pd.to_datetime(purchases['trade_date'])
purchases['price'] = to_number(purchases['price'])
purchases['value'] = to_number(purchases['value'])

print(purchases['trade_date'].min(), purchases['trade_date'].max())
print(purchases.shape)
purchases.head()
```

    2021-12-10 00:00:00 2024-11-13 00:00:00
    (195, 6)

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead th {
        text-align: right;
    }
</style>

|  | trade_date | ticker | insider | trade_type | price | value |
|----|----|----|----|----|----|----|
| 0 | 2024-11-13 | GRBK | Einhorn David | P - Purchase | 69.16 | 70346993 |
| 1 | 2024-11-12 | SATS | Ergen Charles W | P - Purchase | 28.04 | 43499994 |
| 2 | 2024-11-07 | CPNG | Greenoaks Capital Partners LLC | P - Purchase | 24.28 | 54632027 |
| 3 | 2024-11-06 | NE | Apmh Invest A/S | P - Purchase | 34.67 | 46104795 |
| 4 | 2024-10-30 | LCID | Public Investment Fund | P - Purchase | 2.59 | 1026524108 |

</div>

## Step 4: Measure returns compared to the market

`get_prices` downloads a stock’s daily closing prices from Yahoo Finance
and saves them in the `cache` folder, so each stock is only downloaded
once. If Yahoo has no data for a ticker, the function returns an empty
result. `forward_return` finds the price on the trade date and the price
some number of days later, and returns the percent change. If the price
data is missing, the answer is left blank.

``` python
def get_prices(ticker, start, end):
    path = 'cache/prices_' + ticker + '.csv'
    if os.path.exists(path):
        return pd.read_csv(path, index_col=0, parse_dates=True)['Close']
    time.sleep(1)
    try:
        data = yf.download(ticker, start=start, end=end, progress=False, auto_adjust=True)
    except Exception:
        return pd.Series(dtype=float, index=pd.DatetimeIndex([]))
    if data.empty:
        return pd.Series(dtype=float, index=pd.DatetimeIndex([]))
    close = data['Close']
    if isinstance(close, pd.DataFrame):
        close = close.iloc[:, 0]
    close.rename('Close').to_csv(path)
    return close

def forward_return(prices, trade_date, days):
    start_prices = prices[prices.index >= trade_date]
    end_prices = prices[prices.index >= trade_date + pd.Timedelta(days=days)]
    if len(start_prices) == 0 or len(end_prices) == 0:
        return float('nan')
    return (end_prices.iloc[0] / start_prices.iloc[0] - 1) * 100
```

First I download the prices for every ticker in the table. They are
stored in a dictionary, where each ticker is the key and its table of
prices is the value. The first run takes a while because it downloads
each ticker. After that it reads the saved files.

``` python
start = purchases['trade_date'].min() - pd.Timedelta(days=5)
end = pd.Timestamp.today() + pd.Timedelta(days=1)

price_data = {}
for ticker in purchases['ticker'].unique():
    price_data[ticker] = get_prices(ticker, start, end)
```

Next are two small functions. `stock_returns` goes through the purchases
one row at a time and calculates the stock’s return over a number of
days. `market_returns` does the same thing for a market fund, using the
same trade dates.

``` python
def stock_returns(days):
    results = []
    for i in range(len(purchases)):
        ticker = purchases['ticker'].iloc[i]
        trade_date = purchases['trade_date'].iloc[i]
        results.append(forward_return(price_data[ticker], trade_date, days))
    return results

def market_returns(prices, days):
    results = []
    for trade_date in purchases['trade_date']:
        results.append(forward_return(prices, trade_date, days))
    return results
```

Now I add each stock’s own return for the three time horizons: 1 month
is 30 days, 6 months is 180 days, and 1 year is 365 days.

``` python
purchases['ret_1m'] = stock_returns(30)
purchases['ret_6m'] = stock_returns(180)
purchases['ret_1y'] = stock_returns(365)
```

The market’s return is calculated the same way, and then subtracted to
get the excess return. The main benchmark is SPY, a fund that tracks the
S&P 500. I also use IWM, a fund that tracks the Russell 2000 index of
smaller companies, because many insider purchases are in smaller
companies and the S&P 500 can be an unfair comparison for them.

``` python
spy = get_prices('SPY', start, end)
iwm = get_prices('IWM', start, end)

purchases['excess_spy_1m'] = purchases['ret_1m'] - market_returns(spy, 30)
purchases['excess_spy_6m'] = purchases['ret_6m'] - market_returns(spy, 180)
purchases['excess_spy_1y'] = purchases['ret_1y'] - market_returns(spy, 365)

purchases['excess_iwm_1m'] = purchases['ret_1m'] - market_returns(iwm, 30)
purchases['excess_iwm_6m'] = purchases['ret_6m'] - market_returns(iwm, 180)
purchases['excess_iwm_1y'] = purchases['ret_1y'] - market_returns(iwm, 365)

purchases.to_csv('purchases_with_returns.csv', index=False)
```

Not every purchase has price data. Some tickers have been delisted,
acquired, or renamed, and Yahoo no longer has their prices. Those
purchases are left out of the comparison.

``` python
has_prices = purchases['ret_1m'].notna()
print(has_prices.sum(), 'of', len(purchases), 'purchases have price data')
print(purchases.loc[~has_prices, 'ticker'].nunique(), 'tickers had no price data')
```

    141 of 195 purchases have price data
    25 tickers had no price data

## Step 5: Label cluster purchases

The function `count_insiders` takes a ticker and a trade date. It finds
all purchases of that ticker, keeps the ones in the 30 days up to and
including that date, and counts how many different insiders are in that
group. Only looking backward means each purchase is labeled using
information that was available at the time.

``` python
def count_insiders(ticker, trade_date):
    same_stock = purchases[purchases['ticker'] == ticker]
    after_start = same_stock['trade_date'] >= trade_date - pd.Timedelta(days=30)
    before_end = same_stock['trade_date'] <= trade_date
    recent = same_stock[after_start & before_end]
    return recent['insider'].nunique()
```

The loop runs that function for every purchase and saves the counts.
Three or more insiders means a cluster. Everything else gets the other
label.

``` python
insider_counts = []
for i in range(len(purchases)):
    ticker = purchases['ticker'].iloc[i]
    trade_date = purchases['trade_date'].iloc[i]
    insider_counts.append(count_insiders(ticker, trade_date))

purchases['insiders_30d'] = insider_counts
purchases['group'] = 'Fewer than 3 insiders'
purchases.loc[purchases['insiders_30d'] >= 3, 'group'] = 'Cluster (3+ insiders)'
purchases['group'].value_counts()
```

    group
    Fewer than 3 insiders    181
    Cluster (3+ insiders)     14
    Name: count, dtype: int64

## Step 6: Compare the two groups

First, how big is each group? The three tables below show the number of
purchases, the number of different companies, and the number of
purchases that have price data.

``` python
print(purchases['group'].value_counts())
print(purchases.groupby('group')['ticker'].nunique())
print(purchases.groupby('group')['ret_1m'].count())
```

    group
    Fewer than 3 insiders    181
    Cluster (3+ insiders)     14
    Name: count, dtype: int64
    group
    Cluster (3+ insiders)      4
    Fewer than 3 insiders    103
    Name: ticker, dtype: int64
    group
    Cluster (3+ insiders)     11
    Fewer than 3 insiders    130
    Name: ret_1m, dtype: int64

Next, the average return of each group before adjusting for the market.

``` python
purchases.groupby('group')[['ret_1m', 'ret_6m', 'ret_1y']].mean().round(2)
```

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead th {
        text-align: right;
    }
</style>

|                       | ret_1m | ret_6m | ret_1y |
|-----------------------|--------|--------|--------|
| group                 |        |        |        |
| Cluster (3+ insiders) | -6.78  | 0.07   | -12.52 |
| Fewer than 3 insiders | 1.69   | 2.90   | 9.41   |

</div>

Now the main result, excess return against the S&P 500. The table shows
the average (mean), the middle value (median), and the number of
purchases (count). The median matters because a few extreme stocks can
pull the mean far from a typical purchase.

``` python
spy_columns = ['excess_spy_1m', 'excess_spy_6m', 'excess_spy_1y']
purchases.groupby('group')[spy_columns].agg(['mean', 'median', 'count']).round(2)
```

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead tr th {
        text-align: left;
    }
&#10;    .dataframe thead tr:last-of-type th {
        text-align: right;
    }
</style>

<table class="dataframe" data-quarto-postprocess="true" data-border="1">
<thead>
<tr>
<th data-quarto-table-cell-role="th"></th>
<th colspan="3" data-quarto-table-cell-role="th"
data-halign="left">excess_spy_1m</th>
<th colspan="3" data-quarto-table-cell-role="th"
data-halign="left">excess_spy_6m</th>
<th colspan="3" data-quarto-table-cell-role="th"
data-halign="left">excess_spy_1y</th>
</tr>
<tr>
<th data-quarto-table-cell-role="th"></th>
<th data-quarto-table-cell-role="th">mean</th>
<th data-quarto-table-cell-role="th">median</th>
<th data-quarto-table-cell-role="th">count</th>
<th data-quarto-table-cell-role="th">mean</th>
<th data-quarto-table-cell-role="th">median</th>
<th data-quarto-table-cell-role="th">count</th>
<th data-quarto-table-cell-role="th">mean</th>
<th data-quarto-table-cell-role="th">median</th>
<th data-quarto-table-cell-role="th">count</th>
</tr>
<tr>
<th data-quarto-table-cell-role="th">group</th>
<th data-quarto-table-cell-role="th"></th>
<th data-quarto-table-cell-role="th"></th>
<th data-quarto-table-cell-role="th"></th>
<th data-quarto-table-cell-role="th"></th>
<th data-quarto-table-cell-role="th"></th>
<th data-quarto-table-cell-role="th"></th>
<th data-quarto-table-cell-role="th"></th>
<th data-quarto-table-cell-role="th"></th>
<th data-quarto-table-cell-role="th"></th>
</tr>
</thead>
<tbody>
<tr>
<td data-quarto-table-cell-role="th">Cluster (3+ insiders)</td>
<td>-5.86</td>
<td>-2.92</td>
<td>11</td>
<td>-11.84</td>
<td>1.52</td>
<td>11</td>
<td>-29.99</td>
<td>-26.21</td>
<td>11</td>
</tr>
<tr>
<td data-quarto-table-cell-role="th">Fewer than 3 insiders</td>
<td>-0.56</td>
<td>-1.14</td>
<td>130</td>
<td>-6.25</td>
<td>-8.72</td>
<td>130</td>
<td>-12.66</td>
<td>-22.28</td>
<td>130</td>
</tr>
</tbody>
</table>

</div>

A t-test checks whether the gap between the groups could just be chance.
A p-value below 0.05 is the usual cutoff for saying a gap is unlikely to
be chance.

``` python
for col in spy_columns:
    cluster = purchases.loc[purchases['group'] == 'Cluster (3+ insiders)', col].dropna()
    other = purchases.loc[purchases['group'] == 'Fewer than 3 insiders', col].dropna()
    t_stat, p_value = stats.ttest_ind(cluster, other, equal_var=False)
    print(col, '| cluster mean:', round(cluster.mean(), 2), '| other mean:', round(other.mean(), 2), '| p-value:', round(p_value, 3))
```

    excess_spy_1m | cluster mean: -5.86 | other mean: -0.56 | p-value: 0.034
    excess_spy_6m | cluster mean: -11.84 | other mean: -6.25 | p-value: 0.573
    excess_spy_1y | cluster mean: -29.99 | other mean: -12.66 | p-value: 0.352

As a check, the same excess returns measured against the small-company
benchmark (IWM).

``` python
purchases.groupby('group')[['excess_iwm_1m', 'excess_iwm_6m', 'excess_iwm_1y']].mean().round(2)
```

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead th {
        text-align: right;
    }
</style>

|                       | excess_iwm_1m | excess_iwm_6m | excess_iwm_1y |
|-----------------------|---------------|---------------|---------------|
| group                 |               |               |               |
| Cluster (3+ insiders) | -8.36         | -9.60         | -22.25        |
| Fewer than 3 insiders | 0.30          | -1.05         | -3.09         |

</div>

## Step 7: Chart

There is one chart for each time horizon. Each box shows the middle half
of the excess returns for a group, and the line inside the box is the
median. The gray line at zero means the stock did the same as the
market.

``` python
chart_titles = {'excess_spy_1m': '1 Month', 'excess_spy_6m': '6 Months', 'excess_spy_1y': '1 Year'}

for col in spy_columns:
    sns.boxplot(data=purchases, x='group', y=col, showfliers=False)
    plt.title('Excess Return vs. S&P 500, ' + chart_titles[col] + ' After Purchase')
    plt.xlabel('')
    plt.ylabel('Excess Return (%)')
    plt.axhline(0, color='gray', linewidth=1)
    plt.show()
```

![](insider_buys_project_files/figure-commonmark/cell-21-output-1.png)

![](insider_buys_project_files/figure-commonmark/cell-21-output-2.png)

![](insider_buys_project_files/figure-commonmark/cell-21-output-3.png)

## Conclusion

**Answer.** In this sample, no. Stocks bought by clusters of insiders
did not beat the market, and on average they did worse than stocks with
fewer insider buyers. The sample is too small to say that cluster buying
never works, though.

**What the numbers show.** Average excess return against the S&P 500, in
percentage points:

|                       | 1 month | 6 months | 1 year |
|-----------------------|---------|----------|--------|
| Cluster buys          | -5.9    | -11.8    | -30.0  |
| Fewer than 3 insiders | -0.6    | -6.3     | -12.7  |
| p-value for the gap   | 0.034   | 0.573    | 0.352  |

Both groups trailed the S&P 500 on average at every time horizon, and
the cluster group trailed by more. Only the 1 month gap is below the
0.05 cutoff. The 6 month and 1 year gaps could easily be chance. The
medians add a wrinkle: at 6 months the typical cluster purchase actually
did better than the others (median +1.5 vs. -8.7), even though its
average was worse. When the mean and the median disagree like this, a
few very bad stocks are pulling the average down.

The small-company benchmark changes the picture for the other group.
Against IWM, purchases by fewer than 3 insiders were close to even
(+0.3, -1.1, and -3.1 points), so most of their lag behind the S&P 500
reflects smaller companies trailing larger ones, not poor insider
timing. The cluster group still trailed IWM by 8.4, 9.6, and 22.3
points, so its lag is not explained by company size.

**Why I would be careful with these results.**

- **The sample is small.** The search returned 195 purchases, and 141
  had price data. Only 14 purchases were cluster buys, 11 with price
  data, and they come from just 4 companies. One bad stock can move an
  average, and the t-test treats every purchase as independent even
  though several come from the same company, so the 1 month p-value is
  probably too optimistic.
- **These are very large purchases.** The value filter appears to have
  been \$25 million, not \$25,000, so the sample is dominated by big
  shareholders and funds rather than ordinary executives. The results
  may not apply to typical insider buying.
- **Survivorship bias.** 54 purchases had no price data, mostly
  delisted, acquired, or renamed companies. Dropping them can bias the
  results in either direction, depending on whether those stocks failed
  or were bought out at a premium.
- **Some purchases may not be ordinary market buys.** Several of the
  worst 1 month returns have round purchase prices like \$10, \$18, and
  \$30, which looks more like an offering or private placement than a
  trade on the open market. I did not verify this.
- **One time period.** The trades run from December 2021 to November
  2024, a single market regime.

**What I would do next.** Lower the minimum value in the search link
(for example to \$100,000, which is `vl=100` in OpenInsider’s units) to
get thousands of purchases instead of 195. Remove offering and placement
purchases, count each company once per cluster so no company is counted
many times, and use more than one benchmark. With a larger and cleaner
sample, the cluster result would be much more reliable either way.
