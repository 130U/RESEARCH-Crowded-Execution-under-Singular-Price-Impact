"""Price changes of the Archegos stocks quoted in Section 6.3 (run from this directory: python archegos_prices.py).

Prints, for the eight stocks named in the text, the change from the close of 22 March 2021 to the close of
26 March 2021, and the change from 26 March to 26 April 2021 against SPY and KWEB.

Prices: daily closes from Yahoo Finance, unadjusted, one column per ticker and one row per day, in
../data/prices/closes_wide.csv.  The series are not redistributed; ../data/price-sources.csv lists where each one
was read.
"""
import os

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
CANDIDATES = [os.path.join(HERE, "..", "data", "prices", "closes_wide.csv")]
PRICES = next((p for p in CANDIDATES if os.path.exists(p)), None)
if PRICES is None:
    raise SystemExit("The price series are not redistributed. Download them from the pages listed in "
                     "data/price-sources.csv and save them as data/prices/closes_wide.csv.")

df = pd.read_csv(PRICES, parse_dates=["date"]).set_index("date")
stocks = ["VIAC", "DISCA", "BIDU", "TME", "VIPS", "FTCH", "GSX", "IQ"]
base = df.loc["2021-03-22"]
d0, d1 = pd.Timestamp("2021-03-26"), pd.Timestamp("2021-04-26")

fall = (df.loc[d0, stocks] / base[stocks] - 1) * 100
print("change from 22 to 26 March 2021 (%):", fall.round(1).to_dict())
print("range: %.1f%% to %.1f%%" % (fall.max(), fall.min()))
avg = (df[stocks] / base[stocks]).mean(axis=1)
chg = (df.loc[d1] / df.loc[d0] - 1) * 100
print("change from 26 March to 26 April 2021 (%): stocks average", round(chg[stocks].mean(), 2),
      "| SPY", round(chg["SPY"], 2), "| KWEB", round(chg["KWEB"], 2),
      "| average of the normalized prices", round((avg[d1] / avg[d0] - 1) * 100, 2))
