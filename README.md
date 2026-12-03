# Stock portfolio builder

Rank US and Tel Aviv stocks on the criteria you choose, see the top performers, and get a suggested diversified
portfolio. Built from the *Stock Survey & Portfolio Model (v11)* notebook.

**Features**
* About 900 stocks: every NASDAQ and NYSE company worth $10B or more, plus about 30 large Tel Aviv stocks
* Rank by any mix of Sharpe ratio, cumulative gain, annualised return, Sortino ratio, recent momentum,
  return ÷ worst fall, share of positive months, low volatility and small worst fall, each with its own importance
* Look-back windows from 3 months to 3 years, must-pass filters (minimum gain, worst fall, minimum Sharpe)
* Suggested portfolio with diversification limits (max correlation between two stocks, max average
  correlation, max stocks per sector, smallest/largest share), four ways to split the money, $ amounts and shares
* Correlation heatmap, sector split, return-against-swing chart, and which high-ranked stocks were left out and why
* **Check on past data:** the same recipe replayed at earlier dates using only what was known then
* CSV downloads of the ranking and the portfolio

**Data:** prices from Yahoo Finance (adjusted for splits and dividends, converted to US dollars), the US stock
list and company values from the NASDAQ stock screener. A GitHub Action refreshes `data/` every weekday
evening; the app only reads those files, so visitors never wait for downloads.

## Files
| File | Purpose |
|---|---|
| `streamlit_app.py` | the app |
| `stocksdata.py` | stock list, price download, data files |
| `analysis.py` | metrics, ranking, portfolio building, check on past data |
| `charts.py` | Plotly charts |
| `refresh_data.py` | downloads the data into `data/` |
| `.github/workflows/refresh-data.yml` | runs `refresh_data.py` every weekday and saves the result |

## Run locally
```bash
pip install -r requirements.txt
python refresh_data.py      # first time: about 3-6 minutes
streamlit run streamlit_app.py
```

## Support links and visitor counter
Set `BMC_URL`, `PAYPAL_URL` and/or `PATREON_URL` in the app's **Secrets** (see `.streamlit/secrets.toml.example`);
they appear as buttons in the sidebar, under the page header and in the footer.
The visitor counter is a free [hits.sh](https://hits.sh) badge in the sidebar. Set `COUNTER_KEY` to your app's
address so the count is yours; `COUNTER_KEY = "off"` hides it.

## Disclaimer
**Not investment advice.** This is an educational tool that looks only at past prices. Past performance does
not predict future returns, and the "check on past data" uses today's list of stocks (survivorship bias).
Consult a licensed investment advisor before you buy or sell anything.

## License
MIT (code). Price data belongs to its providers and is for personal, non-commercial use.
