# Putting the app online (free, about 20 minutes, all in the browser)

You need a free GitHub account and a free Streamlit Community Cloud account (sign in with GitHub).

## 1. Create the GitHub repository
1. Go to github.com and sign in. Click the **+** at the top right → **New repository**.
2. Name: `stock-portfolio-builder`. Choose **Public**. Leave "Add a README" **unticked**. Click **Create repository**.
3. On the empty repository page click the link **uploading an existing file**.
4. Unzip `stocks-app.zip` on your Mac. Open the `stocks-app` folder, select everything **inside** it
   (Cmd+A), and drag it onto the GitHub upload page. Click **Commit changes**.

## 2. Add the two hidden folders (Mac hides folders that start with a dot)
The upload in step 1 skips `.github` and `.streamlit`. Create them by hand on GitHub:

**The daily data refresh**
1. In the repository click **Add file → Create new file**.
2. In the name box type exactly `.github/workflows/refresh-data.yml` (each `/` makes a folder).
3. Paste the text of `refresh-data.yml` (posted with this zip) into the big box. Click **Commit changes**.

**The colours (optional)**
1. **Add file → Create new file**, name `.streamlit/config.toml`.
2. Paste:
   ```toml
   [theme]
   primaryColor = "#257de0"
   backgroundColor = "#ffffff"
   secondaryBackgroundColor = "#f4f6f9"
   textColor = "#191919"

   [server]
   headless = true
   ```
   Click **Commit changes**.

(Tip: in Finder, Cmd+Shift+. shows hidden folders, so you can also drag them in.)

## 3. Download the data the first time
1. Repository **Settings** (top tab) → **Actions** (left) → **General** → scroll to **Workflow permissions**
   → choose **Read and write permissions** → **Save**.
2. Click the **Actions** tab. If asked, click **I understand my workflows, go ahead and enable them**.
3. Click **Refresh stock data** on the left → **Run workflow** (right) → green **Run workflow** button.
4. Wait 5-10 minutes until the run shows a green tick. The `data` folder now holds `prices.parquet`,
   `stocks.csv` and `meta.json`. From now on it refreshes itself every weekday evening.

If the run shows a red cross, click it to see the message, and simply press **Re-run jobs** once; Yahoo
sometimes refuses a burst of requests. (The app also downloads the data by itself if it is missing or older
than 3 days, which takes a few minutes on the first visit.)

## 4. Create the app
1. Go to https://share.streamlit.io → **Create app** → **Deploy a public app from GitHub**.
2. Repository: `<your-user>/stock-portfolio-builder`, Branch: `main`, Main file path: `streamlit_app.py`.
3. App URL: pick a name, e.g. `stock-portfolio-builder` (gives `stock-portfolio-builder.streamlit.app`).
4. **Advanced settings**: Python version **3.11**. Under **Secrets** paste your links (leave out any you don't use):
   ```toml
   BMC_URL = "https://www.buymeacoffee.com/your-name"
   COUNTER_KEY = "stock-portfolio-builder.streamlit.app"
   ```
5. Click **Deploy**. The first start takes 2-3 minutes.

## 5. Your name in the license
Open `LICENSE` on GitHub → pencil icon → replace `YOUR NAME` → **Commit changes**.

Free Community Cloud apps go to sleep after a few days without visitors and wake on the next visit (about 30 s).
