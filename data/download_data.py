"""Download the raw data into data/raw/.

    python data/download_data.py            # only files that are missing
    python data/download_data.py --refresh  # re-download everything (latest data)

Sources:
  HOUSEPRICES.csv  Zillow Home Value Index, all cities, mid-tier, smoothed & seasonally adjusted
  <ID>.csv         FRED series (https://fred.stlouisfed.org/series/<ID>)
"""
import os
import sys
import time
import urllib.request

RAW_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'raw')

ZILLOW_URL = ('https://files.zillowstatic.com/research/public_csvs/zhvi/'
              'City_zhvi_uc_sfrcondo_tier_0.33_0.67_sm_sa_month.csv')
FRED_IDS = ['MEHOINUSA672N', 'POPTHM', 'CPIAUCSL', 'UNRATE', 'MORTGAGE30US']
FRED_URL = 'https://fred.stlouisfed.org/graph/fredgraph.csv?id={}&cosd=1995-01-01'


def download(url, path, attempts=4):
    for i in range(1, attempts + 1):
        try:
            tmp = path + '.part'
            with urllib.request.urlopen(url, timeout=300) as r, open(tmp, 'wb') as f:
                while chunk := r.read(1 << 20):
                    f.write(chunk)
            os.replace(tmp, path)
            return
        except OSError as e:   # FRED sometimes resets connections; retry
            print(f'  attempt {i} failed: {e}')
            if i == attempts:
                raise
            time.sleep(5 * i)


def main():
    refresh = '--refresh' in sys.argv
    os.makedirs(RAW_DIR, exist_ok=True)
    files = {'HOUSEPRICES.csv': ZILLOW_URL, **{f'{i}.csv': FRED_URL.format(i) for i in FRED_IDS}}
    for name, url in files.items():
        path = os.path.join(RAW_DIR, name)
        if os.path.exists(path) and not refresh:
            print(f'{name}: already there')
            continue
        print(f'{name}: downloading...')
        download(url, path)
        print(f'{name}: {os.path.getsize(path) / 1e6:.1f} MB')


if __name__ == '__main__':
    main()
