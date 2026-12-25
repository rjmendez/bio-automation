"""Pull the GNSS rover's track and stop positions from the pool into the data dir, one pair of files per UTC day.

    <BIO_DATA>/rover_track/<device>/YYYY-MM-DD.q.csv       every recorded point: utc, lat_deg, lon_deg, grade, accuracy, ...
    <BIO_DATA>/rover_track/<device>/YYYY-MM-DD.stops.csv   averaged position of each stop: start_utc, end_utc, lat_deg, lon_deg, ...
    <BIO_DATA>/rover_track/<device>/index.json             rows per day, time of the last fetch

Both files keep the pool's own columns (damanode pool: src/quality.ts QCSV_HEADER, src/stops.ts STOPS_HEADER). A stop
belongs to the day it starts on. A row without a time (an outage or overrun marker) stays with the timed row before it.
A day already on disk is replaced only by a version with at least as many rows, so days outlive the pool's own
retention. Read-only on the pool. The files are private location history: they stay in the data dir, and this stage
prints counts and days, never positions. Nothing reads these files yet: geotagging from them is a later stage.

BIO_ROVER_URL, BIO_ROVER_DEV and BIO_ROVER_TOKEN_FILE override the defaults; the token file is read here and never
printed. Stdlib only.
"""
import csv
import io
import json
import os
import sys
import urllib.request
from datetime import datetime, timezone

URL = os.environ.get('BIO_ROVER_URL', 'https://rtkpool.floppydicks.net')
DEV = os.environ.get('BIO_ROVER_DEV', 'geopulse-rover')
TOKEN_FILE = os.environ.get('BIO_ROVER_TOKEN_FILE', os.path.join(os.path.expanduser('~'), '.config', 'damanode', 'pool', 'operator_token'))
DATA = os.environ.get('BIO_DATA', r'F:\bio-automation-data')

KINDS = {  # file suffix -> (query string, time column, columns a reader may rely on)
    'q': ('format=qcsv', 'utc', ('utc', 'lat_deg', 'lon_deg', 'grade', 'epe_h_m', 'still', 'thinned', 'gap')),
    'stops': ('kind=stops&format=csv', 'start_utc', ('start_utc', 'end_utc', 'lat_deg', 'lon_deg', 'spread_m', 'grade')),
}


class RoverTrackError(Exception):
    pass


def split_days(text, time_col, required):
    """-> (header line, {YYYY-MM-DD: [csv lines]}, rows dropped for having no time before the first timed row)."""
    lines = text.splitlines()
    if not lines:
        raise RoverTrackError('EMPTY export: no header line')
    header = next(csv.reader([lines[0]]))
    missing = [c for c in required if c not in header]
    if missing:
        raise RoverTrackError('HEADER changed: missing column(s) ' + ', '.join(missing))
    col = header.index(time_col)
    days, day, dropped = {}, None, 0
    for line in lines[1:]:
        if not line.strip():
            continue
        cells = next(csv.reader([line]))
        stamp = cells[col] if col < len(cells) else ''
        if stamp:
            # the pool writes UTC with a Z; the date part is the UTC day
            datetime.fromisoformat(stamp.replace('Z', '+00:00'))
            day = stamp[:10]
        if day is None:
            dropped += 1
            continue
        days.setdefault(day, []).append(line)
    return lines[0], days, dropped


def rows_on_disk(path):
    try:
        with open(path, encoding='utf-8', newline='') as fh:
            return max(0, sum(1 for _ in fh) - 1)
    except FileNotFoundError:
        return None


def store(folder, suffix, header, days):
    """Write each day's file unless the one on disk has more rows. -> {'written': [days], 'kept': [days]}."""
    os.makedirs(folder, exist_ok=True)
    out = {'written': [], 'kept': []}
    for day in sorted(days):
        path = os.path.join(folder, f'{day}.{suffix}.csv')
        have = rows_on_disk(path)
        if have is not None and have > len(days[day]):
            out['kept'].append(day)
            continue
        tmp = path + '.tmp'
        with open(tmp, 'w', encoding='utf-8', newline='') as fh:
            fh.write(header + '\n' + '\n'.join(days[day]) + '\n')
        os.replace(tmp, path)
        out['written'].append(day)
    return out


def index(folder):
    """{'YYYY-MM-DD': {'points': n, 'stops': n}} for what is on disk."""
    days = {}
    for name in sorted(os.listdir(folder)):
        for suffix, key in (('q', 'points'), ('stops', 'stops')):
            if name.endswith(f'.{suffix}.csv'):
                days.setdefault(name[:10], {'points': 0, 'stops': 0})[key] = rows_on_disk(os.path.join(folder, name))
    return days


def fetch(url, dev, token, query, timeout=280):
    req = urllib.request.Request(f'{url.rstrip("/")}/v1/track/{dev}?{query}',
                                 headers={'Authorization': 'Bearer ' + token, 'User-Agent': 'bio-automation/0.1 (rover track; read-only)'})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode('utf-8')


def run(data=DATA, dev=DEV, url=URL, token_file=TOKEN_FILE, get=fetch, now=None):
    with open(token_file, encoding='utf-8') as fh:
        token = fh.read().strip()
    folder = os.path.join(data, 'rover_track', dev)
    report = {}
    for suffix, (query, time_col, required) in KINDS.items():
        header, days, dropped = split_days(get(url, dev, token, query), time_col, required)
        report[suffix] = {**store(folder, suffix, header, days), 'dropped': dropped}
    summary = {'device': dev, 'fetched_utc': (now or datetime.now(timezone.utc)).strftime('%Y-%m-%dT%H:%M:%SZ'),
               'day_is': 'UTC', 'days': index(folder)}
    tmp = os.path.join(folder, 'index.json.tmp')
    with open(tmp, 'w', encoding='utf-8') as fh:
        json.dump(summary, fh, indent=1)
    os.replace(tmp, os.path.join(folder, 'index.json'))
    return report, summary


def main():
    try:
        report, summary = run()
    except RoverTrackError as e:
        sys.exit(f'rover_track: {e}')
    days = summary['days']
    print(f"rover_track: {summary['device']}: {len(days)} day(s) on disk" + (f", {min(days)} to {max(days)}" if days else ''))
    for suffix, r in report.items():
        print(f"  {suffix}: wrote {len(r['written'])} day(s), kept {len(r['kept'])} fuller on disk, dropped {r['dropped']} untimed row(s)")


if __name__ == '__main__':
    main()
