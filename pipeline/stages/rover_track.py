"""Pull the GNSS rover's track and stop positions from the pool into the data dir, one pair of files per UTC day.

    <BIO_DATA>/rover_track/<device>/YYYY-MM-DD.q.csv       every recorded point: utc, lat_deg, lon_deg, grade, accuracy, ...
    <BIO_DATA>/rover_track/<device>/YYYY-MM-DD.stops.csv   averaged position of each stop: start_utc, end_utc, lat_deg, lon_deg, ...
    <BIO_DATA>/rover_track/<device>/untimed.q.csv          points the rover recorded before it knew the time (latest export only)
    <BIO_DATA>/rover_track/<device>/index.json             rows per day, time of the last fetch

Both files keep the pool's own columns (damanode pool: src/quality.ts QCSV_HEADER, src/stops.ts STOPS_HEADER). A stop
belongs to the day it starts on. Outage and overrun rows carry a time and the grade `gap`, and are filed like points.

A day's points on disk are replaced only by an export with at least as many rows for that day, so days outlive the
pool's own retention. Stops are derived from the points and a fuller export can hold FEWER, longer stops, so a day's
stops are rewritten exactly when its points were (and removed if that export has none for the day).

Known gap: a stop that crosses midnight and later merges into the day before can drop out of the stops files when
that earlier day is kept; the points files still hold it.

Both exports are fetched and checked before anything is written. Read-only on the pool. The files are private location
history: they stay in the data dir, and this stage prints counts and days, never positions. Nothing reads these files
yet: geotagging from them is a later stage.

BIO_ROVER_URL, BIO_ROVER_DEV and BIO_ROVER_TOKEN_FILE override the defaults; the token file is read here and never
printed. Stdlib only.
"""
import csv
import http.client
import json
import os
import sys
import urllib.error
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


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):   # the Authorization header must not follow a redirect
        return None


def split_days(text, time_col, required):
    """-> (header line, {YYYY-MM-DD: [csv lines]}, [csv lines without a time])."""
    lines = text.splitlines()
    if not lines:
        raise RoverTrackError('EMPTY export: no header line')
    header = next(csv.reader([lines[0]]))
    missing = [c for c in required if c not in header]
    if missing:
        raise RoverTrackError('HEADER changed: missing column(s) ' + ', '.join(missing))
    col = header.index(time_col)
    days, untimed = {}, []
    for line in lines[1:]:
        if not line.strip():
            continue
        cells = next(csv.reader([line]))
        stamp = cells[col] if col < len(cells) else ''
        if not stamp:
            untimed.append(line)
            continue
        datetime.fromisoformat(stamp.replace('Z', '+00:00'))   # the pool writes UTC with a Z: the date part is the UTC day
        days.setdefault(stamp[:10], []).append(line)
    return lines[0], days, untimed


def rows_on_disk(path):
    try:
        with open(path, encoding='utf-8', newline='') as fh:
            return max(0, sum(1 for _ in fh) - 1)
    except FileNotFoundError:
        return None


def write_csv(path, header, rows):
    tmp = path + '.tmp'
    with open(tmp, 'w', encoding='utf-8', newline='') as fh:
        fh.write(header + '\n' + '\n'.join(rows) + '\n')
    os.replace(tmp, path)


def store(folder, q, stops):
    """q, stops: (header, days, untimed) from split_days. -> {'written': [days], 'kept': [days]}."""
    os.makedirs(folder, exist_ok=True)
    (q_header, q_days, q_untimed), (s_header, s_days, _) = q, stops
    out = {'written': [], 'kept': []}
    for day in sorted(set(q_days) | set(s_days)):
        q_path, s_path = (os.path.join(folder, f'{day}.{suffix}.csv') for suffix in ('q', 'stops'))
        have = rows_on_disk(q_path)
        if have is not None and have > len(q_days.get(day, [])):
            out['kept'].append(day)
            continue
        if day in q_days:
            write_csv(q_path, q_header, q_days[day])
        if day in s_days:
            write_csv(s_path, s_header, s_days[day])
        elif os.path.exists(s_path):
            os.remove(s_path)
        out['written'].append(day)
    write_csv(os.path.join(folder, 'untimed.q.csv'), q_header, q_untimed)
    return out


def index(folder):
    """{'YYYY-MM-DD': {'points': n, 'stops': n}} for what is on disk."""
    days = {}
    for name in sorted(os.listdir(folder)):
        for suffix, key in (('q', 'points'), ('stops', 'stops')):
            if name.endswith(f'.{suffix}.csv') and name[:2] == '20':
                days.setdefault(name[:10], {'points': 0, 'stops': 0})[key] = rows_on_disk(os.path.join(folder, name))
    return days


def fetch(url, dev, token, query, timeout=280, opener=None):
    req = urllib.request.Request(f'{url.rstrip("/")}/v1/track/{dev}?{query}',
                                 headers={'Authorization': 'Bearer ' + token, 'User-Agent': 'bio-automation/0.1 (rover track; read-only)'})
    with (opener or urllib.request.build_opener(_NoRedirect)).open(req, timeout=timeout) as resp:
        return resp.read().decode('utf-8')


def read_token(token_file):
    try:
        with open(token_file, encoding='utf-8') as fh:
            token = fh.read().strip()
    except (OSError, UnicodeError) as e:
        raise RoverTrackError(f'TOKEN file not readable ({type(e).__name__})') from None
    if not token or len(token.split()) != 1 or not token.isascii():
        raise RoverTrackError('TOKEN file must hold one token with no spaces or line breaks')
    return token


def run(data=DATA, dev=DEV, url=URL, token_file=TOKEN_FILE, get=fetch, now=None):
    token = read_token(token_file)
    folder = os.path.join(data, 'rover_track', dev)
    try:
        parts = {suffix: split_days(get(url, dev, token, query), time_col, required)
                 for suffix, (query, time_col, required) in KINDS.items()}
    except urllib.error.HTTPError as e:
        raise RoverTrackError(f'POOL answered HTTP {e.code}') from None
    except (OSError, http.client.HTTPException) as e:
        raise RoverTrackError(f'POOL not reachable ({type(e).__name__})') from None
    except ValueError as e:                                   # a reply that is not the UTF-8 csv the pool writes; cells are not echoed
        raise RoverTrackError(f'EXPORT not readable ({type(e).__name__})') from None
    report = {**store(folder, parts['q'], parts['stops']), 'untimed': len(parts['q'][2])}
    summary = {'device': dev, 'fetched_utc': (now or datetime.now(timezone.utc)).strftime('%Y-%m-%dT%H:%M:%SZ'),
               'day_is': 'UTC', 'untimed_points': report['untimed'], 'days': index(folder)}
    tmp = os.path.join(folder, 'index.json.tmp')
    with open(tmp, 'w', encoding='utf-8') as fh:
        json.dump(summary, fh, indent=1)
    os.replace(tmp, os.path.join(folder, 'index.json'))
    return report, summary


def main(**kw):
    try:
        report, summary = run(**kw)
    except RoverTrackError as e:
        sys.exit(f'rover_track: {e}')
    days = summary['days']
    print(f"rover_track: {summary['device']}: wrote {len(report['written'])} day(s), kept {len(report['kept'])} fuller on disk, "
          f"{report['untimed']} untimed point(s); {len(days)} day(s) on disk" + (f", {min(days)} to {max(days)}" if days else ''))


if __name__ == '__main__':
    main()
