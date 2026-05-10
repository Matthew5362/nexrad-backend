"""
NEXRAD Radar Backend
Fetches Level 2 from AWS S3, renders with Py-ART, serves PNG images.
"""
import io, os, time, json, threading, logging, re
from datetime import datetime, timezone, timedelta
import numpy as np
import pyart
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from flask import Flask, jsonify, request, Response
from flask_cors import CORS
import boto3
from botocore import UNSIGNED
from botocore.config import Config

app = Flask(__name__)
CORS(app)
logging.basicConfig(level=logging.INFO)
log = logging.getLogger(__name__)

CACHE = {}
CACHE_TTL = 300
LOCK = threading.Lock()

# S3 client - anonymous access to public NOAA bucket
S3 = boto3.client(
    's3',
    config=Config(signature_version=UNSIGNED),
    region_name='us-east-1'
)
BUCKET = 'noaa-nexrad-level2'

PRODUCTS = {
    'reflectivity':               {'field':'reflectivity',               'label':'Reflectivity (dBZ)',      'vmin':-20, 'vmax':75,   'cmap':'NWSRef'},
    'velocity':                   {'field':'velocity',                   'label':'Velocity (kt)',            'vmin':-50, 'vmax':50,   'cmap':'NWSVel'},
    'spectrum_width':             {'field':'spectrum_width',             'label':'Spectrum Width (kt)',      'vmin':0,   'vmax':10,   'cmap':'NWS_SPW'},
    'cross_correlation_ratio':    {'field':'cross_correlation_ratio',    'label':'Corr Coefficient',        'vmin':0.2, 'vmax':1.05, 'cmap':'NWS_CC'},
    'differential_reflectivity':  {'field':'differential_reflectivity',  'label':'Diff Reflectivity (dB)',  'vmin':-4,  'vmax':8,    'cmap':'RefDiff'},
    'differential_phase':         {'field':'differential_phase',         'label':'Differential Phase (°)',  'vmin':0,   'vmax':180,  'cmap':'Wild25'},
    'specific_differential_phase':{'field':'specific_differential_phase','label':'Spec Diff Phase (°/km)', 'vmin':-1,  'vmax':6,    'cmap':'Wild25'},
}

SITES = [
    {'id':'KAMX','name':'Miami FL','lat':25.611,'lon':-80.413},
    {'id':'KAPX','name':'Gaylord MI','lat':44.907,'lon':-84.720},
    {'id':'KARX','name':'La Crosse WI','lat':43.823,'lon':-91.191},
    {'id':'KATX','name':'Seattle WA','lat':48.195,'lon':-122.496},
    {'id':'KBMX','name':'Birmingham AL','lat':33.172,'lon':-86.770},
    {'id':'KBOX','name':'Boston MA','lat':41.956,'lon':-71.137},
    {'id':'KBUF','name':'Buffalo NY','lat':42.949,'lon':-78.737},
    {'id':'KCLE','name':'Cleveland OH','lat':41.413,'lon':-81.860},
    {'id':'KDMX','name':'Des Moines IA','lat':41.731,'lon':-93.723},
    {'id':'KDTX','name':'Detroit MI','lat':42.700,'lon':-83.472},
    {'id':'KEAX','name':'Kansas City MO','lat':38.810,'lon':-94.264},
    {'id':'KFFC','name':'Atlanta GA','lat':33.364,'lon':-84.566},
    {'id':'KFTG','name':'Denver CO','lat':39.787,'lon':-104.546},
    {'id':'KFWS','name':'Dallas TX','lat':32.573,'lon':-97.303},
    {'id':'KGRB','name':'Green Bay WI','lat':44.499,'lon':-88.111},
    {'id':'KGRR','name':'Grand Rapids MI','lat':42.894,'lon':-85.545},
    {'id':'KHGX','name':'Houston TX','lat':29.472,'lon':-95.079},
    {'id':'KICT','name':'Wichita KS','lat':37.655,'lon':-97.443},
    {'id':'KILN','name':'Cincinnati OH','lat':39.420,'lon':-83.822},
    {'id':'KILX','name':'Lincoln IL','lat':40.150,'lon':-89.337},
    {'id':'KIND','name':'Indianapolis IN','lat':39.708,'lon':-86.280},
    {'id':'KINX','name':'Tulsa OK','lat':36.175,'lon':-95.565},
    {'id':'KIWA','name':'Phoenix AZ','lat':33.289,'lon':-111.670},
    {'id':'KJAX','name':'Jacksonville FL','lat':30.485,'lon':-81.702},
    {'id':'KLOT','name':'Chicago IL','lat':41.604,'lon':-88.085},
    {'id':'KLSX','name':'St Louis MO','lat':38.699,'lon':-90.683},
    {'id':'KLVX','name':'Louisville KY','lat':37.975,'lon':-85.944},
    {'id':'KLWX','name':'Baltimore DC','lat':38.976,'lon':-77.478},
    {'id':'KMKX','name':'Milwaukee WI','lat':42.968,'lon':-88.551},
    {'id':'KMLB','name':'Melbourne FL','lat':28.113,'lon':-80.654},
    {'id':'KMPX','name':'Minneapolis MN','lat':44.849,'lon':-93.565},
    {'id':'KMTX','name':'Salt Lake City UT','lat':41.263,'lon':-112.448},
    {'id':'KMUX','name':'San Francisco CA','lat':37.155,'lon':-121.898},
    {'id':'KNKX','name':'San Diego CA','lat':32.919,'lon':-117.042},
    {'id':'KNQA','name':'Memphis TN','lat':35.345,'lon':-89.873},
    {'id':'KOAX','name':'Omaha NE','lat':41.320,'lon':-96.366},
    {'id':'KOHX','name':'Nashville TN','lat':36.247,'lon':-86.563},
    {'id':'KOKX','name':'New York NY','lat':40.866,'lon':-72.864},
    {'id':'KOTX','name':'Spokane WA','lat':47.681,'lon':-117.627},
    {'id':'KPAH','name':'Paducah KY','lat':37.068,'lon':-88.772},
    {'id':'KPBZ','name':'Pittsburgh PA','lat':40.532,'lon':-80.218},
    {'id':'KRAX','name':'Raleigh NC','lat':35.666,'lon':-78.490},
    {'id':'KRLX','name':'Charleston WV','lat':38.311,'lon':-81.723},
    {'id':'KRTX','name':'Portland OR','lat':45.715,'lon':-122.965},
    {'id':'KSGF','name':'Springfield MO','lat':37.235,'lon':-93.401},
    {'id':'KTBW','name':'Tampa FL','lat':27.705,'lon':-82.402},
    {'id':'KTLX','name':'Oklahoma City OK','lat':35.333,'lon':-97.278},
    {'id':'KUDX','name':'Rapid City SD','lat':44.125,'lon':-102.830},
    {'id':'KVTX','name':'Los Angeles CA','lat':34.412,'lon':-119.180},
    {'id':'KVWX','name':'Evansville IN','lat':38.260,'lon':-87.724},
]


def get_latest_key(site):
    """Find the most recent Level 2 file for a site using boto3 anonymous access."""
    now = datetime.now(timezone.utc)
    for delta in range(3):
        d = now - timedelta(days=delta)
        prefix = f"{d.strftime('%Y/%m/%d')}/{site}/"
        try:
            resp = S3.list_objects_v2(Bucket=BUCKET, Prefix=prefix, MaxKeys=200)
            objs = resp.get('Contents', [])
            # Filter to real scan files only
            scans = [o for o in objs
                     if ('_V06' in o['Key'] or '_V08' in o['Key'])
                     and 'MDM' not in o['Key']]
            if scans:
                latest = sorted(scans, key=lambda x: x['Key'])[-1]
                log.info(f"Found: {latest['Key']}")
                return latest['Key']
        except Exception as e:
            log.warning(f"S3 list {prefix}: {e}")
    return None


def download_file(key):
    """Download a Level 2 file from S3."""
    try:
        buf = io.BytesIO()
        S3.download_fileobj(BUCKET, key, buf)
        buf.seek(0)
        return buf.read()
    except Exception as e:
        log.error(f"Download {key}: {e}")
        return None


def parse_radar(data):
    try:
        return pyart.io.read_nexrad_archive(io.BytesIO(data))
    except Exception as e:
        log.error(f"Parse error: {e}")
        return None


def get_bounds(radar):
    lat = float(radar.latitude['data'][0])
    lon = float(radar.longitude['data'][0])
    max_r = float(radar.range['data'][-1]) / 1000.0
    dlat = max_r / 111.0
    dlon = max_r / (111.0 * np.cos(np.radians(lat)))
    return {
        'lat': lat, 'lon': lon, 'max_range_km': max_r,
        'bounds': [[lat - dlat, lon - dlon], [lat + dlat, lon + dlon]]
    }


def render_product(radar, product, sweep=0):
    cfg = PRODUCTS.get(product)
    if not cfg:
        return None
    field = cfg['field']
    if field not in radar.fields:
        log.warning(f"{field} not in radar. Have: {list(radar.fields.keys())}")
        return None
    sweep = min(sweep, radar.nsweeps - 1)
    try:
        fig, ax = plt.subplots(figsize=(8, 8), dpi=100)
        fig.patch.set_alpha(0)
        ax.set_facecolor('none')
        display = pyart.graph.RadarDisplay(radar)
        display.plot_ppi(
            field, sweep=sweep, ax=ax,
            vmin=cfg['vmin'], vmax=cfg['vmax'], cmap=cfg['cmap'],
            colorbar_flag=False, title_flag=False, axislabels_flag=False,
        )
        ax.set_aspect('equal')
        ax.axis('off')
        buf = io.BytesIO()
        fig.savefig(buf, format='png', dpi=100, bbox_inches='tight',
                    pad_inches=0, transparent=True, facecolor='none')
        plt.close(fig)
        buf.seek(0)
        return buf.read()
    except Exception as e:
        log.error(f"Render {product}: {e}")
        plt.close('all')
        return None


# ── Routes ──────────────────────────────────────────────────────────────────

@app.route('/api/sites')
def api_sites():
    return jsonify(sorted(SITES, key=lambda x: x['name']))

@app.route('/api/products')
def api_products():
    return jsonify([{'id': k, 'label': v['label']} for k, v in PRODUCTS.items()])

@app.route('/health')
def health():
    return jsonify({'status': 'ok', 'time': datetime.now(timezone.utc).isoformat()})

@app.route('/api/radar/<site>/<product>')
def api_radar(site, product):
    site = site.upper()
    sweep = int(request.args.get('sweep', 0))
    ck = (site, product, sweep)

    with LOCK:
        if ck in CACHE:
            ts, png, bounds = CACHE[ck]
            if time.time() - ts < CACHE_TTL:
                return Response(png, mimetype='image/png', headers={
                    'X-Bounds': json.dumps(bounds),
                    'X-Cache': 'HIT',
                    'Cache-Control': 'public,max-age=300',
                    'Access-Control-Expose-Headers': 'X-Bounds',
                })

    key = get_latest_key(site)
    if not key:
        return jsonify({'error': f'No Level2 data found for {site}'}), 404

    log.info(f"Fetching {key}")
    data = download_file(key)
    if not data:
        return jsonify({'error': 'Download failed'}), 500

    radar = parse_radar(data)
    if not radar:
        return jsonify({'error': 'Parse failed'}), 500

    bounds = get_bounds(radar)
    png = render_product(radar, product, sweep)
    if not png:
        fields = list(radar.fields.keys())
        return jsonify({'error': f'{product} not in scan', 'available': fields}), 404

    with LOCK:
        CACHE[ck] = (time.time(), png, bounds)

    return Response(png, mimetype='image/png', headers={
        'X-Bounds': json.dumps(bounds),
        'X-Cache': 'MISS',
        'Cache-Control': 'public,max-age=300',
        'Access-Control-Expose-Headers': 'X-Bounds',
    })

@app.route('/api/radar/<site>/meta')
def api_meta(site):
    site = site.upper()
    key = get_latest_key(site)
    if not key:
        return jsonify({'error': f'No data for {site}'}), 404
    data = download_file(key)
    if not data:
        return jsonify({'error': 'Download failed'}), 500
    radar = parse_radar(data)
    if not radar:
        return jsonify({'error': 'Parse failed'}), 500
    return jsonify({
        'site': site, 'key': key,
        'fields': list(radar.fields.keys()),
        'nsweeps': radar.nsweeps,
        **get_bounds(radar)
    })

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=int(os.environ.get('PORT', 5000)), debug=False)
