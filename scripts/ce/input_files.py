"""Bounded, in-memory parsing for the downloadable GeoPCE scenarios and schedules."""
import csv
import io
import json
from pathlib import Path

MAX_BYTES = 64 * 1024
# JSON string escaping can use six bytes per input byte, plus request metadata.
MAX_BODY = 6 * MAX_BYTES + 4096
ORC = dict(T_prod_C=(115, 210), m_nom_kgs=(8, 60), T_inj_C=(45, 85),
           turbine_rating_MW=(6, 14), heat_cap_MW=(6, 14), tariff_USD_MWh=(30, 110),
           discount_rate=(.02, .14), pump_efficiency=(.55, .92), depth_m=(1400, 3500))
REQUIRED = ('year', 'multiplier', 'T_prod_C', 'm_kgs')
OPTIONAL = ('turbine_rating_MW', 'heat_cap_MW')


def samples(folder: Path):
    manifest = json.loads((folder / 'manifest.json').read_text(encoding='utf-8'))
    files = {}
    for entry in manifest:
        name = entry['filename']
        if name in files or Path(name).name != name or not name.endswith('.' + entry['format']):
            raise RuntimeError('Invalid sample manifest')
        files[name] = (folder / name).read_bytes().decode('utf-8')
    return dict(manifest=manifest, files=files)


def _unique(items):
    out = {}
    for key, value in items:
        if key in out:
            raise ValueError('Remove duplicate JSON keys.')
        out[key] = value
    return out


def _invalid(_):
    raise ValueError('Use finite numbers in JSON.')


def parse_json(text):
    try:
        return json.loads(text, object_pairs_hook=_unique, parse_constant=_invalid)
    except json.JSONDecodeError as exc:
        raise ValueError(f'JSON line {exc.lineno}, column {exc.colno}. {exc.msg}') from None
    except RecursionError:
        raise ValueError('Reduce the nesting depth of the JSON file.') from None


def _fields(obj, name, allowed):
    if not isinstance(obj, dict):
        raise ValueError(f'Expected a JSON object for {name}.')
    if obj.keys() - set(allowed):
        raise ValueError(f'Check {name} keys. Allowed fields are {", ".join(allowed)}.')


def _number(value, label, lo, hi, integer=False):
    if (type(value) not in ((int,) if integer else (int, float))
            or not lo <= value <= hi):
        kind = 'an integer' if integer else 'a finite number'
        raise ValueError(f'{label} must be {kind} between {lo} and {hi}.')
    return value


def _boolean(value):
    if type(value) is not bool:
        raise ValueError('Set run_operator to true or false.')
    return value


def _scenario(text, patterns):
    obj = parse_json(text)
    _fields(obj, 'scenario', ('case_id', 'pattern', 'injection_multiplier',
                              'pressure_perturbation_MPa', 'orc', 'plan', 'run_operator'))
    case = _number(obj.get('case_id'), 'case_id', 0, 2**31-1, True)
    if 'pattern' in obj and (obj['pattern'] not in ('4+1', '2+2')
                             or obj['pattern'] != patterns.get(case, obj['pattern'])):
        raise ValueError('Use the matching 4+1 or 2+2 pattern for this case_id.')
    _number(obj.get('injection_multiplier', 1), 'injection_multiplier', .7, 1.3)
    _number(obj.get('pressure_perturbation_MPa', 0), 'pressure_perturbation_MPa', -.2, .2)
    _boolean(obj.get('run_operator', False))
    orc = obj.get('orc')
    _fields(orc, 'orc', ORC)
    for key, value in orc.items():
        _number(value, 'orc.' + key, *ORC[key])
    plan = obj.get('plan', {})
    _fields(plan, 'plan', ('K', 'envelope', 'delta_T_C', 'delta_P_MPa'))
    _number(plan.get('K', 7), 'plan.K', 0, 77, True)
    if plan.get('envelope', 'joint95') not in ('joint95', 'joint90', 'empirical'):
        raise ValueError('Use joint95, joint90 or empirical for plan.envelope.')
    _number(plan.get('delta_T_C', 0), 'plan.delta_T_C', 0, 9.5)
    _number(plan.get('delta_P_MPa', 0), 'plan.delta_P_MPa', 0, 5)
    return obj


def _schedule(text):
    reader = csv.reader(io.StringIO(text, newline=''), strict=True)
    rows = []
    try:
        header = [v.strip() for v in next(reader, [])]
        if (not set(REQUIRED) <= set(header) or len(set(header)) != len(header)
                or set(header) - set(REQUIRED + OPTIONAL)):
            raise ValueError('Use CSV columns year,multiplier,T_prod_C,m_kgs once each. '
                             'Optional columns are turbine_rating_MW and heat_cap_MW.')
        for cells in reader:
            if not cells:
                continue
            line = reader.line_num
            if len(rows) == 30:
                raise ValueError('Supply 1 to 30 annual rows.')
            if len(cells) != len(header):
                raise ValueError(f'CSV line {line} needs {len(header)} values.')
            row = {}
            for field, raw in zip(header, cells):
                try:
                    row[field] = int(raw) if field == 'year' else float(raw)
                except ValueError:
                    raise ValueError(f'CSV line {line}. Enter a number for {field}.') from None
            if row['year'] != len(rows) + 1:
                raise ValueError(f'CSV line {line}. Expected year {len(rows)+1}, starting at 1.')
            for key in OPTIONAL:
                row.setdefault(key, 8.)
            for key, limits in (('multiplier', (.7, 1.3)), ('T_prod_C', ORC['T_prod_C']),
                                ('m_kgs', (0.001, 100)), *((k, ORC[k]) for k in OPTIONAL)):
                _number(row[key], f'CSV line {line}, {key}', *limits)
            rows.append(row)
    except csv.Error as exc:
        raise ValueError(f'CSV line {reader.line_num}. Check quotes and separators. {exc}') from None
    if not rows:
        raise ValueError('Add 1 to 30 annual rows below the CSV header.')
    return rows


def parse_upload(payload, patterns):
    _fields(payload, 'request', ('filename', 'format', 'content', 'run_operator'))
    name, fmt, text = (payload.get(k) for k in ('filename', 'format', 'content'))
    if fmt not in ('json', 'csv'):
        raise ValueError('Use format json or csv.')
    if (not isinstance(name, str) or not name.isprintable() or len(name) > 255
            or '/' in name or '\\' in name or not name.lower().endswith('.' + fmt)):
        raise ValueError('Supply a filename with a matching .json or .csv extension and no path.')
    if not isinstance(text, str) or not text.strip():
        raise ValueError('Paste or upload the original JSON or CSV text.')
    if len(text.encode('utf-8')) > MAX_BYTES:
        raise ValueError('Reduce the UTF-8 input file to 64 KiB or less.')
    text = text.removeprefix('\ufeff')
    if 'run_operator' in payload:
        _boolean(payload['run_operator'])
    if fmt == 'csv':
        return _schedule(text)
    return _scenario(text, patterns)
