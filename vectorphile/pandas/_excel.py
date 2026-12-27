"""Writing .xlsx workbooks."""
import datetime as dt
import zipfile
from xml.sax.saxutils import escape

MAIN, OFFICE = 'http://schemas.openxmlformats.org/spreadsheetml/2006/main', 'http://schemas.openxmlformats.org/officeDocument/2006/relationships'
PACK, KIND = 'http://schemas.openxmlformats.org/package/2006', 'application/vnd.openxmlformats-officedocument.spreadsheetml'
HEAD = '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
DATE, MOMENT = 2, 1                                            # cell styles
STYLES = (f'{HEAD}<styleSheet xmlns="{MAIN}"><numFmts count="2"><numFmt numFmtId="164" formatCode="yyyy-mm-dd hh:mm:ss"/><numFmt numFmtId="165" formatCode="yyyy-mm-dd"/></numFmts>'
          '<fonts count="1"><font/></fonts><fills count="2"><fill><patternFill patternType="none"/></fill><fill><patternFill patternType="gray125"/></fill></fills>'
          '<borders count="1"><border/></borders><cellStyleXfs count="1"><xf/></cellStyleXfs>'
          '<cellXfs count="3"><xf/><xf numFmtId="164" applyNumberFormat="1"/><xf numFmtId="165" applyNumberFormat="1"/></cellXfs></styleSheet>')


def _letters(i):
    s = ''
    while i >= 0: s = chr(65 + i % 26) + s; i = i // 26 - 1
    return s


def _cell(ref, v, na_rep):
    if hasattr(v, 'item') and not isinstance(v, (str, bytes)): v = v.item()
    if hasattr(v, 'to_pydatetime'): v = v.to_pydatetime()
    if v is None or v != v or type(v).__name__ in ('NaTType', 'NAType'):
        if na_rep == '': return ''
        v = na_rep
    if isinstance(v, bool): return f'<c r="{ref}" t="b"><v>{int(v)}</v></c>'
    if isinstance(v, float) and abs(v) != float('inf') or isinstance(v, int) and abs(v) < 10 ** 15: return f'<c r="{ref}"><v>{v!r}</v></c>'     # longer whole numbers would lose digits
    if isinstance(v, dt.date):
        t = v.replace(tzinfo=None) if isinstance(v, dt.datetime) else dt.datetime(v.year, v.month, v.day)
        if t >= dt.datetime(1900, 3, 1):                       # Excel counts a 29 February 1900 that never was
            d = t - dt.datetime(1899, 12, 30); part = (d.seconds + d.microseconds / 1e6) / 86400
            return f'<c r="{ref}" s="{MOMENT if part else DATE}"><v>{d.days + part!r}</v></c>'
    s = ''.join(c for c in str(v) if c in '\t\n\r' or ord(c) >= 32 and c not in '\ufffe\uffff')[:32767]
    return f'<c r="{ref}" t="inlineStr"><is><t xml:space="preserve">{escape(s)}</t></is></c>'


def to_excel(df, target, sheet_name='Sheet1', na_rep='', columns=None, header=True, index=True):
    """Writes the frame as a workbook with one sheet; target is a path or a binary file. Dates become Excel dates."""
    if not 0 < len(sheet_name) <= 31 or any(c in sheet_name for c in '[]:*?/\\'): raise ValueError(f'{sheet_name!r} cannot be the name of a sheet')
    if columns is not None: df = df[list(columns)]
    lead = [df.index.tolist()] if index else []; cols = lead + [df[c].tolist() for c in df.columns]
    if len(df) + bool(header) > 1048576 or len(cols) > 16384: raise ValueError('a sheet holds at most 1048576 rows and 16384 columns')
    names = [_letters(i) for i in range(len(cols))]
    row = lambda r, vals: f'<row r="{r}">' + ''.join(_cell(f'{n}{r}', v, na_rep) for n, v in zip(names, vals)) + '</row>'
    with zipfile.ZipFile(target if hasattr(target, 'write') else str(target), 'w', zipfile.ZIP_DEFLATED) as z:
        z.writestr('[Content_Types].xml', f'{HEAD}<Types xmlns="{PACK}/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
                   f'<Default Extension="xml" ContentType="application/xml"/><Override PartName="/xl/workbook.xml" ContentType="{KIND}.sheet.main+xml"/>'
                   f'<Override PartName="/xl/worksheets/sheet1.xml" ContentType="{KIND}.worksheet+xml"/><Override PartName="/xl/styles.xml" ContentType="{KIND}.styles+xml"/></Types>')
        z.writestr('_rels/.rels', f'{HEAD}<Relationships xmlns="{PACK}/relationships"><Relationship Id="rId1" Type="{OFFICE}/officeDocument" Target="xl/workbook.xml"/></Relationships>')
        title = escape(sheet_name, {'"': '&quot;'})
        z.writestr('xl/workbook.xml', f'{HEAD}<workbook xmlns="{MAIN}" xmlns:r="{OFFICE}"><sheets><sheet name="{title}" sheetId="1" r:id="rId1"/></sheets></workbook>')
        z.writestr('xl/_rels/workbook.xml.rels', f'{HEAD}<Relationships xmlns="{PACK}/relationships"><Relationship Id="rId1" Type="{OFFICE}/worksheet" Target="worksheets/sheet1.xml"/>'
                   f'<Relationship Id="rId2" Type="{OFFICE}/styles" Target="styles.xml"/></Relationships>')
        z.writestr('xl/styles.xml', STYLES)
        with z.open('xl/worksheets/sheet1.xml', 'w') as f:
            f.write(f'{HEAD}<worksheet xmlns="{MAIN}"><sheetData>'.encode())
            if header: f.write(row(1, [df.index.name] * len(lead) + list(df.columns)).encode('utf-8', 'replace'))
            for r, vals in enumerate(zip(*cols), 1 + bool(header)): f.write(row(r, vals).encode('utf-8', 'replace'))
            f.write(b'</sheetData></worksheet>')
