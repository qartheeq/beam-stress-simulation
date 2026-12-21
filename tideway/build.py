"""Bundle the offline dashboard with no network or package manager."""
from pathlib import Path

root = Path(__file__).parent
static = root / "static"


def build():
    html = (static / "index.html").read_text()
    html = html.replace('<option value="external">External API</option>', '')
    html = html.replace('href="/docs">API docs', 'href="https://github.com/qartheeq/beam-stress-simulation/tree/main/tideway">Project')
    html = html.replace('<link rel="stylesheet" href="style.css">', '<style>' + (static / "style.css").read_text() + '</style>')
    js = '\n'.join((static / name).read_text() for name in ['offline.js', 'plot.js', 'app.js'])
    js = js.replace("import {render, plot} from './plot.js';", "")
    js = js.replace("new WebSocket((location.protocol==='https:'?'wss://':'ws://')+location.host+'/stream')", "new LocalStream()")
    assert 'new WebSocket' not in js and 'new LocalStream()' in js
    return html.replace('<script type="module" src="app.js"></script>', '<script type="module">' + js + '</script>')


if __name__ == '__main__':
    (root / 'Tideway.html').write_text(build())
