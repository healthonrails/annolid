// Build a double-clickable, offline viewer. The dependencies live beside the
// generated assets, so no npm installation in the Python repository is needed.
import { createRequire } from 'node:module';
import { readFileSync, writeFileSync, renameSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { gzipSync } from 'node:zlib';

if (!process.argv[2]) {
  throw new Error('Usage: node scripts/mouse_study/build.mjs <output-dir>');
}
const dir = resolve(process.argv[2]);
const require = createRequire(join(dir, 'package.json'));
const { outputFiles } = await require('esbuild').build({
  entryPoints: [fileURLToPath(new URL('viewer.js', import.meta.url))],
  nodePaths: [join(dir, 'node_modules')],
  bundle: true,
  minify: true,
  format: 'iife',
  write: false,
});
const license = readFileSync(join(dir, 'node_modules/three/LICENSE'), 'utf8');
const data = ['agouti', 'c57bl6', 'balbc'].map((id) => {
  const bytes = readFileSync(join(dir, id + '.glb'));
  return (
    '<script type="application/octet-stream" id="' +
    id +
    '">' +
    gzipSync(bytes, { level: 4 }).toString('base64') +
    '</script>'
  );
});
const html = readFileSync(new URL('viewer.html', import.meta.url), 'utf8');
const dest = join(dir, 'Mouse Study.html');
writeFileSync(
  dest + '.tmp',
  [html, ...data, '<script>/*', license, '*/', outputFiles[0].text, '</script></body></html>'].join(
    '\n',
  ),
);
renameSync(dest + '.tmp', dest);
