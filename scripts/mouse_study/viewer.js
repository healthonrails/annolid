import * as T from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

const get = (id) => document.getElementById(id);
const canvas = document.querySelector('canvas');
const context = canvas.getContext('webgl2', { antialias: true, alpha: false });
if (!context) {
  get('status').textContent =
    'This viewer needs WebGL 2. Enable hardware acceleration or try another browser.';
  throw new Error('WebGL 2 unavailable');
}
const renderer = new T.WebGLRenderer({ canvas, context });
renderer.toneMapping = T.ACESFilmicToneMapping;
renderer.toneMappingExposure = 0.99;
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = T.PCFShadowMap;
const scene = new T.Scene();
scene.background = new T.Color(0x0d1921);
scene.fog = new T.FogExp2(0x0d1921, 0.85);
const camera = new T.PerspectiveCamera(23, 1, 0.001, 2);
const controls = new OrbitControls(camera, canvas);
controls.enablePan = false;
controls.maxPolarAngle = Math.PI * 0.494;
controls.minDistance = 0.04;
controls.maxDistance = 1.25;
controls.autoRotateSpeed = 0.65;
function resize() {
  camera.aspect = innerWidth / innerHeight;
  renderer.setPixelRatio(Math.min(devicePixelRatio, 1.75));
  renderer.setSize(innerWidth, innerHeight, false);
  camera.updateProjectionMatrix();
}
resize();
window.addEventListener('resize', resize);

function shot(angle, elevation, distance, target) {
  controls.target.fromArray(target);
  camera.position
    .setFromSphericalCoords(distance, Math.PI / 2 - elevation, angle)
    .add(controls.target);
  controls.update();
}
function fullBody() {
  shot(-1.23, 0.32, Math.max(0.23, 0.425 / camera.aspect), [0.006, 0.014, -0.025]);
}
get('whole').onclick = fullBody;
get('macro').onclick = () =>
  shot(-0.91, 0.19, Math.max(0.105, 0.13 / camera.aspect), [-0.004, 0.018, 0.031]);
fullBody();

// Softboxes in the reflection map give the corneas catchlights even on a dark stage.
const studio = new T.Scene();
function box(x, y, z, w, h, intensity) {
  const panel = new T.Mesh(
    new T.PlaneGeometry(w, h),
    new T.MeshBasicMaterial({
      color: new T.Color().setScalar(intensity),
      side: T.DoubleSide,
    }),
  );
  panel.position.set(x, y, z);
  panel.lookAt(0, 0, 0);
  studio.add(panel);
}
box(-2, 3, 1, 3.5, 1.7, 5);
box(1, 1.2, 3, 1.1, 1.8, 3);
box(2, 2, -1, 3, 0.4, 4);
const probe = new T.PMREMGenerator(renderer);
scene.environment = probe.fromScene(studio, 0.015, 0.05, 8).texture;
probe.dispose();
scene.environmentIntensity = 0.32;
const key = new T.DirectionalLight(0xffedda, 2.2);
key.position.set(-0.12, 0.26, 0.14);
key.castShadow = true;
key.shadow.mapSize.set(1024, 1024);
Object.assign(key.shadow.camera, {
  left: -0.125,
  right: 0.125,
  top: 0.125,
  bottom: -0.125,
  near: 0.02,
  far: 0.6,
});
key.shadow.normalBias = 0.00015;
key.shadow.bias = -0.00006;
key.shadow.radius = 5;
const rim = new T.DirectionalLight(0xd8efff, 2.4);
rim.position.set(0.6, 0.45, -0.55);
scene.add(key, rim, new T.HemisphereLight(0xfff6ee, 0xf2d4c6, 0.93));
const floor = new T.Mesh(
  new T.PlaneGeometry(4, 4),
  new T.MeshStandardMaterial({
    color: 0x09151e,
    roughness: 0.88,
  }),
);
floor.rotation.x = -Math.PI / 2;
floor.receiveShadow = true;
scene.add(floor);
// A soft occlusion footprint fills the gap between the key light shadow and
// the planted paws. The four contact positions come from the exported rig.
const spot = document.createElement('canvas');
spot.width = spot.height = 128;
const ctx = spot.getContext('2d');
const falloff = ctx.createRadialGradient(64, 64, 0, 64, 64, 64);
falloff.addColorStop(0, 'rgba(0,0,0,.9)');
falloff.addColorStop(0.53, 'rgba(0,0,0,.41)');
falloff.addColorStop(1, 'rgba(0,0,0,0)');
ctx.fillStyle = falloff;
ctx.fillRect(0, 0, 128, 128);
const shadow = new T.MeshBasicMaterial({
  map: new T.CanvasTexture(spot),
  transparent: true,
  depthWrite: false,
});
function footprint(x, z, width, length) {
  const mesh = new T.Mesh(new T.PlaneGeometry(width, length), shadow);
  mesh.position.set(x, 0.000025, z);
  mesh.rotation.x = -Math.PI / 2;
  scene.add(mesh);
  return mesh;
}
footprint(0, 0.003, 0.047, 0.102);
const contacts = Array.from({ length: 4 }, () => footprint(0, 0, 0.009, 0.016));

let subject,
  mixer,
  time = 0,
  playing = !matchMedia('(prefers-reduced-motion: reduce)').matches;
const subjects = new Map();
const joint = new T.SphereGeometry(0.00083, 16, 10);
const mint = new T.MeshBasicMaterial({ color: 0x75ffdc, depthTest: false, toneMapped: false });
const gold = new T.MeshBasicMaterial({ color: 0xffb55e, depthTest: false, toneMapped: false });
const active = (id) => get(id).getAttribute('aria-pressed') === 'true';
function toggle(id, action) {
  get(id).onclick = () => {
    get(id).setAttribute('aria-pressed', String(!active(id)));
    action(active(id));
  };
}
toggle('markers', (on) => {
  if (!subject) return;
  subject.dots.forEach((dot) => (dot.visible = on));
  subject.trail.visible = on;
});
toggle('coat', (on) => {
  if (subject) subject.coat.visible = on;
});
toggle('orbit', (on) => (controls.autoRotate = on));

// Sample the same rig used for playback, in glTF meters. Exclude the repeated
// endpoint so consecutive CSV loops have a uniform 1/30 second time step.
function sampleTrack(root, player, dots) {
  const points = dots.map((dot) => dot.parent);
  const header = [
    'frame',
    'time_s',
    ...points.flatMap((point) => ['x', 'y', 'z'].map((axis) => point.name + '_' + axis + '_m')),
  ];
  const rows = [header.join(',')];
  const nose = points.findIndex((p) => p.name === 'kp_nose');
  const path = [];
  for (let frame = 0; frame < 120; frame++) {
    player.setTime(frame / 30);
    root.updateMatrixWorld(true);
    const positions = points.map((p) => new T.Vector3().setFromMatrixPosition(p.matrixWorld));
    rows.push(
      [
        frame,
        (frame / 30).toFixed(8),
        ...positions.flatMap((p) => p.toArray().map((x) => x.toFixed(9))),
      ].join(','),
    );
    path.push(positions[nose]);
  }
  const trail = new T.LineLoop(
    new T.BufferGeometry().setFromPoints(path),
    new T.LineBasicMaterial({ color: 0x9deedc, depthTest: false, transparent: true, opacity: 0.7 }),
  );
  trail.renderOrder = 1;
  root.add(trail);
  return { trail, csv: rows.join('\n') + '\n' };
}

get('download').onclick = () => {
  if (!subject) return;
  const link = document.createElement('a');
  link.href = URL.createObjectURL(new Blob([subject.csv], { type: 'text/csv' }));
  link.download = canvas.dataset.model + '_investigate.csv';
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 10000);
};

async function load(id) {
  const binary = atob(get(id).textContent);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < bytes.length; i++) bytes[i] = binary.charCodeAt(i);
  const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'));
  const gltf = await new GLTFLoader().parseAsync(await new Response(stream).arrayBuffer(), '');
  const root = gltf.scene,
    dots = [];
  root.traverse((obj) => {
    if (obj.isMesh) {
      obj.castShadow = obj.name !== 'Field_coat' && obj.name !== 'Whiskers';
      obj.receiveShadow = true;
      obj.frustumCulled = false;
    }
    if (obj.name.startsWith('kp_')) {
      const dot = new T.Mesh(joint, obj.name.includes('paw') ? gold : mint);
      dot.renderOrder = 2;
      obj.add(dot);
      dots.push(dot);
    }
  });
  const player = new T.AnimationMixer(root);
  player.clipAction(gltf.animations[0]).play();
  return {
    root,
    player,
    dots,
    ...sampleTrack(root, player, dots),
    coat: root.getObjectByName('Field_coat'),
  };
}

function draw(t) {
  time = t === 4 ? t : t % 4;
  if (!subject) return;
  mixer.setTime(time);
  get('time').value = time;
  get('clock').textContent = time.toFixed(2) + ' s';
  renderer.render(scene, camera);
}
function pause(value) {
  playing = !value;
  get('play').textContent = playing ? 'Pause' : 'Play';
}
get('play').onclick = () => pause(playing);
pause(!playing);
get('time').oninput = (e) => {
  pause(true);
  draw(Number(e.target.value));
};

async function select() {
  const id = get('strain').value;
  get('status').textContent = 'Loading the coat…';
  get('strain').disabled = true;
  get('download').disabled = true;
  try {
    if (!subjects.has(id)) subjects.set(id, await load(id));
    if (subject) scene.remove(subject.root);
    subject = subjects.get(id);
    mixer = subject.player;
    scene.add(subject.root);
    subject.coat.visible = active('coat');
    subject.dots.forEach((dot) => (dot.visible = active('markers')));
    subject.trail.visible = active('markers');
    get('download').disabled = false;
    subject.root.updateMatrixWorld(true);
    subject.dots
      .filter((d) => d.parent.name.includes('paw'))
      .forEach((dot, i) => {
        const pos = dot.getWorldPosition(new T.Vector3());
        contacts[i].position.set(pos.x, 0.000025, pos.z);
      });
    draw(time);
    get('status').textContent = '';
    canvas.dataset.model = id;
  } catch (error) {
    get('status').textContent = 'Could not load this mouse. ' + error.message;
    if (subject) {
      get('strain').value = canvas.dataset.model;
      get('download').disabled = false;
    }
    console.error(error);
  } finally {
    get('strain').disabled = false;
  }
}
get('strain').onchange = select;
let prev,
  dirty = true;
controls.addEventListener('change', () => (dirty = true));
window.addEventListener('resize', () => (dirty = true));
document.addEventListener('click', () => (dirty = true));
function animate(now) {
  const dt = Math.min(0.1, (now - (prev ?? now)) / 1000);
  prev = now;
  if (controls.update(dt) || playing || dirty) draw(time + (playing ? dt : 0));
  dirty = false;
  requestAnimationFrame(animate);
}
select().then(() => {
  if (location.hash === '#capture') {
    window.study = {
      shot,
      draw,
      select,
      get subject() {
        return subject;
      },
    };
  } else requestAnimationFrame(animate);
});
