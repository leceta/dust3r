import { showCloud, clearView } from './viewer.js';

const $ = id => document.getElementById(id);
const storage = 'mast3r.job';
// Keep these in step with server.py.
const maxPhotos = 400, maxComplete = 12, maxGiB = 8;
const photos = [];
let current = null, locked = false, pollTimer, previewRequest;
let thumbnailQueue = Promise.resolve();

function remember(id) {
  try {
    if (id) localStorage.setItem(storage, id);
    else localStorage.removeItem(storage);
  } catch { /* Private browsing may disable persistent storage. */ }
}

function status(title, text, value, style = '', retry = null) {
  $('state').textContent = title;
  $('state').className = style;
  $('message').textContent = text;
  $('percent').textContent = value == null ? '' : Math.floor(value * 100) + '%';
  document.querySelector('progress').value = value || 0;
  $('retry').hidden = !retry;
  $('retry').onclick = retry;
}

function welcome(title, text) {
  $('welcome').hidden = false;
  $('welcome-title').textContent = title;
  $('welcome-text').textContent = text;
}

function ready() {
  if (locked) return;
  const n = photos.length;
  const over = n > maxComplete && $('graph').value === 'complete';
  $('run').disabled = n < 2 || over;
  $('hint').textContent = over ? `Select a Sequential option below for more than ${maxComplete} photos.` :
    n >= 2 ? 'Original files and names are preserved in the export.' :
    `Use 2–${maxPhotos} overlapping views. Start with six photos taken from different positions.`;
  if (n >= 2) {
    const text = over ? 'Change image pairs to Sequential.' : 'Select Reconstruct to estimate the camera poses and build a point cloud.';
    welcome(`${n} photos selected`, text);
    status(over ? 'Check settings' : 'Ready', over ? text : `${n} photos ready for MASt3R`, null);
  } else {
    welcome('Build a 3D model', 'Add overlapping photos to get started.');
    status('Idle', n ? 'Add at least one more photo' : 'Waiting for photos', null);
  }
}

function renderList(result = null) {
  $('photos').replaceChildren();
  $('count').textContent = photos.length;
  $('drop').hidden = locked;
  $('drop').classList.toggle('compact', photos.length > 0);
  $('clear').hidden = locked || !photos.length;
  $('hint').hidden = locked;
  for (const id of ['quality','device','graph','share']) $(id).disabled = locked;
  photos.forEach((photo, i) => {
    const li = $('photo').content.firstElementChild.cloneNode(true);
    const name = li.querySelector('.name');
    name.textContent = name.title = photo.name;
    if (photo.thumb) li.querySelector('.thumb').replaceChildren(photo.thumb);
    if (locked) li.querySelector('.edit').remove();
    else {
      for (const [css, offset] of [['.up',-1],['.down',1],['.remove',0]]) {
        const button = li.querySelector(css);
        button.disabled = !photos[i+offset];
        button.ariaLabel = button.title + ' ' + photo.name;
        button.onclick = () => {
          photos.splice(i,1);
          if (offset) photos.splice(i+offset,0,photo);
          $('file-error').hidden = true;
          renderList();
          ready();
        };
      }
    }
    if (result) {
      const badge = document.createElement('span');
      const skipped = result.photos_unregistered.includes(photo.name);
      badge.className = skipped ? 'badge skipped' : 'badge';
      badge.textContent = skipped ? 'Unregistered' : 'Registered';
      li.append(badge);
    }
    $('photos').append(li);
  });
}

// Decode thumbnails serially, never holding the whole set of full-size images in RAM.
async function thumbnail(photo) {
  if (!photos.includes(photo)) return;
  try {
    const bitmap = await createImageBitmap(photo.file, { resizeWidth: 96, resizeQuality: 'low' });
    const canvas = document.createElement('canvas');
    canvas.width = 96;
    canvas.height = 72;
    const k = Math.max(96/bitmap.width,72/bitmap.height);
    const w = bitmap.width*k, h = bitmap.height*k;
    canvas.getContext('2d').drawImage(bitmap,(96-w)/2,(72-h)/2,w,h);
    bitmap.close();
    photo.thumb = canvas;
    const index = photos.indexOf(photo);
    if (index >= 0) $('photos').children[index].querySelector('.thumb').replaceChildren(canvas);
  } catch { /* The server can read TIFF even on browsers without a TIFF decoder. */ }
}

function add(files) {
  if (locked) return;
  const names = new Set(photos.map(p => p.name.toLowerCase()));
  let total = photos.reduce((sum,p) => sum+p.file.size,0);
  const errors = [];
  for (const file of files) {
    if (photos.length === maxPhotos) { errors.push(`Select up to ${maxPhotos} photos.`); break; }
    if (!/\.(jpe?g|png|webp|tiff?)$/i.test(file.name)) errors.push('Unsupported file ' + file.name);
    else if (/\s/.test(file.name)) errors.push('COLMAP stops reading file names at spaces. Choose photos without spaces in their names.');
    else if (!file.size || file.size > 100*1024**2) errors.push(file.name + ' must be nonempty and at most 100 MiB.');
    else if (total + file.size > maxGiB*1024**3) errors.push(`Select up to ${maxGiB} GiB of photos.`);
    else if (names.has(file.name.toLowerCase())) errors.push('Duplicate file name ' + file.name);
    else {
      total += file.size;
      names.add(file.name.toLowerCase());
      const photo = {file, name:file.name};
      photos.push(photo);
      thumbnailQueue = thumbnailQueue.then(() => thumbnail(photo));
    }
  }
  $('file-error').hidden = !errors.length;
  $('file-error').textContent = [...new Set(errors)].join(' · ');
  renderList();
  ready();
}

$('drop').onclick = () => $('files').click();
$('files').onchange = e => { add(e.target.files); e.target.value = ''; };
window.ondragover = e => { e.preventDefault(); $('drop').classList.add('over'); };
window.ondragleave = () => $('drop').classList.remove('over');
window.ondrop = e => {
  e.preventDefault();
  $('drop').classList.remove('over');
  add(e.dataTransfer.files);
};
$('graph').onchange = ready;
$('clear').onclick = () => {
  photos.length = 0;
  $('file-error').hidden = true;
  renderList();
  ready();
};

async function request(path, options) {
  const response = await fetch(path, options);
  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    const message = typeof body.detail === 'string' ? body.detail : 'Server error ' + response.status;
    const error = Error(message);
    error.status = response.status;
    throw error;
  }
  return response;
}

function mode(next) {
  locked = next !== 'edit';
  $('run').hidden = locked;
  $('cancel').hidden = next !== 'busy';
  $('cancel').disabled = false;
  $('new').hidden = next !== 'done';
  $('file-error').hidden = true;
  renderList(current?.result);
}

function reset() {
  previewRequest?.abort();
  clearTimeout(pollTimer);
  current = null;
  remember(null);
  if (photos.some(p => !p.file)) photos.length = 0;
  clearView();
  for (const id of ['tools','stats','gestures','component']) $(id).hidden = true;
  $('layer').textContent = '3D viewer';
  $('download').removeAttribute('href');
  $('download').ariaDisabled = 'true';
  mode('edit');
  ready();
  if (matchMedia('(max-width:740px)').matches) window.scrollTo(0,0);
}
$('new').onclick = reset;

async function preview() {
  previewRequest?.abort();
  previewRequest = new AbortController();
  const { signal } = previewRequest;
  const result = current.result;
  const component = result.components[$('component').selectedIndex];
  clearView();
  for (const id of ['tools','stats','gestures']) $(id).hidden = true;
  welcome('Loading preview', component.model);
  try {
    const data = await (await request(component.preview_url, {signal})).arrayBuffer();
    if (signal.aborted) return;
    showCloud(data, component);
    $('layer').textContent = component.dense ? 'Dense preview' : 'Sparse model';
    $('welcome').hidden = true;
    for (const id of ['tools','stats','gestures']) $(id).hidden = false;
    const fmt = n => n.toLocaleString('en');
    const error = component.mean_reprojection_error_px ?? result.mean_reprojection_error_px;
    $('stats').textContent = `${fmt(component.point_count)} points   ·   ${fmt(component.sparse_count)} tracks   ·   ${component.cameras.length} cameras   ·   ${error.toFixed(2)} px mean error`;
    const caption = document.createElement('small');
    caption.textContent = component.dense ? 'Approximate dense alignment · Arbitrary scale' : 'Refined tracks · Arbitrary scale';
    $('stats').append(caption);
    const dense = component.dense_export ? ' and dense.ply' : '';
    const summary = `${result.photos_registered.length} of ${photos.length} registered. Export includes original photos, refined sparse geometry${dense}.`;
    status('Complete', summary, 1, 'done');
  } catch (error) {
    if (signal.aborted) return;
    welcome('Preview unavailable', 'You can still export the COLMAP model.');
    status('Preview error', error.message, 1, 'error', preview);
  }
}
$('component').onchange = preview;

function apply(job) {
  current = job;
  if (job.status === 'complete') {
    const {result} = job;
    mode('done');
    $('download').href = result.download_url;
    $('download').ariaDisabled = 'false';
    $('component').replaceChildren(...result.components.map(c => new Option(c.model)));
    $('component').hidden = result.components.length < 2;
    status('Complete','Preparing 3D viewer',1,'done');
    preview();
  } else if (job.status === 'failed' || job.status === 'cancelled') {
    reset();
    status(job.status === 'failed' ? 'Failed' : 'Cancelled', job.error || job.message, null, job.error ? 'error' : '');
  } else {
    $('cancel').disabled = false;
    status('Running',job.message,job.progress,'busy');
    pollTimer = setTimeout(() => refresh(job.id), 1100);
  }
}

let revision = 0;
async function refresh(id, method = 'GET') {
  clearTimeout(pollTimer);
  const token = ++revision;
  try {
    const job = await (await request('/api/jobs/' + id, {method})).json();
    if (token !== revision) return;
    if (!current) {
      photos.push(...job.names.map(name => ({name})));
      $('share').checked = job.settings.shared_intrinsics;
      $('quality').value = job.settings.quality ?? 'standard';
      $('graph').value = job.settings.graph;
      $('device').value = job.settings.device;
      mode('busy');
      welcome('Reconstructing', 'You can refresh this page without losing the run.');
    }
    apply(job);
  } catch (error) {
    if (token !== revision) return;
    if (error.status === 404) return reset();
    status('Disconnected', 'Cannot reach the local server. Retrying…', null, 'error');
    pollTimer = setTimeout(() => refresh(id), 3500);
  }
}

$('cancel').onclick = () => {
  $('cancel').disabled = true;
  status('Stopping', 'Cancelling this run', null);
  refresh(current.id, 'DELETE');
};
$('run').onclick = async () => {
  mode('upload');
  if (matchMedia('(max-width:740px)').matches) $('view').scrollIntoView();
  status('Starting', 'Loading original photos', 0, 'busy');
  welcome('Reconstructing', 'You can refresh once processing starts.');
  const form = new FormData();
  for (const photo of photos) form.append('images',photo.file);
  form.append('settings',JSON.stringify({
    quality: $('quality').value,
    graph: $('graph').value, device: $('device').value, shared_intrinsics: $('share').checked
  }));
  try {
    const job = await (await request('/api/jobs',{method:'POST',body:form})).json();
    remember(job.id);
    mode('busy');
    welcome('Reconstructing', 'You can refresh this page without losing the run.');
    apply(job);
  } catch (error) {
    reset();
    status('Could not start',error.message,null,'error');
  }
};

let last;
try { last = localStorage.getItem(storage); } catch { /* Session only */ }
if (last && /^[0-9a-f]{32}$/.test(last)) {
  mode('upload');
  status('Restoring','Opening the last run',null);
  refresh(last);
} else ready();
