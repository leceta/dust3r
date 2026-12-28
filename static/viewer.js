// Orthographic view in COLMAP axes. The GPU gets only the 16-byte preview records.
const $ = id => document.getElementById(id);
const scene = $('scene'), canvas = $('cloud');
const grid = $('grid').getContext('2d'), overlay = $('overlay').getContext('2d');
const dot = (a, b) => a[0]*b[0] + a[1]*b[1] + a[2]*b[2];
const sub = (a, b) => a.map((v, i) => v - b[i]);
let width, height, dpr, frame;
let gl, program, buffer, fallback;
let points, colors, cameras = [], center, radius, depth, basis, bounds, floorOffset;
let yaw, pitch, panX, panY, zoom;

function reset() {
  yaw = -.12;
  pitch = -.13;
  panX = 0;
  panY = 0;
  zoom = 1;
  requestDraw();
}

const cross = (a,b) => [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]];
const unit = a => a.map(x => x / Math.hypot(...a));
const sum = vectors => [0,1,2].map(i => vectors.reduce((n,v) => n + v[i], 0));

// Use the cameras for heading only. Levelled models always orbit around world Z.
function viewBasis(cams, levelled) {
  const across = cam => unit(sub(cam.corners[1],cam.corners[0]));
  const gaze = cam => unit(cross(across(cam),sub(cam.corners[3],cam.corners[0])));
  let forward = sum(cams.map(gaze));
  if (levelled) {
    const down = [0,0,-1];
    if (Math.hypot(forward[0],forward[1]) < .1*cams.length) forward = gaze(cams[0]);
    forward[2] = 0;
    if (Math.hypot(...forward) < 1e-6) forward = [0,1,0];
    return [unit(cross(down,forward)),down,unit(forward)];
  }
  let down = cross(forward, sum(cams.map(across)));
  if (Math.hypot(...forward) < .1*cams.length || Math.hypot(...down) < .01*cams.length**2) {
    forward = gaze(cams[0]);
    down = cross(forward,across(cams[0]));
  }
  return [unit(cross(down,forward)),unit(down),unit(forward)];
}

function tilt(delta) {
  const limit = 85*Math.PI/180;
  pitch = Math.max(-limit, Math.min(limit, pitch + delta));
}

function world(local) {
  return [0,1,2].map(i => basis[0][i]*local[0] + basis[1][i]*local[1] + basis[2][i]*local[2]);
}

function axes() {
  const c = Math.cos(yaw), s = Math.sin(yaw), u = Math.cos(pitch), v = Math.sin(pitch);
  return [world([c,0,s]),world([-s*v,u,c*v]),world([-s*u,-v,c*u])];
}

function initGL() {
  gl = canvas.getContext('webgl', { alpha: true, antialias: false });
  if (!gl) {
    fallback = canvas.getContext('2d');
    return;
  }
  program = gl.createProgram();
  function shader(type, source) {
    const part = gl.createShader(type);
    gl.shaderSource(part, source);
    gl.compileShader(part);
    if (!gl.getShaderParameter(part, gl.COMPILE_STATUS)) throw Error(gl.getShaderInfoLog(part));
    gl.attachShader(program, part);
    gl.deleteShader(part);
  }
  shader(gl.VERTEX_SHADER, `
    attribute vec3 position, color;
    varying lowp vec3 rgb;
    uniform vec3 center, right, down, forward;
    uniform vec2 pan;
    uniform float size;
    void main() {
      vec3 p = position - center;
      gl_Position = vec4(dot(p, right) + pan.x, dot(p, down) + pan.y, dot(p, forward), 1.0);
      gl_PointSize = size;
      rgb = color;
    }
  `);
  shader(gl.FRAGMENT_SHADER, `
    varying lowp vec3 rgb;
    void main() {
      if (distance(gl_PointCoord, vec2(0.5)) > 0.5) discard;
      gl_FragColor = vec4(rgb, 1.0);
    }
  `);
  gl.linkProgram(program);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw Error(gl.getProgramInfoLog(program));
  gl.useProgram(program);
  gl.enable(gl.DEPTH_TEST);
  buffer = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
  for (const [name, type, offset] of [['position', gl.FLOAT, 0], ['color', gl.UNSIGNED_BYTE, 12]]) {
    const i = gl.getAttribLocation(program, name);
    gl.enableVertexAttribArray(i);
    gl.vertexAttribPointer(i, 3, type, offset > 0, 16, offset);
  }
}

canvas.addEventListener('webglcontextlost', e => e.preventDefault());
canvas.addEventListener('webglcontextrestored', () => {
  initGL();
  if (colors) gl.bufferData(gl.ARRAY_BUFFER, colors, gl.STATIC_DRAW);
  requestDraw();
});

export function clearView() {
  points = colors = null;
  cameras = [];
  scene.classList.remove('active');
  if (gl) gl.bufferData(gl.ARRAY_BUFFER, 0, gl.STATIC_DRAW);
  reset();
}

export function showCloud(data, component) {
  if (!data.byteLength || data.byteLength % 16) throw Error('Invalid 3D preview data.');
  if (!gl && !fallback) initGL();
  points = new Float32Array(data);
  colors = new Uint8Array(data);
  cameras = component.cameras;
  basis = viewBasis(cameras, component.up_axis === '+Z');
  reset();
  if (gl) gl.bufferData(gl.ARRAY_BUFFER, colors, gl.STATIC_DRAW);
  // Robust framing keeps a few far-away features from shrinking the whole building.
  const sample = [];
  for (let i = 0; i < points.length; i += 4 * Math.ceil(points.length / 24000)) {
    sample.push([points[i], points[i+1], points[i+2]]);
  }
  center = [0,1,2].map(axis => {
    const sorted = sample.map(p => p[axis]).sort((a,b) => a-b);
    return sorted[Math.floor(sorted.length / 2)];
  });
  bounds = axes().slice(0,2).map(axis => {
    const sorted = sample.map(p => dot(sub(p,center),axis)).sort((a,b) => a-b);
    const trim = Math.floor(sorted.length * .008);
    const low = sorted[trim], high = sorted[sorted.length-trim-1];
    center = center.map((v,i) => v + (low+high)*.5*axis[i]);
    return high-low;
  });
  radius = Math.max(...bounds)*.5 || 1;
  const heights = sample.map(p => dot(sub(p,center),basis[1])).sort((a,b) => a-b);
  floorOffset = heights[Math.floor(heights.length*.98)];
  depth = radius * 2;
  for (let i = 0; i < points.length; i += 4) {
    depth = Math.max(depth, Math.hypot(points[i]-center[0], points[i+1]-center[1], points[i+2]-center[2]));
  }
  scene.classList.add('active');
}

function requestDraw() {
  if (!frame) frame = requestAnimationFrame(draw);
}

function line(ctx, a, b) {
  ctx.beginPath();
  ctx.moveTo(...a);
  ctx.lineTo(...b);
  ctx.stroke();
}

function draw() {
  frame = null;
  grid.clearRect(0,0,width,height);
  overlay.clearRect(0,0,width,height);
  if (gl) gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
  if (fallback) fallback.clearRect(0,0,canvas.width,canvas.height);
  if (!points) {
    const fade = grid.createLinearGradient(0, height * .32, 0, height);
    fade.addColorStop(0, '#9eabb900');
    fade.addColorStop(.85, '#9eabb91a');
    fade.addColorStop(1, '#9eabb90a');
    grid.strokeStyle = fade;
    for (let i = -height*2; i < width+height*2; i += 98) {
      line(grid, [i,0], [i+height*2,height]);
      line(grid, [i,0], [i-height*2,height]);
    }
    return;
  }
  const [right,down,forward] = axes();
  const scale = Math.min(width*.86/(bounds[0]||radius), height*.74/(bounds[1]||radius)) * zoom;
  const project = p => [width/2 + panX + scale*dot(p,right), height/2 + panY + scale*dot(p,down)];
  const size = Number($('size').value);
  if (gl) {
    const loc = name => gl.getUniformLocation(program, name);
    gl.viewport(0, 0, canvas.width, canvas.height);
    gl.uniform3fv(loc('right'), right.map(x => x*scale*2/width));
    gl.uniform3fv(loc('down'), down.map(x => -x*scale*2/height));
    gl.uniform3fv(loc('forward'), forward.map(x => x/(depth*1.01)));
    gl.uniform3fv(loc('center'), center);
    gl.uniform2f(loc('pan'), 2*panX/width, -2*panY/height);
    gl.uniform1f(loc('size'), size*dpr);
    gl.drawArrays(gl.POINTS, 0, points.length / 4);
  } else {
    fallback.setTransform(dpr,0,0,dpr,0,0);
    const stride = 4 * Math.ceil(points.length / 200000);
    for (let i = 0; i < points.length; i += stride) {
      const [x,y] = project([points[i]-center[0],points[i+1]-center[1],points[i+2]-center[2]]);
      if (x < 0 || y < 0 || x > width || y > height) continue;
      const k = i*4+12;
      fallback.fillStyle = `rgb(${colors[k]},${colors[k+1]},${colors[k+2]})`;
      fallback.fillRect(x-size/2,y-size/2,size,size);
    }
  }
  if ($('floor').ariaPressed === 'true') {
    const limit = 2*radius;
    for (let i = -20; i <= 20; i++) {
      grid.strokeStyle = i % 5 === 0 ? '#99a7b42a' : '#99a7b413';
      const x = i*radius/10, y = floorOffset;
      line(grid, project(world([x,y,-limit])), project(world([x,y,limit])));
      line(grid, project(world([-limit,y,x])), project(world([limit,y,x])));
    }
  }
  if ($('cameras').ariaPressed === 'true') {
    overlay.strokeStyle = '#ffb35bc9';
    overlay.fillStyle = '#ffca8d';
    for (const cam of cameras) {
      const from = project(sub(cam.center, center));
      const corners = cam.corners.map(p => project(sub(p, center)));
      corners.forEach((corner, i) => {
        line(overlay, from, corner);
        line(overlay, corner, corners[(i+1)%4]);
      });
      overlay.fillRect(from[0]-2, from[1]-2, 4, 4);
    }
  }
  const origin = [width-49,height-49];
  overlay.font = 'bold 11px sans-serif';
  overlay.textAlign = 'center';
  for (const [i, color] of ['#ff887d','#7ad8a4','#80b6ff'].entries()) {
    overlay.strokeStyle = overlay.fillStyle = color;
    line(overlay, origin, [origin[0]+right[i]*24,origin[1]+down[i]*24]);
    overlay.fillText('XYZ'[i], origin[0]+right[i]*34, origin[1]+down[i]*34+4);
  }
}

function resize() {
  width = Math.max(scene.clientWidth, 1);
  height = Math.max(scene.clientHeight, 1);
  dpr = Math.min(devicePixelRatio, 2);
  for (const element of [grid.canvas, canvas, overlay.canvas]) {
    element.width = width*dpr;
    element.height = height*dpr;
  }
  for (const ctx of [grid,overlay]) ctx.setTransform(dpr,0,0,dpr,0,0);
  if (frame) cancelAnimationFrame(frame);
  draw();
}
new ResizeObserver(resize).observe(scene);
resize();

function magnify(factor, x=0, y=0) {
  const next = Math.max(.02, Math.min(120,zoom*factor));
  panX = x + (panX-x)*next/zoom;
  panY = y + (panY-y)*next/zoom;
  zoom = next;
  requestDraw();
}
const pointers = new Map();
function gesture() {
  const [[x,y], [a,b]=[x,y]] = pointers.values();
  return [(x+a)/2, (y+b)/2, Math.hypot(x-a,y-b)];
}
scene.addEventListener('pointerdown', e => {
  if (!points) return;
  scene.setPointerCapture(e.pointerId);
  pointers.set(e.pointerId,[e.clientX,e.clientY]);
});
scene.addEventListener('lostpointercapture', e => pointers.delete(e.pointerId));
scene.addEventListener('pointermove', e => {
  if (!points || !pointers.has(e.pointerId)) return;
  const [x,y,dist] = gesture();
  pointers.set(e.pointerId,[e.clientX,e.clientY]);
  const [a,b,newDist] = gesture();
  if (e.shiftKey || e.buttons !== 1 || pointers.size > 1) {
    panX += a-x;
    panY += b-y;
    if (dist && newDist) magnify(newDist/dist);
  } else {
    yaw += (a-x)*.008;
    tilt((b-y)*.008);
  }
  requestDraw();
});
scene.addEventListener('contextmenu', e => e.preventDefault());
scene.addEventListener('wheel', e => {
  if (!points) return;
  e.preventDefault();
  const rect = scene.getBoundingClientRect();
  magnify(Math.exp(-e.deltaY*.0015), e.clientX-rect.x-width/2, e.clientY-rect.y-height/2);
}, {passive:false});
scene.addEventListener('keydown', e => {
  if (!points) return;
  switch (e.key.toLowerCase()) {
    case 'arrowup': tilt(-.1); break;
    case 'arrowdown': tilt(.1); break;
    case 'arrowleft': yaw -= .1; break;
    case 'arrowright': yaw += .1; break;
    case '+': case '=': magnify(1.2); break;
    case '-': magnify(1/1.2); break;
    case 'f': reset(); break;
    default: return;
  }
  e.preventDefault();
  requestDraw();
});
$('fit').onclick = reset;
$('size').oninput = requestDraw;
for (const id of ['floor','cameras']) {
  $(id).onclick = () => {
    $(id).ariaPressed = String($(id).ariaPressed !== 'true');
    requestDraw();
  };
}
