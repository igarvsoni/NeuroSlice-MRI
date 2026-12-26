// Orthographic triangle rasterization with a depth buffer and vertex lighting.
// No external viewer, GPU or remote resources required.
export function prepareSurface(meshes) {
  const min = [Infinity, Infinity, Infinity], max = [-Infinity, -Infinity, -Infinity];
  for (const {vertices} of meshes) {
    for (let i = 0; i < vertices.length; i++) {
      const axis = i % 3;
      min[axis] = Math.min(min[axis], vertices[i]);
      max[axis] = Math.max(max[axis], vertices[i]);
    }
  }
  const origin = min.map((v, i) => (v + max[i]) / 2);
  let radius = 1;
  for (const mesh of meshes) {
    mesh.screen = new Float32Array(mesh.vertices.length / 3 * 4);
    for (let i = 0; i < mesh.vertices.length; i += 3) {
      const position = origin.map((v, j) => mesh.vertices[i + j] -= v);
      radius = Math.max(radius, Math.hypot(...position));
    }
  }
  return {meshes, radius};
}

export function render(canvas, model, angle, layers, colors) {
  const width = canvas.width, height = canvas.height;
  const depth = new Float32Array(width * height).fill(-Infinity);
  const ctx = canvas.getContext('2d');
  const frame = ctx.createImageData(width, height);
  const scale = Math.min(width, height) * .455 / model.radius;
  const c = Math.cos(angle[0]), s = Math.sin(angle[0]);
  const a = Math.cos(angle[1]), b = Math.sin(angle[1]);
  for (const {vertices, faces, normals, screen, label} of model.meshes) {
    if (!layers[label]) continue;
    const rgb = colors[label];
    for (let i = 0, j = 0; i < vertices.length; i += 3, j += 4) {
      const x = vertices[i], y = vertices[i+1], z = vertices[i+2];
      const ny = normals[i]*s - normals[i+1]*c;
      const nz = ny*a + normals[i+2]*b;
      const illumination = (normals[i]*c + normals[i+1]*s)*-.35 + nz*.64 + (normals[i+2]*a - ny*b)*.68;
      screen[j] = (x*c + y*s)*scale + width/2;
      screen[j+1] = ((x*s - y*c)*b - z*a)*scale + height/2;
      screen[j+2] = (x*s - y*c)*a + z*b;
      screen[j+3] = .32 + Math.max(0, illumination)*.75;
    }
    for (let i = 0; i < faces.length; i += 3) {
      const A = faces[i]*4, B = faces[i+1]*4, C = faces[i+2]*4;
      const x = screen[A], y = screen[A+1];
      const bx = screen[B]-x, by = screen[B+1]-y, cx = screen[C]-x, cy = screen[C+1]-y;
      const d = bx*cy - by*cx;
      if (!d) continue;
      const xmin = Math.max(0, Math.ceil(x + Math.min(0,bx,cx)));
      const ymin = Math.max(0, Math.ceil(y + Math.min(0,by,cy)));
      const xmax = Math.min(width-1, Math.floor(x + Math.max(0,bx,cx)));
      const ymax = Math.min(height-1, Math.floor(y + Math.max(0,by,cy)));
      for (let py = ymin; py <= ymax; py++) {
        for (let px = xmin; px <= xmax; px++) {
          const v = ((px-x)*cy - (py-y)*cx)/d;
          const w = ((py-y)*bx - (px-x)*by)/d;
          const u = 1-v-w;
          if (Math.min(u,v,w) < -.00001) continue;
          const z = screen[A+2]*u + screen[B+2]*v + screen[C+2]*w;
          const idx = py*width + px;
          if (z <= depth[idx]) continue;
          depth[idx] = z;
          const light = u*screen[A+3]+v*screen[B+3]+w*screen[C+3];
          for (let k = 0; k < 3; k++) frame.data[idx*4+k] = rgb[k]*light;
          frame.data[idx*4+3] = 255;
        }
      }
    }
  }
  ctx.putImageData(frame, 0, 0);
}
