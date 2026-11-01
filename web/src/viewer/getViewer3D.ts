import * as THREE from "three";
import van, { type State } from "vanjs-core";
import type { DiscreteMesh, StructuralComponents } from "../data-model";

export function getViewer3D({
  mesh,
  components,
  currentPositions,
  lineUtilization,
  deformationScale,
}: {
  mesh: State<DiscreteMesh>;
  components: State<StructuralComponents>;
  currentPositions: State<number[]>;
  lineUtilization: State<Map<number, number>>;
  deformationScale: State<number>;
}): HTMLElement {
  const container = document.createElement("div");
  container.className = "sd-viewer";

  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(45, 1, 0.1, 500);
  camera.position.set(5, -18, 5.5);
  camera.up.set(0, 0, 1);
  camera.lookAt(5, 0, 4.5);

  const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  container.appendChild(renderer.domElement);

  const grid = new THREE.GridHelper(20, 20, 0x334155, 0x1e293b);
  grid.rotation.x = Math.PI / 2;
  grid.position.set(5, 0, 0);
  scene.add(grid);

  const frameGroup = new THREE.Group();
  scene.add(frameGroup);

  function utilizationColor(u: number): THREE.Color {
    const t = Math.min(Math.max(u, 0), 1);
    if (t < 0.5) {
      return new THREE.Color().setHSL(0.55 - t * 0.4, 0.9, 0.55);
    }
    return new THREE.Color().setHSL(0.35 - (t - 0.5) * 0.7, 0.92, 0.55);
  }

  van.derive(() => {
    while (frameGroup.children.length > 0) {
      frameGroup.remove(frameGroup.children[0]);
    }

    const m = mesh.val;
    const pos = currentPositions.val;
    const scale = deformationScale.val;
    const utilMap = lineUtilization.val;
    const comps = components.val;

    if (!m.nodes.length || !m.elements.length) return;

    // Undeformed reference wireframe
    const refPts: THREE.Vector3[] = [];
    for (const [na, nb] of m.elements) {
      const ca = m.nodes[na];
      const cb = m.nodes[nb];
      refPts.push(new THREE.Vector3(ca[0], ca[1], ca[2]));
      refPts.push(new THREE.Vector3(cb[0], cb[1], cb[2]));
    }
    const refGeom = new THREE.BufferGeometry().setFromPoints(refPts);
    const refMat = new THREE.LineBasicMaterial({
      color: 0x475569,
      transparent: true,
      opacity: 0.4,
    });
    frameGroup.add(new THREE.LineSegments(refGeom, refMat));

    // Deformed coordinates with amplification
    const defCoords = m.nodes.map((orig, i) => {
      if (pos.length >= (i + 1) * 3) {
        const dx = pos[3 * i] - orig[0];
        const dy = pos[3 * i + 1] - orig[1];
        const dz = pos[3 * i + 2] - orig[2];
        return new THREE.Vector3(
          orig[0] + dx * scale,
          orig[1] + dy * scale,
          orig[2] + dz * scale,
        );
      }
      return new THREE.Vector3(orig[0], orig[1], orig[2]);
    });

    // Draw elements grouped by semantic line via lineToElements
    for (const [lineId, elemIndices] of m.geometryMapping.lineToElements.entries()) {
      const u = utilMap.get(lineId) ?? 0.15;
      const color = utilizationColor(u);
      const pts: THREE.Vector3[] = [];
      for (const eIdx of elemIndices) {
        const [na, nb] = m.elements[eIdx];
        pts.push(defCoords[na], defCoords[nb]);
      }
      const geom = new THREE.BufferGeometry().setFromPoints(pts);
      const mat = new THREE.LineBasicMaterial({ color, linewidth: 2 });
      frameGroup.add(new THREE.LineSegments(geom, mat));
    }

    // Subdivided mesh node markers
    const nodeGeom = new THREE.SphereGeometry(0.08, 10, 10);
    const nodeMat = new THREE.MeshBasicMaterial({ color: 0x38bdf8 });
    for (const v of defCoords) {
      const sp = new THREE.Mesh(nodeGeom, nodeMat);
      sp.position.copy(v);
      frameGroup.add(sp);
    }

    // Supports mapped via pointToNodes
    const suppGeom = new THREE.ConeGeometry(0.28, 0.38, 4);
    const suppMat = new THREE.MeshBasicMaterial({ color: 0xf43f5e, wireframe: true });
    for (const ptId of comps.supports.keys()) {
      const nIdx = m.geometryMapping.pointToNodes.get(ptId);
      if (nIdx !== undefined && defCoords[nIdx]) {
        const cone = new THREE.Mesh(suppGeom, suppMat);
        cone.rotation.x = Math.PI / 2;
        cone.position.copy(defCoords[nIdx]);
        cone.position.z -= 0.2;
        frameGroup.add(cone);
      }
    }

    // Floor masses mapped via pointToNodes
    const massGeom = new THREE.SphereGeometry(0.22, 16, 16);
    const massMat = new THREE.MeshBasicMaterial({ color: 0xfacc15 });
    for (const [ptId, massKg] of comps.nodalMassesKg.entries()) {
      if (massKg <= 0) continue;
      const nIdx = m.geometryMapping.pointToNodes.get(ptId);
      if (nIdx !== undefined && defCoords[nIdx]) {
        const sp = new THREE.Mesh(massGeom, massMat);
        sp.position.copy(defCoords[nIdx]);
        frameGroup.add(sp);
      }
    }

    renderer.render(scene, camera);
  });

  // Simple mouse drag orbit around frame center
  let isDown = false;
  let prevX = 0;
  let prevY = 0;
  let azimuth = -Math.PI / 2;
  let elevation = 0.08;
  let radius = 18.5;
  const target = new THREE.Vector3(5, 0, 4.5);

  function updateCamera() {
    camera.position.set(
      target.x + radius * Math.cos(elevation) * Math.cos(azimuth),
      target.y + radius * Math.cos(elevation) * Math.sin(azimuth),
      target.z + radius * Math.sin(elevation),
    );
    camera.lookAt(target);
    renderer.render(scene, camera);
  }

  container.addEventListener("pointerdown", (e) => {
    isDown = true;
    prevX = e.clientX;
    prevY = e.clientY;
  });
  window.addEventListener("pointerup", () => (isDown = false));
  window.addEventListener("pointermove", (e) => {
    if (!isDown) return;
    azimuth -= (e.clientX - prevX) * 0.008;
    elevation = Math.max(-1.2, Math.min(1.2, elevation + (e.clientY - prevY) * 0.006));
    prevX = e.clientX;
    prevY = e.clientY;
    updateCamera();
  });
  container.addEventListener("wheel", (e) => {
    e.preventDefault();
    radius = Math.max(6, Math.min(45, radius + e.deltaY * 0.01));
    updateCamera();
  });

  const ro = new ResizeObserver(() => {
    const w = container.clientWidth || 800;
    const h = container.clientHeight || 600;
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
    renderer.setSize(w, h);
    renderer.render(scene, camera);
  });
  ro.observe(container);

  return container;
}
