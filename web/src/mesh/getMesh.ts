import type {
  Coord3D,
  DiscreteMesh,
  GeometryMapping,
  SemanticGeometry,
} from "../data-model.ts";

/**
 * Generates a subdivided finite-element mesh from semantic points and lines,
 * preserving the bidirectional semantic->discrete mapping (`pointToNodes` and
 * `lineToElements`) so supports, masses, and design sections remain invariant
 * when `divisions` changes.
 */
export function getMesh(
  geometry: SemanticGeometry,
  divisions: number,
): DiscreteMesh {
  const nDiv = Math.max(1, Math.floor(divisions));
  const pointToNodes = new Map<number, number>();
  const lineToElements = new Map<number, number[]>();
  const nodes: Coord3D[] = [];
  const elements: [number, number][] = [];

  const sortedPointIds = [...geometry.points.keys()].sort((a, b) => a - b);
  for (const ptId of sortedPointIds) {
    const coord = geometry.points.get(ptId)!;
    pointToNodes.set(ptId, nodes.length);
    nodes.push([coord[0], coord[1], coord[2]]);
  }

  const sortedLineIds = [...geometry.lines.keys()].sort((a, b) => a - b);
  for (const lineId of sortedLineIds) {
    const [p1, p2] = geometry.lines.get(lineId)!;
    const n1 = pointToNodes.get(p1);
    const n2 = pointToNodes.get(p2);
    if (n1 === undefined || n2 === undefined) continue;

    const c1 = nodes[n1];
    const c2 = nodes[n2];
    const chain: number[] = [n1];

    for (let k = 1; k < nDiv; k++) {
      const t = k / nDiv;
      const interp: Coord3D = [
        c1[0] + t * (c2[0] - c1[0]),
        c1[1] + t * (c2[1] - c1[1]),
        c1[2] + t * (c2[2] - c1[2]),
      ];
      chain.push(nodes.length);
      nodes.push(interp);
    }
    chain.push(n2);

    const elemIndices: number[] = [];
    for (let k = 0; k < nDiv; k++) {
      const elemIdx = elements.length;
      elements.push([chain[k], chain[k + 1]]);
      elemIndices.push(elemIdx);
    }
    lineToElements.set(lineId, elemIndices);
  }

  const geometryMapping: GeometryMapping = {
    pointToNodes,
    lineToElements,
  };

  return {
    nodes,
    elements,
    geometryMapping,
  };
}
