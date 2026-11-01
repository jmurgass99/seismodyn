export type Coord3D = [number, number, number];
export type LineSegment = [number, number];
export type SupportFlags = [boolean, boolean, boolean]; // [ux, uz, ry]

export interface MemberSectionProps {
  elasticityMPa: number;
  areaCm2: number;
  inertiaCm4: number;
  densityKgM3: number;
  momentCapacityKNm: number;
}

export interface SemanticGeometry {
  points: Map<number, Coord3D>;
  lines: Map<number, LineSegment>;
}

export interface StructuralComponents {
  supports: Map<number, SupportFlags>;
  nodalMassesKg: Map<number, number>;
  sections: Map<number, MemberSectionProps>;
  divisions: number;
}

export interface GeometryMapping {
  pointToNodes: Map<number, number>;
  lineToElements: Map<number, number[]>;
}

export interface DiscreteMesh {
  nodes: Coord3D[];
  elements: [number, number][];
  geometryMapping: GeometryMapping;
}

export interface EarthquakeSimulationResult {
  engine: "wasm-local" | "fastapi-python";
  fundamentalPeriodS: number;
  times: number[];
  frames: number[][];
  topUxM: number[];
  baseShearKN: number[];
  lineUtilization: Map<number, number>;
}
