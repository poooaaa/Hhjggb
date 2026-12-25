import * as THREE from 'three';
import { mergeVertices } from 'three/addons/utils/BufferGeometryUtils.js';
import { createNoise3D } from 'simplex-noise';
import FastNoiseLite from 'fastnoise-lite';
import { Bezier } from 'bezier-js';
import { Generator, inSphere, onSphere } from 'maath/random';
import type { AsteroidBeltGenome, AuroraGenome, MoonGenome, StarfieldGenome } from './planetAlgorithm';
import { Noise3D, SeededRNG } from './prng';

function smoothstepJS(edge0: number, edge1: number, x: number): number {
  const t = THREE.MathUtils.clamp((x - edge0) / (edge1 - edge0), 0, 1);
  return t * t * (3 - 2 * t);
}

export function buildProceduralMoonGeometry(moon: MoonGenome, detail = 38): THREE.BufferGeometry {
  const geo = new THREE.SphereGeometry(moon.radius, detail, Math.floor(detail * 0.8));
  const rng = new SeededRNG(moon.seed);
  const simplex = createNoise3D(() => rng.next());
  const fnl = new FastNoiseLite(moon.seed & 0x7fffffff);
  fnl.SetNoiseType(FastNoiseLite.NoiseType.OpenSimplex2S);
  fnl.SetFractalType(FastNoiseLite.FractalType.FBm);
  fnl.SetFractalOctaves(4);
  fnl.SetFrequency(0.85);

  const vorNoise = new Noise3D(moon.seed + 77);
  const pos = geo.attributes.position as THREE.BufferAttribute;
  const v = new THREE.Vector3();

  for (let i = 0; i < pos.count; i++) {
    v.fromBufferAttribute(pos, i);
    const len = v.length();
    if (len === 0) continue;
    const nx = v.x / len;
    const ny = v.y / len;
    const nz = v.z / len;

    const sx = nx * moon.noiseScale + moon.noiseOffset[0] * 0.08;
    const sy = ny * moon.noiseScale + moon.noiseOffset[1] * 0.08;
    const sz = nz * moon.noiseScale + moon.noiseOffset[2] * 0.08;

    const baseFbm = fnl.GetNoise(sx, sy, sz);
    const ridgeSample = 1 - Math.abs(simplex(sx * 1.35, sy * 1.35, sz * 1.35));
    const vor = vorNoise.voronoi(nx * (2.4 + moon.craterScaleMix * 1.2) + moon.seed * 0.001, ny * 2.6, nz * 2.6);

    // Smooth bowl + uplifted rim crest + optional central rebound peak!
    const bowl = smoothstepJS(0.08, 0.34, vor.f1);
    const rim = Math.exp(-Math.pow((vor.f1 - 0.35) * 8.5, 2)) * 0.24;
    const peak = Math.exp(-Math.pow(vor.f1 * 11.0, 2)) * 0.16 * moon.craterComplexity;
    const crater = ((bowl - 1) * 0.38 + rim + peak) * moon.craterDensity;

    const reliefScale = 1 - moon.smoothnessFactor * 0.45;
    const disp =
      1 +
      moon.displacementAmp *
        (baseFbm * 0.52 * reliefScale + (ridgeSample * ridgeSample - 0.4) * moon.ridgeWeight * 0.38 + crater * 0.68);
    v.multiplyScalar(disp);
    v.y *= 1 - moon.oblateness;
    pos.setXYZ(i, v.x, v.y, v.z);
  }

  geo.computeVertexNormals();
  return geo;
}

export function buildProceduralRockGeometry(seed: number, detail = 3): THREE.BufferGeometry {
  const rng = new SeededRNG(seed);
  const simplex = createNoise3D(() => rng.next());

  const fnlWarp = new FastNoiseLite((seed ^ 0x45d9f3b) & 0x7fffffff);
  fnlWarp.SetNoiseType(FastNoiseLite.NoiseType.OpenSimplex2);
  fnlWarp.SetFractalType(FastNoiseLite.FractalType.FBm);
  fnlWarp.SetFractalOctaves(2);
  fnlWarp.SetFrequency(0.85);

  const fnlBase = new FastNoiseLite(seed & 0x7fffffff);
  fnlBase.SetNoiseType(FastNoiseLite.NoiseType.OpenSimplex2S);
  fnlBase.SetFractalType(FastNoiseLite.FractalType.FBm);
  fnlBase.SetFractalOctaves(3);
  fnlBase.SetFrequency(0.95);

  const vorNoise = new Noise3D(seed + 19);

  // Merge Icosahedron vertices BEFORE displacing so computeVertexNormals yields silky-smooth shading!
  const rawGeo = new THREE.IcosahedronGeometry(1, detail);
  rawGeo.deleteAttribute('normal');
  const geo = mergeVertices(rawGeo, 1e-4);
  rawGeo.dispose();

  const pos = geo.attributes.position as THREE.BufferAttribute;
  const uv = geo.attributes.uv as THREE.BufferAttribute | undefined;
  const v = new THREE.Vector3();

  const sx = rng.range(0.74, 1.3);
  const sy = rng.range(0.62, 1.14);
  const sz = rng.range(0.7, 1.28);
  const noiseFreq = rng.range(0.9, 1.55);
  const craterDepth = rng.range(0.1, 0.24);
  const ox = rng.range(-10, 10);
  const oy = rng.range(-10, 10);
  const oz = rng.range(-10, 10);

  for (let i = 0; i < pos.count; i++) {
    v.fromBufferAttribute(pos, i);
    const len = v.length();
    if (len === 0) continue;
    const nx = v.x / len;
    const ny = v.y / len;
    const nz = v.z / len;

    const px = nx * noiseFreq + ox;
    const py = ny * noiseFreq + oy;
    const pz = nz * noiseFreq + oz;
    const wx = fnlWarp.GetNoise(px, py, pz) * 0.42;
    const wy = fnlWarp.GetNoise(px + 31.7, py - 19.3, pz + 11.1) * 0.42;
    const wz = fnlWarp.GetNoise(px - 23.1, py + 41.9, pz - 17.5) * 0.42;

    const macro = fnlBase.GetNoise(px + wx, py + wy, pz + wz);
    const micro = simplex(nx * 2.4 + ox, ny * 2.4 + oy, nz * 2.4 + oz) * 0.08;
    const vor = vorNoise.voronoi(nx * 1.75 + ox * 0.35, ny * 1.75 + oy * 0.35, nz * 1.75 + oz * 0.35);

    // Smooth rounded crater scoops instead of hard step cuts!
    const smoothCrater = (smoothstepJS(0.06, 0.36, vor.f1) - 1) * craterDepth;
    const softRidge = Math.sin(smoothstepJS(0.1, 0.7, vor.f2 - vor.f1) * Math.PI * 0.5) * 0.06;

    const r = Math.max(0.56, 1 + macro * 0.26 + micro + smoothCrater + softRidge);
    pos.setXYZ(i, nx * sx * r, ny * sy * r, nz * sz * r);

    // Clean seamless spherical UVs so rock albedo & bump textures wrap cleanly!
    if (uv) {
      uv.setXY(i, 0.5 + Math.atan2(nz, nx) / (Math.PI * 2), 0.5 - Math.asin(THREE.MathUtils.clamp(ny, -1, 1)) / Math.PI);
    }
  }

  geo.computeVertexNormals();
  return geo;
}

export function buildRockArchetypes(belt: AsteroidBeltGenome, baseSeed: number): THREE.BufferGeometry[] {
  const rng = new SeededRNG(baseSeed).fork('rock-archetypes');
  const geos: THREE.BufferGeometry[] = [];
  for (let i = 0; i < belt.archetypeCount; i++) {
    geos.push(buildProceduralRockGeometry(Math.floor(rng.next() * 0xffffffff), 3));
  }
  return geos;
}

export function buildOrbitLineGeometry(
  semiMajor: number,
  eccentricity: number,
  segments = 96,
): THREE.BufferGeometry {
  const semiMinor = semiMajor * Math.sqrt(Math.max(0.05, 1 - eccentricity * eccentricity));
  const focalOffset = semiMajor * eccentricity;
  const pts: number[] = [];
  for (let i = 0; i <= segments; i++) {
    const t = (i / segments) * Math.PI * 2;
    pts.push(Math.cos(t) * semiMajor - focalOffset, 0, Math.sin(t) * semiMinor);
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(pts, 3));
  return geo;
}

/**
 * Builds an uneven, realistic starfield with optional galactic plane band,
 * blazing Galactic Core (pusat galaksi), tight star clusters, and quiet cosmic voids.
 */
export function buildStarfieldGeometry(
  seed: number,
  starfield: StarfieldGenome,
  scale = 1,
): THREE.BufferGeometry {
  const rng = new SeededRNG(seed).fork('starfield-uneven');
  const count = Math.max(280, Math.floor(starfield.count * scale));
  const positions = new Float32Array(count * 3);
  const colors = new Float32Array(count * 3);

  const starPal = [
    new THREE.Color('#c8dcff'),
    new THREE.Color('#f4f7ff'),
    new THREE.Color('#fff1d6'),
    new THREE.Color('#ffd3a8'),
    new THREE.Color('#a8c4ff'),
    new THREE.Color('#ffd9e8'),
  ];
  const coreTint = new THREE.Color(starfield.coreColor);

  // Align starfield band plane with sky dome Galactic Band!
  const bandQuat = new THREE.Quaternion().setFromEuler(
    new THREE.Euler(starfield.bandTilt[0], starfield.bandTilt[1], starfield.bandTilt[2]),
  );
  const coreDir = new THREE.Vector3(...starfield.coreDir).normalize();

  // Generate tight star cluster centers uniformly distributed on sphere via maath/random
  const maathGen = new Generator(String(seed));
  const clusterRaw = new Float32Array(Math.max(1, starfield.clusterCount) * 3);
  onSphere(clusterRaw, { radius: 1 }, maathGen);
  const clusters: THREE.Vector3[] = [];
  for (let c = 0; c < starfield.clusterCount; c++) {
    clusters.push(
      new THREE.Vector3(clusterRaw[c * 3], clusterRaw[c * 3 + 1], clusterRaw[c * 3 + 2]).normalize(),
    );
  }
  const voidVec = new Float32Array(3);
  onSphere(voidVec, { radius: 1 }, maathGen);
  const voidDir = new THREE.Vector3(voidVec[0], voidVec[1], voidVec[2]).normalize();

  // Pre-generate Gaussian spherical offset cloud via maath/random inSphere
  const coreScatter = new Float32Array(count * 3);
  inSphere(coreScatter, { radius: 0.34 }, maathGen);

  const tmp = new THREE.Vector3();
  const colTmp = new THREE.Color();
  for (let i = 0; i < count; i++) {
    const r = rng.range(92, 238);
    const roll = rng.next();
    let isCoreStar = false;

    if (starfield.isGalacticCore && roll < 0.28) {
      // Dense dazzling Galactic Core halo!
      isCoreStar = true;
      tmp
        .copy(coreDir)
        .add(new THREE.Vector3(coreScatter[i * 3], coreScatter[i * 3 + 1], coreScatter[i * 3 + 2]))
        .normalize();
    } else if (clusters.length > 0 && roll < 0.24 + (starfield.isGalacticCore ? 0.16 : 0)) {
      const c = rng.pick(clusters);
      tmp
        .copy(c)
        .add(
          new THREE.Vector3(
            coreScatter[i * 3] * 0.32,
            coreScatter[i * 3 + 1] * 0.32,
            coreScatter[i * 3 + 2] * 0.32,
          ),
        )
        .normalize();
    } else if (roll < 0.24 + (starfield.isGalacticCore ? 0.16 : 0) + starfield.bandStrength * 0.44) {
      const th = rng.range(0, Math.PI * 2);
      const lat = rng.gaussian(0, 0.14 + (1 - starfield.bandStrength) * 0.2);
      tmp.set(Math.cos(lat) * Math.cos(th), Math.sin(lat), Math.cos(lat) * Math.sin(th)).applyQuaternion(bandQuat);
    } else {
      let attempts = 0;
      do {
        const th = rng.range(0, Math.PI * 2);
        const ph = Math.acos(rng.range(-1, 1));
        tmp.set(Math.sin(ph) * Math.cos(th), Math.cos(ph), Math.sin(ph) * Math.sin(th));
        attempts++;
      } while (attempts < 3 && tmp.dot(voidDir) > 0.72 && rng.chance(starfield.voidStrength));
    }

    positions[i * 3] = tmp.x * r;
    positions[i * 3 + 1] = tmp.y * r;
    positions[i * 3 + 2] = tmp.z * r;

    colTmp.copy(rng.pick(starPal));
    if (isCoreStar) colTmp.lerp(coreTint, 0.45);
    const lum = rng.weighted([
      { value: rng.range(0.18, 0.44), weight: 0.7 },
      { value: rng.range(0.52, 0.8), weight: 0.22 },
      { value: rng.range(0.88, 1.0), weight: 0.08 },
    ]);
    colors[i * 3] = colTmp.r * lum;
    colors[i * 3 + 1] = colTmp.g * lum;
    colors[i * 3 + 2] = colTmp.b * lum;
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geo.setAttribute('color', new THREE.BufferAttribute(colors, 3));
  return geo;
}

/** Builds floating near-field cosmic dust motes for depth parallax scrolling. */
export function buildCosmicDustGeometry(
  seed: number,
  count: number,
  outerRadius: number,
): THREE.BufferGeometry {
  const rng = new SeededRNG(seed).fork('cosmic-dust');
  const gen = new Generator(String(seed ^ 0x517cc1b7));
  const span = Math.max(22, outerRadius * 2.2);
  const positions = new Float32Array(count * 3);
  inSphere(positions, { radius: span * 1.15 }, gen);
  const colors = new Float32Array(count * 3);

  for (let i = 0; i < count; i++) {
    positions[i * 3 + 1] *= 0.65;
    // Keep inner volume around planet clear for crystal-clear focal view
    const px = positions[i * 3];
    const py = positions[i * 3 + 1];
    const pz = positions[i * 3 + 2];
    const dist = Math.hypot(px, py, pz);
    if (dist < span * 0.22 && dist > 0.0001) {
      const push = (span * rng.range(0.24, 0.75)) / dist;
      positions[i * 3] *= push;
      positions[i * 3 + 1] *= push;
      positions[i * 3 + 2] *= push;
    }

    const lum = rng.range(0.32, 0.95);
    colors[i * 3] = lum;
    colors[i * 3 + 1] = lum;
    colors[i * 3 + 2] = lum;
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geo.setAttribute('color', new THREE.BufferAttribute(colors, 3));
  return geo;
}

/**
 * Builds a flowing, softly curved volumetric ribbon geometry for Comet ion & dust tails.
 * Extends from origin (0,0,0) along +Z with gentle parabolic flare & curve.
 */
export function buildCometRibbonGeometry(
  length: number,
  startWidth: number,
  endWidth: number,
  curveAmount = 0,
  segments = 28,
): THREE.BufferGeometry {
  const positions: number[] = [];
  const uvs: number[] = [];
  const indices: number[] = [];

  // Smooth aerodynamic cubic Bézier spine via bezier-js (tangent along +Z at nucleus, sweeping curved dust tail)
  const tailSpine = new Bezier(
    0,
    0,
    0,
    length * 0.34,
    curveAmount * length * 0.09,
    length * 0.72,
    curveAmount * length * 0.28,
    length,
  );

  for (let i = 0; i <= segments; i++) {
    const t = i / segments;
    const pt = tailSpine.get(t);
    const nrm = tailSpine.normal(t);
    const halfW = (startWidth + (endWidth - startWidth) * Math.pow(t, 0.78)) * 0.5;
    const nx = nrm.x;
    const nz = nrm.y;

    positions.push(pt.x - nx * halfW, 0, pt.y - nz * halfW);
    uvs.push(0, t);

    positions.push(pt.x + nx * halfW, 0, pt.y + nz * halfW);
    uvs.push(1, t);

    if (i < segments) {
      const a = i * 2;
      const b = a + 1;
      const c = a + 2;
      const d = a + 3;
      indices.push(a, c, b, b, c, d);
    }
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geo.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
  geo.setIndex(indices);
  geo.computeVertexNormals();
  return geo;
}

/**
 * Builds a seamless 3D volumetric flared tube plume along a cubic Bézier spline via bezier-js.
 * Looks lush and continuous from ANY viewing angle with zero flat paper-strip seams or X-ribbon forks!
 */
export function buildCometVolumetricTailGeometry(
  length: number,
  startRadius: number,
  endRadius: number,
  curveAmount = 0,
  lengthSegments = 30,
  radialSegments = 12,
): THREE.BufferGeometry {
  const positions: number[] = [];
  const uvs: number[] = [];
  const indices: number[] = [];

  const tailSpine = new Bezier(
    0,
    0,
    0,
    length * 0.32,
    curveAmount * length * 0.09,
    length * 0.72,
    curveAmount * length * 0.28,
    length,
  );

  for (let i = 0; i <= lengthSegments; i++) {
    const t = i / lengthSegments;
    const pt = tailSpine.get(t);
    const nrm = tailSpine.normal(t); // in XZ plane, perpendicular to spine tangent
    const rad = startRadius + (endRadius - startRadius) * Math.pow(t, 0.72);
    for (let j = 0; j <= radialSegments; j++) {
      const u = j / radialSegments;
      const phi = u * Math.PI * 2;
      const cosP = Math.cos(phi);
      const sinP = Math.sin(phi);
      positions.push(
        pt.x + nrm.x * cosP * rad,
        sinP * rad * 0.78,
        pt.y + nrm.y * cosP * rad,
      );
      uvs.push(u, t);
    }
  }

  const stride = radialSegments + 1;
  for (let i = 0; i < lengthSegments; i++) {
    for (let j = 0; j < radialSegments; j++) {
      const a = i * stride + j;
      const b = a + 1;
      const c = a + stride;
      const d = c + 1;
      indices.push(a, c, b, b, c, d);
    }
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geo.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
  geo.setIndex(indices);
  geo.computeVertexNormals();
  return geo;
}

/** Builds scattered sparkling icy dust specks trailing behind a cubic Bézier comet head. */
export function buildCometSparklesGeometry(
  seed: number,
  count: number,
  length: number,
  spread: number,
  curveAmount = 0,
): THREE.BufferGeometry {
  const rng = new SeededRNG(seed).fork('comet-sparkles');
  const tailSpine = new Bezier(
    0,
    0,
    0,
    length * 0.34,
    curveAmount * length * 0.09,
    length * 0.72,
    curveAmount * length * 0.26,
    length * 0.94,
  );
  const positions = new Float32Array(count * 3);
  for (let i = 0; i < count; i++) {
    const t = Math.pow(rng.next(), 1.35);
    const pt = tailSpine.get(t);
    const rad = (0.04 + t * spread) * rng.range(0.2, 1.0);
    const ang = rng.range(0, Math.PI * 2);
    positions[i * 3] = pt.x + Math.cos(ang) * rad;
    positions[i * 3 + 1] = Math.sin(ang) * rad * 0.6;
    positions[i * 3 + 2] = pt.y;
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  return geo;
}

/**
 * Builds unconstrained organic Aurora curtain geometry hugging a planet shell.
 * Supports ANY latitude (equator, mid-latitude, polar, diagonal), ANY arcSpan,
 * ANY heightScale, and silky dual-layer volumetric offsets.
 */
export function buildAuroraMeshGeometry(
  planetRadius: number,
  oblateness: number,
  aurora: AuroraGenome,
  hemisphere: 1 | -1,
  layerScale = 1.0,
  seedOffset = 0,
): THREE.BufferGeometry {
  const positions: number[] = [];
  const uvs: number[] = [];
  const indices: number[] = [];

  const isSpiral = aurora.shape === 'spiral';
  const isRibbon = aurora.shape === 'ribbon';
  const s = aurora.seed + seedOffset;
  const arcSegments = isSpiral ? 112 : isRibbon ? 88 : 96;
  const maxTheta = THREE.MathUtils.clamp(aurora.arcSpan, Math.PI * 0.45, Math.PI * 2.5);
  const heightRatio = planetRadius * aurora.heightScale * (layerScale > 1.0 ? 1.18 : 1.0);

  // Map latitudeOffset from [-1.0..1.0] smoothly into globe latitude [-0.15..1.38] rad
  // (0 -> polar ~1.02 rad, -0.9 -> equator ~0.08 rad, +0.5 -> mid-latitude!)
  const anchorLat = THREE.MathUtils.clamp(1.0 + aurora.latitudeOffset * 0.94, 0.06, 1.38);

  for (let i = 0; i <= arcSegments; i++) {
    const u = i / arcSegments;
    const theta = u * maxTheta + s * 0.37;

    let baseLat = anchorLat;
    if (isSpiral) {
      baseLat = anchorLat - 0.24 + u * 0.56;
    } else if (isRibbon) {
      baseLat = anchorLat + Math.sin(u * Math.PI * 2.2 + s) * aurora.waveAmp;
    } else if (aurora.shape === 'arcs') {
      baseLat =
        anchorLat +
        Math.sin(theta * 2.8 + s) * (aurora.waveAmp * 0.7) +
        Math.cos(theta * 5.2 - s * 0.7) * (aurora.waveAmp * 0.35);
    } else {
      baseLat = anchorLat + Math.sin(theta * 1.9 + s) * (aurora.waveAmp * 0.85);
    }

    const wave =
      Math.sin(theta * aurora.waveFreq + s) * (aurora.waveAmp * 0.28) +
      Math.cos(theta * (aurora.waveFreq * 1.73) - s * 1.19) * (aurora.waveAmp * 0.14);
    const lat = THREE.MathUtils.clamp(baseLat + wave, -0.95, 1.44);
    const phi = Math.PI * 0.5 - lat; // polar angle from +Y

    const rInner = planetRadius * (1.02 * layerScale);
    // Gentle organic curtain height modulation
    const hMod =
      0.72 +
      0.32 * Math.sin(theta * 2.6 + s) +
      0.16 * Math.cos(theta * 5.4 - s * 1.4);
    const rOuter = rInner + heightRatio * Math.max(0.32, hMod);

    const sinP = Math.sin(phi);
    const cosP = Math.cos(phi) * hemisphere * (1 - oblateness);
    const cosT = Math.cos(theta);
    const sinT = Math.sin(theta);

    // Subtle radial magnetic ripple so curtains curve naturally in 3D space
    const ripple =
      Math.sin(theta * (aurora.waveFreq * 1.35) + s * 1.7) * planetRadius * 0.018;

    positions.push(
      sinP * cosT * (rInner + ripple),
      cosP * (rInner + ripple),
      sinP * sinT * (rInner + ripple),
    );
    uvs.push(u, 0);
    positions.push(
      sinP * cosT * (rOuter + ripple * 1.35),
      cosP * (rOuter + ripple * 1.35),
      sinP * sinT * (rOuter + ripple * 1.35),
    );
    uvs.push(u, 1);

    if (i < arcSegments) {
      const a = i * 2;
      const b = a + 1;
      const c = a + 2;
      const d = a + 3;
      indices.push(a, c, b, b, c, d);
    }
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geo.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
  geo.setIndex(indices);
  geo.computeVertexNormals();
  return geo;
}
