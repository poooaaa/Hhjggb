import * as THREE from 'three';
import { createNoise4D } from 'simplex-noise';
import FastNoiseLite from 'fastnoise-lite';
import type {
  AuroraGenome,
  DistantBodySpec,
  MoonGenome,
  PlanetGenome,
} from './planetAlgorithm';
import { SeededRNG } from './prng';

// Fast WebGL1-safe 3D simplex noise (runs ONCE during cubemap/galaxy bakes on load!)
const GLSL_NOISE_LIB = /* glsl */ `
vec3 mod289(vec3 x) { return x - floor(x * (1.0 / 289.0)) * 289.0; }
vec4 mod289(vec4 x) { return x - floor(x * (1.0 / 289.0)) * 289.0; }
vec4 permute(vec4 x) { return mod289(((x * 34.0) + 1.0) * x); }
vec4 taylorInvSqrt(vec4 r) { return 1.79284291400159 - 0.85373472095314 * r; }

float snoise(vec3 v) {
  const vec2 C = vec2(1.0 / 6.0, 1.0 / 3.0);
  const vec4 D = vec4(0.0, 0.5, 1.0, 2.0);
  vec3 i = floor(v + dot(v, C.yyy));
  vec3 x0 = v - i + dot(i, C.xxx);
  vec3 g = step(x0.yzx, x0.xyz);
  vec3 l = 1.0 - g;
  vec3 i1 = min(g.xyz, l.zxy);
  vec3 i2 = max(g.xyz, l.zxy);
  vec3 x1 = x0 - i1 + C.xxx;
  vec3 x2 = x0 - i2 + C.yyy;
  vec3 x3 = x0 - D.yyy;
  i = mod289(i);
  vec4 p = permute(permute(permute(
             i.z + vec4(0.0, i1.z, i2.z, 1.0))
           + i.y + vec4(0.0, i1.y, i2.y, 1.0))
           + i.x + vec4(0.0, i1.x, i2.x, 1.0));
  float n_ = 0.142857142857;
  vec3 ns = n_ * D.wyz - D.xzx;
  vec4 j = p - 49.0 * floor(p * ns.z * ns.z);
  vec4 x_ = floor(j * ns.z);
  vec4 y_ = floor(j - 7.0 * x_);
  vec4 x = x_ * ns.x + ns.yyyy;
  vec4 y = y_ * ns.x + ns.yyyy;
  vec4 h = 1.0 - abs(x) - abs(y);
  vec4 b0 = vec4(x.xy, y.xy);
  vec4 b1 = vec4(x.zw, y.zw);
  vec4 s0 = floor(b0) * 2.0 + 1.0;
  vec4 s1 = floor(b1) * 2.0 + 1.0;
  vec4 sh = -step(h, vec4(0.0));
  vec4 a0 = b0.xzyw + s0.xzyw * sh.xxyy;
  vec4 a1 = b1.xzyw + s1.xzyw * sh.zzww;
  vec3 p0 = vec3(a0.xy, h.x);
  vec3 p1 = vec3(a0.zw, h.y);
  vec3 p2 = vec3(a1.xy, h.z);
  vec3 p3 = vec3(a1.zw, h.w);
  vec4 norm = taylorInvSqrt(vec4(dot(p0, p0), dot(p1, p1), dot(p2, p2), dot(p3, p3)));
  p0 *= norm.x;
  p1 *= norm.y;
  p2 *= norm.z;
  p3 *= norm.w;
  vec4 m = max(0.6 - vec4(dot(x0, x0), dot(x1, x1), dot(x2, x2), dot(x3, x3)), 0.0);
  m = m * m;
  return 42.0 * dot(m * m, vec4(dot(p0, x0), dot(p1, x1), dot(p2, x2), dot(p3, x3)));
}

float fbm5(vec3 p) {
  float value = 0.0;
  float amp = 0.5;
  float freq = 1.0;
  for (int i = 0; i < 5; i++) {
    value += amp * snoise(p * freq);
    freq *= 2.07;
    amp *= 0.5;
  }
  return value;
}

float fbm3(vec3 p) {
  float value = 0.0;
  float amp = 0.55;
  float freq = 1.0;
  for (int i = 0; i < 3; i++) {
    value += amp * snoise(p * freq);
    freq *= 2.12;
    amp *= 0.48;
  }
  return value;
}

float ridgedFbm(vec3 p) {
  float value = 0.0;
  float amp = 0.55;
  float freq = 1.0;
  float weight = 1.0;
  for (int i = 0; i < 4; i++) {
    float n = 1.0 - abs(snoise(p * freq));
    n = n * n * weight;
    weight = clamp(n * 1.8, 0.25, 1.0);
    value += n * amp;
    freq *= 2.15;
    amp *= 0.48;
  }
  return value;
}

vec3 hash33(vec3 p) {
  p = vec3(
    dot(p, vec3(127.1, 311.7, 74.7)),
    dot(p, vec3(269.5, 183.3, 246.1)),
    dot(p, vec3(113.5, 271.9, 124.6))
  );
  return fract(sin(p) * 43758.5453123);
}

float craterField(vec3 p) {
  vec3 i = floor(p);
  vec3 f = fract(p);
  float minD = 1.5;
  for (int x = -1; x <= 1; x++) {
    for (int y = -1; y <= 1; y++) {
      for (int z = -1; z <= 1; z++) {
        vec3 n = vec3(float(x), float(y), float(z));
        vec3 r = hash33(i + n);
        float d = length(n + r * 0.78 - f);
        minD = min(minD, d);
      }
    }
  }
  float bowl = smoothstep(0.08, 0.34, minD);
  float dRim = (minD - 0.35) * 9.5;
  float rim = exp(-(dRim * dRim)) * 0.28;
  return mix(-0.42, 0.0, bowl) + rim;
}

// Upgraded multi-zone Crater Algorithm: returns vec4(heightDelta, bowlFloorMask, rimCrestMask, centralPeakMask)
vec4 craterFieldEx(vec3 p, float complexity) {
  vec3 i = floor(p);
  vec3 f = fract(p);
  float minD = 1.5;
  float seedHash = 0.0;
  for (int x = -1; x <= 1; x++) {
    for (int y = -1; y <= 1; y++) {
      for (int z = -1; z <= 1; z++) {
        vec3 n = vec3(float(x), float(y), float(z));
        vec3 r = hash33(i + n);
        float d = length(n + r * 0.78 - f);
        if (d < minD) {
          minD = d;
          seedHash = r.x;
        }
      }
    }
  }
  // Sparse gating so not every Voronoi cell turns into a crater on clean worlds
  float craterMask = smoothstep(0.18, 0.42, seedHash + 0.22);
  float bowl = smoothstep(0.08, 0.34, minD);
  float floorMask = (1.0 - smoothstep(0.0, 0.22, minD)) * craterMask;
  float dRimEx = (minD - 0.35) * 9.2;
  float rimMask = exp(-(dRimEx * dRimEx)) * craterMask;
  float dPeak = minD * 13.5;
  float peakMask = exp(-(dPeak * dPeak)) * complexity * craterMask;
  float delta = (mix(-0.44, 0.0, bowl) * craterMask) + rimMask * 0.28 + peakMask * 0.22;
  return vec4(delta, floorMask, rimMask, peakMask);
}
`;

// Helper to get the brightest companion star for live dual-star shader lighting
function getPrimaryCompanion(genome: PlanetGenome): {
  dir: THREE.Vector3;
  color: THREE.Color;
  intensity: number;
} {
  const list = genome.lighting.companionStars;
  if (!list || list.length === 0) {
    return {
      dir: new THREE.Vector3(0, 1, 0),
      color: new THREE.Color('#000000'),
      intensity: 0.0,
    };
  }
  let best = list[0];
  for (let i = 1; i < list.length; i++) {
    if (list[i].intensity > best.intensity) best = list[i];
  }
  return {
    dir: new THREE.Vector3(...best.dir).normalize(),
    color: new THREE.Color(best.color),
    intensity: best.intensity,
  };
}

/**
 * Generates a shared 256×256 seamless periodic tileable RGBA DataTexture ONCE at startup.
 * R = smooth periodic fBM, G = ridged relief, B = micro grit, A = soft organic clusters.
 * Eliminates expensive live 3D simplex/value noise loops in fragment shaders!
 */
export function createSeamlessNoiseTexture(size = 256): THREE.DataTexture {
  const data = new Uint8Array(size * size * 4);
  const hash2 = (x: number, y: number, period: number, seed: number) => {
    const px = ((x % period) + period) % period;
    const py = ((y % period) + period) % period;
    const n = Math.sin(px * 127.1 + py * 311.7 + seed * 74.7) * 43758.5453123;
    return n - Math.floor(n);
  };
  const periodicNoise = (u: number, v: number, freq: number, seed: number) => {
    const x = u * freq;
    const y = v * freq;
    const ix = Math.floor(x);
    const iy = Math.floor(y);
    const fx = x - ix;
    const fy = y - iy;
    const sx = fx * fx * (3 - 2 * fx);
    const sy = fy * fy * (3 - 2 * fy);
    const a = hash2(ix, iy, freq, seed);
    const b = hash2(ix + 1, iy, freq, seed);
    const c = hash2(ix, iy + 1, freq, seed);
    const d = hash2(ix + 1, iy + 1, freq, seed);
    return (a + (b - a) * sx) + ((c + (d - c) * sx) - (a + (b - a) * sx)) * sy;
  };
  const fbm = (u: number, v: number, baseFreq: number, octaves: number, seed: number) => {
    let val = 0;
    let amp = 0.5;
    let norm = 0;
    let freq = baseFreq;
    for (let i = 0; i < octaves; i++) {
      val += periodicNoise(u, v, freq, seed + i * 19.3) * amp;
      norm += amp;
      freq *= 2;
      amp *= 0.5;
    }
    return val / norm;
  };

  for (let y = 0; y < size; y++) {
    const v = y / size;
    for (let x = 0; x < size; x++) {
      const u = x / size;
      const nSmooth = fbm(u, v, 4, 5, 1.7);
      const rBase = fbm(u, v, 6, 4, 13.4);
      const nRidged = 1.0 - Math.abs(rBase * 2.0 - 1.0);
      const nMicro = fbm(u, v, 16, 3, 29.1);
      const nCluster = fbm(u, v, 5, 4, 47.9);
      const idx = (y * size + x) * 4;
      data[idx] = Math.round(THREE.MathUtils.clamp(nSmooth, 0, 1) * 255);
      data[idx + 1] = Math.round(THREE.MathUtils.clamp(nRidged * nRidged, 0, 1) * 255);
      data[idx + 2] = Math.round(THREE.MathUtils.clamp(nMicro, 0, 1) * 255);
      data[idx + 3] = Math.round(THREE.MathUtils.clamp(nCluster, 0, 1) * 255);
    }
  }

  const tex = new THREE.DataTexture(data, size, size, THREE.RGBAFormat, THREE.UnsignedByteType);
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.generateMipmaps = true;
  tex.minFilter = THREE.LinearMipmapLinearFilter;
  tex.magFilter = THREE.LinearFilter;
  tex.colorSpace = THREE.NoColorSpace;
  tex.needsUpdate = true;
  return tex;
}

// Fast triplanar sample chunk using shared seamless 2D noise texture (3 taps instead of 24+ hash calls!)
const GLSL_TRIPLANAR_NOISE = /* glsl */ `
vec4 sampleTriNoise(sampler2D tex, vec3 p) {
  vec3 w = pow(abs(normalize(p + vec3(1e-5))), vec3(4.0));
  w /= max(w.x + w.y + w.z, 1e-4);
  vec4 tx = texture2D(tex, p.yz);
  vec4 ty = texture2D(tex, p.xz);
  vec4 tz = texture2D(tex, p.xy);
  return tx * w.x + ty * w.y + tz * w.z;
}
`;

export interface ProceduralRockMaps {
  map: THREE.DataTexture;
  bumpMap: THREE.DataTexture;
  roughnessMap: THREE.DataTexture;
  dispose: () => void;
}

/**
 * Generates seamless periodic PBR mineral textures (Albedo, Bump, Roughness) for Asteroid boulders & comets
 * using 4D Simplex Noise + FastNoiseLite OpenSimplex2S torus mapping so zero UV seams ever appear!
 */
export function createRockPBRMaps(seed: number, size = 128): ProceduralRockMaps {
  const rng = new SeededRNG(seed);
  const noise4 = createNoise4D(() => rng.next());
  const fnl = new FastNoiseLite(seed & 0x7fffffff);
  fnl.SetNoiseType(FastNoiseLite.NoiseType.OpenSimplex2S);
  fnl.SetFractalType(FastNoiseLite.FractalType.FBm);
  fnl.SetFractalOctaves(4);
  fnl.SetFrequency(1.6);

  const albedoData = new Uint8Array(size * size * 4);
  const bumpData = new Uint8Array(size * size * 4);
  const roughData = new Uint8Array(size * size * 4);

  const heights = new Float32Array(size * size);
  const tau = Math.PI * 2;
  const rTorus = 1.6;

  for (let y = 0; y < size; y++) {
    const ty = (y / size) * tau;
    const cz = Math.cos(ty) * rTorus;
    const cw = Math.sin(ty) * rTorus;
    for (let x = 0; x < size; x++) {
      const tx = (x / size) * tau;
      const cx = Math.cos(tx) * rTorus;
      const cy = Math.sin(tx) * rTorus;

      const macro = fnl.GetNoise(cx + cz * 0.55, cy + cw * 0.55, (cz - cw) * 0.45);
      const micro = noise4(cx * 2.1, cy * 2.1, cz * 2.1, cw * 2.1);
      const speck = noise4(cx * 4.8 + 11.3, cy * 4.8, cz * 4.8, cw * 4.8);
      const h = THREE.MathUtils.clamp(0.5 + macro * 0.28 + micro * 0.16 + speck * 0.08, 0, 1);
      heights[y * size + x] = h;
    }
  }

  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const idx = y * size + x;
      const h = heights[idx];
      const lum = Math.round(THREE.MathUtils.clamp(142 + (h - 0.5) * 155, 58, 245));
      const warmShift = Math.round(THREE.MathUtils.clamp(lum + (h - 0.5) * 18, 52, 248));
      const coolShift = Math.round(THREE.MathUtils.clamp(lum - (h - 0.5) * 12, 48, 242));

      const p = idx * 4;
      albedoData[p] = warmShift;
      albedoData[p + 1] = lum;
      albedoData[p + 2] = coolShift;
      albedoData[p + 3] = 255;

      const bVal = Math.round(h * 255);
      bumpData[p] = bVal;
      bumpData[p + 1] = bVal;
      bumpData[p + 2] = bVal;
      bumpData[p + 3] = 255;

      const rVal = Math.round(THREE.MathUtils.clamp(175 + (0.5 - h) * 95, 110, 245));
      roughData[p] = rVal;
      roughData[p + 1] = rVal;
      roughData[p + 2] = rVal;
      roughData[p + 3] = 255;
    }
  }

  const mkTex = (data: Uint8Array, isColor: boolean) => {
    const tex = new THREE.DataTexture(data, size, size, THREE.RGBAFormat, THREE.UnsignedByteType);
    tex.wrapS = THREE.RepeatWrapping;
    tex.wrapT = THREE.RepeatWrapping;
    tex.generateMipmaps = true;
    tex.minFilter = THREE.LinearMipmapLinearFilter;
    tex.magFilter = THREE.LinearFilter;
    tex.colorSpace = isColor ? THREE.SRGBColorSpace : THREE.NoColorSpace;
    tex.needsUpdate = true;
    return tex;
  };

  const map = mkTex(albedoData, true);
  const bumpMap = mkTex(bumpData, false);
  const roughnessMap = mkTex(roughData, false);

  return {
    map,
    bumpMap,
    roughnessMap,
    dispose: () => {
      map.dispose();
      bumpMap.dispose();
      roughnessMap.dispose();
    },
  };
}

export interface BakedPlanetTextures {
  albedoTarget: THREE.WebGLCubeRenderTarget;
  normalTarget: THREE.WebGLCubeRenderTarget;
  cloudTarget: THREE.WebGLCubeRenderTarget | null;
  cloudTarget2: THREE.WebGLCubeRenderTarget | null;
  dispose: () => void;
}

/**
 * Bakes high-resolution seamless Height-Based Terrain + Regional Multi-Biome palettes +
 * Multi-Storm gas bands + Normal/Specular maps into CubeMaps ONCE at planet generation.
 */
export function bakePlanetCubeMaps(
  renderer: THREE.WebGLRenderer,
  genome: PlanetGenome,
  isSoftwareGl: boolean,
): BakedPlanetTextures {
  const faceSize = isSoftwareGl ? 256 : 512;
  const cloudSize = isSoftwareGl ? 128 : 256;

  const opts: THREE.RenderTargetOptions = {
    type: THREE.UnsignedByteType,
    generateMipmaps: true,
    minFilter: THREE.LinearMipmapLinearFilter,
    magFilter: THREE.LinearFilter,
  };

  const albedoTarget = new THREE.WebGLCubeRenderTarget(faceSize, opts);
  const normalTarget = new THREE.WebGLCubeRenderTarget(faceSize, opts);
  const bakeCam = new THREE.CubeCamera(0.1, 10, albedoTarget);
  const bakeScene = new THREE.Scene();

  const stormCenters = [0, 1, 2, 3].map((i) =>
    genome.storms[i]
      ? new THREE.Vector3(...genome.storms[i].center).normalize()
      : new THREE.Vector3(0, 1, 0),
  );
  const stormData = [0, 1, 2, 3].map((i) =>
    genome.storms[i]
      ? new THREE.Vector3(genome.storms[i].size, genome.storms[i].intensity, genome.storms[i].spinDir)
      : new THREE.Vector3(0.01, 0, 1),
  );
  const stormMorph = [0, 1, 2, 3].map((i) =>
    genome.storms[i]
      ? new THREE.Vector4(
          genome.storms[i].aspect,
          genome.storms[i].armCount,
          genome.storms[i].winding,
          genome.storms[i].tilt,
        )
      : new THREE.Vector4(1.2, 2, 3.5, 0),
  );
  const stormStyle = [0, 1, 2, 3].map((i) => genome.storms[i]?.styleMix ?? 0.5);

  const sharedUniforms = {
    uNoiseOffset: { value: new THREE.Vector3(...genome.noiseOffset) },
    uNoiseScale: { value: genome.noiseScale },
    uWarpStrength: { value: genome.warpStrength },
    uRidgeWeight: { value: genome.ridgeWeight },
    uComplexity: { value: genome.surfaceComplexity },
    uTectonicScale: { value: genome.tectonicScale },
    uContinentParams: { value: new THREE.Vector4(...genome.continentParams) },
    uCraterStyle: { value: genome.craterStyleMix },
    uStrataStrength: { value: genome.strataStrength },
    uDuneStrength: { value: genome.duneStrength },
    uFractureStrength: { value: genome.fractureStrength },
    uRegionalMix: { value: genome.regionalBiomeMix },
    uGasMix: { value: genome.gasMix },
    uIsPureOcean: { value: genome.isPureOcean ? 1.0 : 0.0 },
    uOceanLevel: { value: genome.oceanLevel },
    uVolcanism: { value: genome.volcanism },
    uIcyFactor: { value: genome.icyFactor },
    uCraterDensity: { value: genome.craterDensity },
    uCraterDepth: { value: genome.craterDepth },
    uBandFreq: { value: genome.bandFrequency },
    uBandTurbulence: { value: genome.bandTurbulence },
    uPolarLat: { value: genome.polarCapLat },
    uStormC0: { value: stormCenters[0] },
    uStormC1: { value: stormCenters[1] },
    uStormC2: { value: stormCenters[2] },
    uStormC3: { value: stormCenters[3] },
    uStormD0: { value: stormData[0] },
    uStormD1: { value: stormData[1] },
    uStormD2: { value: stormData[2] },
    uStormD3: { value: stormData[3] },
    uStormM0: { value: stormMorph[0] },
    uStormM1: { value: stormMorph[1] },
    uStormM2: { value: stormMorph[2] },
    uStormM3: { value: stormMorph[3] },
    uStormStyle: { value: new THREE.Vector4(...stormStyle) },
    uStormCol0: { value: new THREE.Color(genome.storms[0]?.color ?? '#ffffff') },
    uStormCol1: { value: new THREE.Color(genome.storms[0]?.colorB ?? genome.biomeRamp[4]) },
    uBumpStrength: { value: genome.bumpStrength },
    uEmissiveThreshold: { value: genome.emissiveThreshold },
    uAtmoInner: { value: new THREE.Color(genome.atmosphereInnerColor) },
    uC0: { value: new THREE.Color(genome.biomeRamp[0]) },
    uC1: { value: new THREE.Color(genome.biomeRamp[1]) },
    uC2: { value: new THREE.Color(genome.biomeRamp[2]) },
    uC3: { value: new THREE.Color(genome.biomeRamp[3]) },
    uC4: { value: new THREE.Color(genome.biomeRamp[4]) },
    uC5: { value: new THREE.Color(genome.biomeRamp[5]) },
    uC6: { value: new THREE.Color(genome.biomeRamp[6]) },
    uRegA: { value: new THREE.Color(genome.regionalTintA) },
    uRegB: { value: new THREE.Color(genome.regionalTintB) },
    uRegC: { value: new THREE.Color(genome.regionalTintC) },
    uCraterRimCol: { value: new THREE.Color(genome.craterRimColor) },
    uPlateC0: { value: new THREE.Vector3(...(genome.tectonicPlates[0]?.center ?? [1, 0, 0])) },
    uPlateC1: { value: new THREE.Vector3(...(genome.tectonicPlates[1]?.center ?? [-1, 0, 0])) },
    uPlateC2: { value: new THREE.Vector3(...(genome.tectonicPlates[2]?.center ?? [0, 1, 0])) },
    uPlateC3: { value: new THREE.Vector3(...(genome.tectonicPlates[3]?.center ?? [0, -1, 0])) },
    uPlateC4: { value: new THREE.Vector3(...(genome.tectonicPlates[4]?.center ?? [0, 0, 1])) },
    uPlateC5: { value: new THREE.Vector3(...(genome.tectonicPlates[5]?.center ?? [0, 0, -1])) },
    uPlateV0: { value: new THREE.Vector3(...(genome.tectonicPlates[0]?.drift ?? [0, 1, 0])) },
    uPlateV1: { value: new THREE.Vector3(...(genome.tectonicPlates[1]?.drift ?? [0, -1, 0])) },
    uPlateV2: { value: new THREE.Vector3(...(genome.tectonicPlates[2]?.drift ?? [1, 0, 0])) },
    uPlateV3: { value: new THREE.Vector3(...(genome.tectonicPlates[3]?.drift ?? [-1, 0, 0])) },
    uPlateV4: { value: new THREE.Vector3(...(genome.tectonicPlates[4]?.drift ?? [0, 0, 1])) },
    uPlateV5: { value: new THREE.Vector3(...(genome.tectonicPlates[5]?.drift ?? [0, 0, -1])) },
  };

  const sampleStorm = /* glsl */ `
    float applyStorm(vec3 dir, vec3 center, vec3 data, vec4 morph, float styleMix, inout float gasVal) {
      if (data.y < 0.01) return 0.0;
      vec3 upRef = abs(center.y) > 0.92 ? vec3(1.0, 0.0, 0.0) : vec3(0.0, 1.0, 0.0);
      vec3 tU = normalize(cross(upRef, center));
      vec3 tV = normalize(cross(center, tU));
      vec3 delta = dir - center;
      float u0 = dot(delta, tU);
      float v0 = dot(delta, tV);
      float cT = cos(morph.w);
      float sT = sin(morph.w);
      float u = (u0 * cT - v0 * sT) / max(0.75, morph.x);
      float v = u0 * sT + v0 * cT;

      // Smooth tangent-plane turbulent domain warp (eliminates straight-line artifacts completely!)
      float eddy = fbm3(dir * 9.5 + uNoiseOffset * 0.4 + center * 3.7);
      float eddy2 = snoise(dir * 19.0 - uNoiseOffset * 0.3);
      float uw = u + eddy * data.x * 0.14;
      float vw = v + eddy2 * data.x * 0.14;
      float r = length(vec2(uw, vw));
      float rNorm = r / max(0.001, data.x);
      if (rNorm >= 1.12) return 0.0;

      float mask = pow(max(1e-4, 1.0 - smoothstep(0.18, 1.04, rNorm)), 1.45);
      float ang = atan(vw, uw);
      float logArms = 0.5 + 0.5 * cos(ang * morph.y - log(rNorm + 0.085) * morph.z * data.z + eddy * 2.6);
      float ovalD = (rNorm - 0.36) * 3.4;
      float ovalRings = exp(-(ovalD * ovalD)) * (0.65 + 0.35 * sin(rNorm * 16.0 + eddy * 4.2))
        + exp(-rNorm * rNorm * 5.5) * 0.85;
      float spiralPattern = logArms * smoothstep(0.04, 0.25, rNorm) * (1.0 - smoothstep(0.45, 1.02, rNorm))
        + exp(-rNorm * rNorm * 9.0) * 0.55;
      float vortexField = mix(ovalRings, spiralPattern, styleMix) + (eddy2 * 0.14);

      gasVal = mix(gasVal, clamp(0.38 + vortexField * 0.54, 0.0, 1.0), mask * data.y * 0.9);
      return mask * data.y * clamp(0.55 + vortexField * 0.6, 0.0, 1.15);
    }
  `;

  const sampleHeightChunk = /* glsl */ `
    // Returns vec4(height, basinMask, stormAmt, craterOrFractureMask)
    // Plus craterRimOut via out param for OKLCH Height-Based Crater Rim & Peak Shading!
    vec4 sampleHeightMaskStorm(vec3 dir, out float craterRimOut, out float craterFloorOut) {
      craterRimOut = 0.0;
      craterFloorOut = 0.0;
      float gasBlend = smoothstep(0.15, 0.72, uGasMix);
      float gasH = 0.5;
      float stormAmt = 0.0;

      if (gasBlend > 0.01) {
        float swirl = fbm5(dir * 2.8 + uNoiseOffset * 0.6);
        float fineSwirl = fbm3(dir * 6.4 + vec3(swirl * 1.4, -swirl * 0.6, swirl * 0.9) + uNoiseOffset);
        float bandCoord = dir.y * uBandFreq + swirl * uBandTurbulence * 2.2 + fineSwirl * 0.45;
        gasH = 0.5 + 0.34 * sin(bandCoord * 3.14159) + 0.16 * cos(bandCoord * 6.28318 + fineSwirl * 1.5);
        stormAmt += applyStorm(dir, uStormC0, uStormD0, uStormM0, uStormStyle.x, gasH);
        stormAmt += applyStorm(dir, uStormC1, uStormD1, uStormM1, uStormStyle.y, gasH);
        stormAmt += applyStorm(dir, uStormC2, uStormD2, uStormM2, uStormStyle.z, gasH);
        stormAmt += applyStorm(dir, uStormC3, uStormD3, uStormM3, uStormStyle.w, gasH);
        gasH = clamp(gasH, 0.0, 1.0);
        stormAmt = clamp(stormAmt, 0.0, 1.0);
      }

      float solidH = 0.5;
      float basinMask = 0.0;
      float fracMask = 0.0;

      if (gasBlend < 0.99) {
        vec3 p = dir * uNoiseScale + uNoiseOffset;
        vec3 warp = vec3(
          fbm3(p + vec3(1.7, 9.2, 0.5)),
          fbm3(p + vec3(8.3, 2.8, 3.1)),
          fbm3(p + vec3(4.1, 6.7, 2.2))
        );

        // Realistic Delaunay-Voronoi tectonic plate boundaries + localized mountain arcs!
        vec3 pDir = normalize(dir + warp * 0.14);
        float d0 = 9.0, d1 = 9.0;
        vec3 c0 = uPlateC0, c1 = uPlateC1, v0 = uPlateV0, v1 = uPlateV1;
        #define CHECK_PLATE(PC, PV) { float dp = distance(pDir, PC); if (dp < d0) { d1 = d0; c1 = c0; v1 = v0; d0 = dp; c0 = PC; v0 = PV; } else if (dp < d1) { d1 = dp; c1 = PC; v1 = PV; } }
        CHECK_PLATE(uPlateC0, uPlateV0);
        CHECK_PLATE(uPlateC1, uPlateV1);
        CHECK_PLATE(uPlateC2, uPlateV2);
        CHECK_PLATE(uPlateC3, uPlateV3);
        CHECK_PLATE(uPlateC4, uPlateV4);
        CHECK_PLATE(uPlateC5, uPlateV5);
        #undef CHECK_PLATE
        float pbD = (d1 - d0) * 11.5;
        float plateBound = exp(-(pbD * pbD));
        float plateConv = dot(v0 - v1, normalize(c1 - c0 + vec3(0.0001)));

        // Continuous macro-continental heightfield: unlimited combinations from Pangaea supercontinents to Earth-like broad continents to archipelagos!
        float cScale = uContinentParams.x;
        float cWeight = uContinentParams.y;
        float cBias = uContinentParams.z;
        float cSharp = uContinentParams.w;
        vec3 cWarp = warp * mix(0.24, 0.62, 1.0 - clamp((cScale - 0.42) / 2.1, 0.0, 1.0));
        float macroN1 = fbm3(dir * cScale + cWarp * 0.68 + uNoiseOffset * 0.19);
        float macroN2 = fbm3(dir * (cScale * 1.95) - cWarp * 0.45 + uNoiseOffset * 0.41 + vec3(3.7, -2.1, 5.4));
        float macroRaw = macroN1 * 0.78 + macroN2 * 0.22 + cBias;
        // Blend soft coastal shelves vs crisp continental margins
        float halfW = mix(0.56, 0.22, cSharp);
        float macroCont = smoothstep(-halfW, halfW, macroRaw);
        float continentMask = max(macroCont, smoothstep(-0.22, 0.46, fbm3(dir * uTectonicScale + uNoiseOffset * 0.21)) * 0.35);

        float mbBase = max(1e-4, smoothstep(0.32, 0.92, 1.0 - abs(snoise(dir * (uTectonicScale * 1.45) + warp * 0.55))));
        float mountainBelt = pow(mbBase, 1.45);
        mountainBelt = clamp(mountainBelt + plateBound * max(0.0, plateConv) * 0.85, 0.0, 1.35);

        float baseFbm = fbm5(p + warp * uWarpStrength);
        float ridge = ridgedFbm(p * 1.25 + warp * uWarpStrength * 0.65);
        float micro = fbm3(p * 3.8 + vec3(11.3));

        // Low uComplexity -> smooth serene plains; high uComplexity -> localized tectonic mountain belts + rifts!
        float localRidgeW = uRidgeWeight * mix(0.22, 1.0, continentMask * mountainBelt);
        float terrainDetail = mix(baseFbm * 0.5 + 0.5, ridge, clamp(localRidgeW, 0.0, 1.0));
        float localH = mix(0.46 + baseFbm * 0.22, terrainDetail, smoothstep(0.05, 0.55, uComplexity));

        // Sculpt true broad continents & deep oceanic basins while keeping organic coastal detail!
        float basinShelf = mix(0.14 + (localH - 0.5) * 0.32, 0.56 + (localH - 0.45) * 0.68, macroCont);
        solidH = mix(localH, basinShelf, cWeight);
        solidH += (plateBound * plateConv * 0.14) * smoothstep(0.18, 0.72, uComplexity);
        solidH += micro * mix(0.015, 0.105, uComplexity);

        if (uStrataStrength > 0.04) {
          float terraced = floor(solidH * 7.5) / 7.5 + fract(solidH * 7.5) * 0.35 / 7.5;
          solidH = mix(solidH, terraced, uStrataStrength * 0.25 * smoothstep(uOceanLevel, 0.85, solidH));
        }

        if (uDuneStrength > 0.04) {
          float preBasin = 1.0 - smoothstep(uOceanLevel - 0.04, uOceanLevel + 0.04, solidH);
          float duneField = sin(dot(dir.xz, vec2(26.0, 15.0)) + warp.x * 5.2 + warp.y * 3.1) * 0.5 + 0.5;
          solidH += (duneField - 0.5) * 0.09 * uDuneStrength * (1.0 - preBasin);
        }

        if (uFractureStrength > 0.04) {
          float f1 = 1.0 - smoothstep(0.0, 0.075, abs(snoise(dir * 4.2 + warp * 0.9)));
          float f2 = 1.0 - smoothstep(0.0, 0.055, abs(snoise(dir * 8.1 - warp * 0.6 + vec3(5.4))));
          fracMask = clamp((f1 * 0.72 + f2 * 0.6) * uFractureStrength, 0.0, 1.0);
          solidH -= fracMask * 0.14;
        }

        if (uCraterDensity > 0.02) {
          vec4 c1 = craterFieldEx(dir * (2.8 + uCraterDensity * 2.6) + uNoiseOffset * 0.2, uCraterStyle);
          vec4 c2 = craterFieldEx(dir * (7.8 + uCraterDensity * 3.5) + uNoiseOffset * 0.45, uCraterStyle * 0.5);
          float craterMod = (c1.x * 0.24 + c2.x * 0.11) * uCraterDepth * uCraterDensity;
          solidH += craterMod;
          craterFloorOut = clamp((c1.y * 0.8 + c2.y * 0.5) * uCraterDensity, 0.0, 1.0);
          craterRimOut = clamp((c1.z + c1.w + c2.z * 0.6) * uCraterDensity, 0.0, 1.0);
        }
        solidH = clamp(solidH, 0.0, 1.0);
        basinMask = 1.0 - smoothstep(uOceanLevel - 0.025, uOceanLevel + 0.02, solidH);
      }

      return vec4(
        mix(solidH, gasH, gasBlend),
        basinMask * (1.0 - gasBlend),
        stormAmt * gasBlend,
        fracMask * (1.0 - gasBlend)
      );
    }
  `;

  const commonHeader = /* glsl */ `
    uniform vec3 uNoiseOffset;
    uniform float uNoiseScale;
    uniform float uWarpStrength;
    uniform float uRidgeWeight;
    uniform float uComplexity;
    uniform float uTectonicScale;
    uniform vec4 uContinentParams;
    uniform float uCraterStyle;
    uniform float uStrataStrength;
    uniform float uDuneStrength;
    uniform float uFractureStrength;
    uniform float uRegionalMix;
    uniform float uGasMix;
    uniform float uIsPureOcean;
    uniform float uOceanLevel;
    uniform float uVolcanism;
    uniform float uIcyFactor;
    uniform float uCraterDensity;
    uniform float uCraterDepth;
    uniform float uBandFreq;
    uniform float uBandTurbulence;
    uniform float uPolarLat;
    uniform vec3 uStormC0, uStormC1, uStormC2, uStormC3;
    uniform vec3 uStormD0, uStormD1, uStormD2, uStormD3;
    uniform vec4 uStormM0, uStormM1, uStormM2, uStormM3, uStormStyle;
    uniform vec3 uStormCol0, uStormCol1;
    uniform float uBumpStrength;
    uniform float uEmissiveThreshold;
    uniform vec3 uAtmoInner;
    uniform vec3 uC0, uC1, uC2, uC3, uC4, uC5, uC6;
    uniform vec3 uRegA, uRegB, uRegC, uCraterRimCol;
    uniform vec3 uPlateC0, uPlateC1, uPlateC2, uPlateC3, uPlateC4, uPlateC5;
    uniform vec3 uPlateV0, uPlateV1, uPlateV2, uPlateV3, uPlateV4, uPlateV5;
    varying vec3 vDir;
    ${GLSL_NOISE_LIB}
    ${sampleStorm}
    ${sampleHeightChunk}
  `;

  const bakeVert = /* glsl */ `
    varying vec3 vDir;
    void main() {
      vDir = position;
      gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
    }
  `;

  const bakeGeo = new THREE.BoxGeometry(2, 2, 2);

  // Pass 1: Albedo + Emissive/Storm mask (100% continuous OKLCH blending — zero rigid presets!)
  const albedoBakeMat = new THREE.ShaderMaterial({
    side: THREE.BackSide,
    uniforms: sharedUniforms,
    vertexShader: bakeVert,
    fragmentShader: /* glsl */ `
      ${commonHeader}
      vec3 rampColor(float t) {
        vec3 col = uC0;
        col = mix(col, uC1, smoothstep(0.0, 0.18, t));
        col = mix(col, uC2, smoothstep(0.18, 0.35, t));
        col = mix(col, uC3, smoothstep(0.35, 0.52, t));
        col = mix(col, uC4, smoothstep(0.52, 0.69, t));
        col = mix(col, uC5, smoothstep(0.69, 0.84, t));
        col = mix(col, uC6, smoothstep(0.84, 1.0, t));
        return col;
      }
      void main() {
        vec3 dir = normalize(vDir);
        float craterRim = 0.0;
        float craterFloor = 0.0;
        vec4 hms = sampleHeightMaskStorm(dir, craterRim, craterFloor);
        float h = hms.x;
        float basinMask = hms.y;
        float stormAmt = hms.z;
        float fracMask = hms.w;
        float gasBlend = smoothstep(0.15, 0.72, uGasMix);

        float region1 = fbm3(dir * 1.9 + uNoiseOffset * 0.37 + vec3(5.2, -3.1, 7.8)) * 0.5 + 0.5;
        float region2 = fbm3(dir * 2.5 - uNoiseOffset * 0.29 + vec3(-4.1, 6.4, 2.3)) * 0.5 + 0.5;

        // Solid / Ocean / Minimalist / Hybrid terrestrial branch
        vec3 solidAlbedo = vec3(0.0);
        float solidEmissive = 0.0;
        if (gasBlend < 0.99) {
          float landT = clamp((h - uOceanLevel) / max(1.0 - uOceanLevel, 0.15), 0.0, 1.0);
          float seaT = clamp(h / max(uOceanLevel, 0.05), 0.0, 1.0);
          vec3 seaCol = mix(uC0, uC1, seaT);
          seaCol = mix(seaCol, uC2, smoothstep(0.82, 1.0, seaT));
          float curr = fbm3(dir * 5.2 + uNoiseOffset * 0.8) * 0.5 + 0.5;
          seaCol = mix(seaCol, mix(uC3, uRegA, region2), smoothstep(0.56, 0.92, curr) * (0.2 + 0.22 * uIsPureOcean));

          vec3 landCol = mix(uC2, uC3, smoothstep(0.0, 0.16, landT));
          landCol = mix(landCol, uC4, smoothstep(0.16, 0.45, landT));
          landCol = mix(landCol, uC5, smoothstep(0.45, 0.78, landT));
          landCol = mix(landCol, uC6, smoothstep(0.78, 1.0, landT));

          if (uStrataStrength > 0.04) {
            float band = sin(landT * 38.0 + region1 * 4.5) * 0.5 + 0.5;
            landCol = mix(landCol, mix(uRegC, landCol * 0.76, 0.5), band * uStrataStrength * 0.34);
          }
          if (uDuneStrength > 0.04) {
            float duneColMod = sin(dot(dir.xz, vec2(26.0, 15.0)) + region2 * 4.0) * 0.5 + 0.5;
            landCol = mix(landCol, mix(uC4, uRegB, 0.55), duneColMod * uDuneStrength * 0.28);
          }

          vec3 regBiome = mix(uRegA, uRegB, smoothstep(0.2, 0.8, region2));
          regBiome = mix(regBiome, uRegC, smoothstep(0.55, 0.95, landT));
          landCol = mix(landCol, regBiome, smoothstep(0.25, 0.86, region1) * uRegionalMix * (0.32 + 0.36 * uComplexity));

          // Height-Based Crater Rim Uplift & Mineral Bowl Shading!
          landCol = mix(landCol, mix(uC0, uRegA, 0.35), clamp(craterFloor * 0.65, 0.0, 0.75));
          landCol = mix(landCol, uCraterRimCol, clamp(craterRim * 0.78, 0.0, 0.85));

          // Tectonic / cryo / rift fractures carve across solid land
          landCol = mix(landCol, mix(uRegC, uC0 * 0.75, uIcyFactor * 0.5), clamp(fracMask * 0.82, 0.0, 0.9));

          solidAlbedo = mix(landCol, seaCol, basinMask);

          float lat = abs(dir.y) + (h - 0.5) * 0.18;
          float polarMask = smoothstep(uPolarLat - 0.08, uPolarLat + 0.08, lat);
          solidAlbedo = mix(solidAlbedo, mix(uC6, vec3(0.95, 0.97, 1.0), 0.45), polarMask * (1.0 - uVolcanism * 0.78));

          // Continuous volcanism & fracture glow
          float volcGlow = smoothstep(0.18, 0.78, uVolcanism);
          if (volcGlow > 0.01) {
            float crack = 1.0 - smoothstep(0.0, 0.15, abs(fbm3(dir * 6.4 + uNoiseOffset * 1.3)));
            float ridgeGlow = smoothstep(uEmissiveThreshold, uEmissiveThreshold - 0.14, h);
            solidEmissive = clamp((basinMask * 0.8 + crack * ridgeGlow * 0.9 + fracMask * 0.75) * volcGlow, 0.0, 1.0);
          } else if (uIcyFactor > 0.45 && fracMask > 0.15) {
            solidEmissive = smoothstep(0.35, 0.92, fracMask) * 0.32 * uIcyFactor;
          }
        }

        // Gas giant / hazy atmospheric bands branch
        vec3 gasAlbedo = vec3(0.0);
        float gasEmissive = 0.0;
        if (gasBlend > 0.01) {
          gasAlbedo = rampColor(h);
          vec3 regCol = mix(uRegA, uRegB, region2);
          gasAlbedo = mix(gasAlbedo, regCol, smoothstep(0.35, 0.85, region1) * uRegionalMix * 0.44);
          gasAlbedo = mix(gasAlbedo, mix(uStormCol0, uStormCol1, stormAmt * 0.55), clamp(stormAmt * 0.72, 0.0, 0.78));
          float poleTint = smoothstep(0.68, 0.98, abs(dir.y));
          gasAlbedo = mix(gasAlbedo, mix(uC0, uAtmoInner, 0.35), poleTint * 0.48);
          gasEmissive = clamp(stormAmt * 0.85, 0.0, 1.0);
        }

        vec3 albedo = mix(solidAlbedo, gasAlbedo, gasBlend);
        float emissiveMask = mix(solidEmissive, gasEmissive, gasBlend);
        gl_FragColor = vec4(albedo, emissiveMask);
      }
    `,
  });

  const bakeMesh = new THREE.Mesh(bakeGeo, albedoBakeMat);
  bakeScene.add(bakeMesh);
  bakeCam.renderTarget = albedoTarget;
  bakeCam.update(renderer, bakeScene);

  // Pass 2: Normal + Specular mask (continuous bump & specular)
  const normalBakeMat = new THREE.ShaderMaterial({
    side: THREE.BackSide,
    uniforms: sharedUniforms,
    vertexShader: bakeVert,
    fragmentShader: /* glsl */ `
      ${commonHeader}
      void main() {
        vec3 dir = normalize(vDir);
        float rOut = 0.0;
        float fOut = 0.0;
        vec4 hms = sampleHeightMaskStorm(dir, rOut, fOut);
        float h = hms.x;
        float basinMask = hms.y;
        float gasBlend = smoothstep(0.15, 0.72, uGasMix);

        vec3 up = abs(dir.y) > 0.92 ? vec3(1.0, 0.0, 0.0) : vec3(0.0, 1.0, 0.0);
        vec3 t1 = normalize(cross(up, dir));
        vec3 t2 = normalize(cross(dir, t1));
        float eps = mix(0.008, 0.018, gasBlend);
        float hx = sampleHeightMaskStorm(normalize(dir + t1 * eps), rOut, fOut).x;
        float hy = sampleHeightMaskStorm(normalize(dir + t2 * eps), rOut, fOut).x;
        float slopeX = clamp((hx - h) / eps, -4.0, 4.0);
        float slopeY = clamp((hy - h) / eps, -4.0, 4.0);
        float solidBump = uBumpStrength * (1.0 - basinMask * (1.0 - uVolcanism) * 0.9) * 0.24;
        float bumpScale = mix(solidBump, 0.012, gasBlend);
        vec3 N = normalize(dir - (t1 * slopeX + t2 * slopeY) * bumpScale);

        float solidSpec = mix(0.08, 1.0, basinMask * (1.0 - uVolcanism * 0.45) + uIcyFactor * 0.38);
        float specMask = mix(solidSpec, 0.08, gasBlend);
        gl_FragColor = vec4(N * 0.5 + 0.5, clamp(specMask, 0.0, 1.0));
      }
    `,
  });
  bakeMesh.material = normalBakeMat;
  bakeCam.renderTarget = normalTarget;
  bakeCam.update(renderer, bakeScene);

  // Pass 3: Soft billowing cloud decks
  let cloudTarget: THREE.WebGLCubeRenderTarget | null = null;
  let cloudTarget2: THREE.WebGLCubeRenderTarget | null = null;
  let cloudBakeMat: THREE.ShaderMaterial | null = null;
  let cloudBakeMat2: THREE.ShaderMaterial | null = null;

  if (genome.hasClouds) {
    cloudTarget = new THREE.WebGLCubeRenderTarget(cloudSize, opts);
    cloudBakeMat = new THREE.ShaderMaterial({
      side: THREE.BackSide,
      uniforms: {
        uScale: { value: genome.cloudScale },
        uStretch: { value: new THREE.Vector2(genome.cloudStretchXZ, genome.cloudStretchY) },
        uSoftness: { value: genome.cloudEdgeSoftness },
        uSwirl: { value: genome.cloudSwirl },
        uCoverage: { value: genome.cloudCoverage },
        uStormC0: { value: stormCenters[0] },
        uStormD0: { value: stormData[0] },
        uStormM0: { value: stormMorph[0] },
        uStormC1: { value: stormCenters[1] },
        uStormD1: { value: stormData[1] },
        uStormM1: { value: stormMorph[1] },
        uStormStyle: { value: new THREE.Vector4(...stormStyle) },
        uOffset: {
          value: new THREE.Vector3(
            genome.noiseOffset[0] + 13.7,
            genome.noiseOffset[1] - 9.2,
            genome.noiseOffset[2] + 4.4,
          ),
        },
      },
      vertexShader: bakeVert,
      fragmentShader: /* glsl */ `
        uniform float uScale;
        uniform vec2 uStretch;
        uniform float uSoftness;
        uniform float uSwirl;
        uniform float uCoverage;
        uniform vec3 uStormC0, uStormC1;
        uniform vec3 uStormD0, uStormD1;
        uniform vec4 uStormM0, uStormM1, uStormStyle;
        uniform vec3 uOffset;
        varying vec3 vDir;
        ${GLSL_NOISE_LIB}

        float cloudCyclone(vec3 d, vec3 center, vec3 data, vec4 morph, float styleMix) {
          if (data.y < 0.05) return 0.0;
          vec3 upRef = abs(center.y) > 0.92 ? vec3(1.0, 0.0, 0.0) : vec3(0.0, 1.0, 0.0);
          vec3 tU = normalize(cross(upRef, center));
          vec3 tV = normalize(cross(center, tU));
          vec3 delta = d - center;
          float u0 = dot(delta, tU);
          float v0 = dot(delta, tV);
          float cT = cos(morph.w);
          float sT = sin(morph.w);
          float u = (u0 * cT - v0 * sT) / max(0.8, morph.x);
          float v = u0 * sT + v0 * cT;
          float turb = fbm3(d * 8.5 + uOffset * 0.5);
          float uw = u + turb * data.x * 0.14;
          float vw = v + fbm3(d * 14.0 - uOffset * 0.3) * data.x * 0.12;
          float rNorm = length(vec2(uw, vw)) / max(0.001, data.x);
          if (rNorm >= 1.08) return 0.0;
          float ang = atan(vw, uw);
          float spiral = 0.5 + 0.5 * cos(ang * morph.y - log(rNorm + 0.075) * morph.z * data.z + turb * 2.8);
          float eyeWall = smoothstep(0.05, 0.22, rNorm) * (1.0 - smoothstep(0.32, 1.02, rNorm));
          float ovalC = (rNorm - 0.3) * 3.2;
          float oval = exp(-(ovalC * ovalC));
          float shape = mix(oval, spiral * eyeWall, styleMix * 0.78 + 0.22);
          return shape * data.y * (1.0 - smoothstep(0.45, 1.02, rNorm));
        }

        void main() {
          vec3 d = normalize(vDir);
          // Anisotropic cloud morphology: stretches long zonal bands, round puffs, broken patches, or fine wisps!
          vec3 stretched = vec3(d.x * uStretch.x, d.y * uStretch.y, d.z * uStretch.x);
          vec3 p = stretched * uScale + uOffset;
          vec3 q = vec3(
            fbm3(p + vec3(0.0, 2.3, 1.7)),
            fbm3(p + vec3(4.1, 0.0, 3.2)),
            fbm3(p + vec3(1.9, 5.4, 0.0))
          );
          float macro = fbm5(p + q * uSwirl) * 0.5 + 0.5;
          float fine = fbm3(p * 2.25 - q * (uSwirl * 0.5)) * 0.5 + 0.5;
          float density = macro * 0.78 + fine * 0.22;
          float thresh = 1.0 - uCoverage;
          float alpha = smoothstep(thresh - uSoftness, thresh + uSoftness * 1.35, density);

          float stormAnvil = cloudCyclone(d, uStormC0, uStormD0, uStormM0, uStormStyle.x)
            + cloudCyclone(d, uStormC1, uStormD1, uStormM1, uStormStyle.y);
          alpha = clamp(alpha + stormAnvil * 0.72, 0.0, 1.0);
          gl_FragColor = vec4(alpha, clamp(stormAnvil + smoothstep(0.72, 0.96, density) * 0.45, 0.0, 1.0), 0.0, 1.0);
        }
      `,
    });
    bakeMesh.material = cloudBakeMat;
    bakeCam.renderTarget = cloudTarget;
    bakeCam.update(renderer, bakeScene);

    if (genome.hasSecondaryClouds) {
      cloudTarget2 = new THREE.WebGLCubeRenderTarget(cloudSize, opts);
      cloudBakeMat2 = new THREE.ShaderMaterial({
        side: THREE.BackSide,
        uniforms: {
          uScale: { value: genome.cloudScale * 1.38 },
          uStretch: { value: new THREE.Vector2(genome.cloudStretchXZ * 0.85, genome.cloudStretchY * 1.15) },
          uOffset: {
            value: new THREE.Vector3(
              genome.noiseOffset[0] - 19.3,
              genome.noiseOffset[1] + 15.1,
              genome.noiseOffset[2] - 8.8,
            ),
          },
        },
        vertexShader: bakeVert,
        fragmentShader: /* glsl */ `
          uniform float uScale;
          uniform vec2 uStretch;
          uniform vec3 uOffset;
          varying vec3 vDir;
          ${GLSL_NOISE_LIB}
          void main() {
            vec3 d = normalize(vDir);
            vec3 stretched = vec3(d.x * uStretch.x, d.y * uStretch.y, d.z * uStretch.x);
            vec3 p = stretched * uScale + uOffset;
            float n = fbm3(p + vec3(fbm3(p * 1.25), 0.0, fbm3(p * 1.05))) * 0.5 + 0.5;
            float wisp = smoothstep(0.48, 0.94, n);
            gl_FragColor = vec4(wisp, 0.0, 0.0, 1.0);
          }
        `,
      });
      bakeMesh.material = cloudBakeMat2;
      bakeCam.renderTarget = cloudTarget2;
      bakeCam.update(renderer, bakeScene);
    }
  }

  bakeGeo.dispose();
  albedoBakeMat.dispose();
  normalBakeMat.dispose();
  cloudBakeMat?.dispose();
  cloudBakeMat2?.dispose();

  return {
    albedoTarget,
    normalTarget,
    cloudTarget,
    cloudTarget2,
    dispose: () => {
      albedoTarget.dispose();
      normalTarget.dispose();
      cloudTarget?.dispose();
      cloudTarget2?.dispose();
    },
  };
}

/**
 * Pre-bakes the ENTIRE silky-smooth deep-space sky dome ONCE into a CubeRenderTarget:
 * - Tilted Galactic Band (Pita Galaksi) with cosmic dust absorption lanes
 * - Galactic Core warm glow
 * - Up to 4 vivid 3-COLOR nebulae (supporting close-up dramatic clouds!)
 * - Host star + up to 3 companion stars (multi-star systems!)
 * Runtime skybox draw cost = 1 textureCube() tap! Zero shimmer, zero lag!
 */
export function bakeSpaceSkyCubeMap(
  renderer: THREE.WebGLRenderer,
  genome: PlanetGenome,
  isSoftwareGl: boolean,
): THREE.WebGLCubeRenderTarget {
  const faceSize = isSoftwareGl ? 256 : 512;
  const target = new THREE.WebGLCubeRenderTarget(faceSize, {
    type: THREE.UnsignedByteType,
    generateMipmaps: true,
    minFilter: THREE.LinearMipmapLinearFilter,
    magFilter: THREE.LinearFilter,
  });

  const sf = genome.lighting.starfield;
  const neb = genome.lighting.nebulae;
  const comp = genome.lighting.companionStars;
  const shapeIdx = (s?: string) => {
    switch (s) {
      case 'ring':
        return 1;
      case 'bipolar':
        return 2;
      case 'diffuse':
        return 3;
      case 'vortex':
        return 4;
      case 'pillar':
        return 5;
      case 'shockwave':
        return 6;
      default:
        return 0;
    }
  };
  const bandNormal = new THREE.Vector3(0, 1, 0)
    .applyEuler(new THREE.Euler(sf.bandTilt[0], sf.bandTilt[1], sf.bandTilt[2]))
    .normalize();

  const packNeb = (i: number) => ({
    dir: new THREE.Vector3(...(neb[i]?.dir ?? [0, 1, 0])).normalize(),
    params: new THREE.Vector4(
      neb[i]?.size ?? 3.0,
      neb[i]?.stretch ?? 1.0,
      neb[i]?.brightness ?? 0.0,
      shapeIdx(neb[i]?.shape),
    ),
    twist: neb[i]?.twist ?? 0.0,
    colA: new THREE.Color(neb[i]?.colorA ?? '#000000'),
    colB: new THREE.Color(neb[i]?.colorB ?? '#000000'),
    colC: new THREE.Color(neb[i]?.colorC ?? '#000000'),
  });
  const n0 = packNeb(0);
  const n1 = packNeb(1);
  const n2 = packNeb(2);
  const n3 = packNeb(3);
  const n4 = packNeb(4);
  const n5 = packNeb(5);
  const n6 = packNeb(6);

  const packStar = (i: number) => ({
    dir: new THREE.Vector3(...(comp[i]?.dir ?? [1, 0, 0])).normalize(),
    col: new THREE.Color(comp[i]?.color ?? '#000000'),
    params: new THREE.Vector2(comp[i]?.discSize ?? 320, comp[i] ? comp[i].intensity : 0),
  });
  const s1 = packStar(0);
  const s2 = packStar(1);
  const s3 = packStar(2);

  const bakeScene = new THREE.Scene();
  const bakeGeo = new THREE.BoxGeometry(2, 2, 2);
  const bakeMat = new THREE.ShaderMaterial({
    side: THREE.BackSide,
    uniforms: {
      uLightDir: { value: new THREE.Vector3(...genome.lighting.direction).normalize() },
      uStarColor: { value: new THREE.Color(genome.lighting.starColor) },
      uStarDim: { value: genome.lighting.starDimFactor },
      uSunDiscSize: { value: genome.lighting.sunDiscSize },
      uComp1Dir: { value: s1.dir },
      uComp1Col: { value: s1.col },
      uComp1Params: { value: s1.params },
      uComp2Dir: { value: s2.dir },
      uComp2Col: { value: s2.col },
      uComp2Params: { value: s2.params },
      uComp3Dir: { value: s3.dir },
      uComp3Col: { value: s3.col },
      uComp3Params: { value: s3.params },
      uBaseA: { value: new THREE.Color(genome.lighting.nebulaBaseA) },
      uBaseB: { value: new THREE.Color(genome.lighting.nebulaBaseB) },
      uIsNebulaCore: { value: genome.lighting.isNebulaCore ? 1.0 : 0.0 },
      uBandNormal: { value: bandNormal },
      uBandStrength: { value: sf.bandStrength },
      uDustStrength: { value: sf.dustStrength },
      uCoreDir: { value: new THREE.Vector3(...sf.coreDir).normalize() },
      uCoreColor: { value: new THREE.Color(sf.coreColor) },
      uCoreIntensity: { value: sf.coreIntensity },
      uSeedOffset: {
        value: new THREE.Vector3(
          genome.noiseOffset[0] * 0.14,
          genome.noiseOffset[1] * 0.14,
          genome.noiseOffset[2] * 0.14,
        ),
      },
      uN0Dir: { value: n0.dir },
      uN0Params: { value: n0.params },
      uN0Twist: { value: n0.twist },
      uN0ColA: { value: n0.colA },
      uN0ColB: { value: n0.colB },
      uN0ColC: { value: n0.colC },
      uN1Dir: { value: n1.dir },
      uN1Params: { value: n1.params },
      uN1Twist: { value: n1.twist },
      uN1ColA: { value: n1.colA },
      uN1ColB: { value: n1.colB },
      uN1ColC: { value: n1.colC },
      uN2Dir: { value: n2.dir },
      uN2Params: { value: n2.params },
      uN2Twist: { value: n2.twist },
      uN2ColA: { value: n2.colA },
      uN2ColB: { value: n2.colB },
      uN2ColC: { value: n2.colC },
      uN3Dir: { value: n3.dir },
      uN3Params: { value: n3.params },
      uN3Twist: { value: n3.twist },
      uN3ColA: { value: n3.colA },
      uN3ColB: { value: n3.colB },
      uN3ColC: { value: n3.colC },
      uN4Dir: { value: n4.dir },
      uN4Params: { value: n4.params },
      uN4Twist: { value: n4.twist },
      uN4ColA: { value: n4.colA },
      uN4ColB: { value: n4.colB },
      uN4ColC: { value: n4.colC },
      uN5Dir: { value: n5.dir },
      uN5Params: { value: n5.params },
      uN5Twist: { value: n5.twist },
      uN5ColA: { value: n5.colA },
      uN5ColB: { value: n5.colB },
      uN5ColC: { value: n5.colC },
      uN6Dir: { value: n6.dir },
      uN6Params: { value: n6.params },
      uN6Twist: { value: n6.twist },
      uN6ColA: { value: n6.colA },
      uN6ColB: { value: n6.colB },
      uN6ColC: { value: n6.colC },
    },
    vertexShader: /* glsl */ `
      varying vec3 vDir;
      void main() {
        vDir = position;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
      }
    `,
    fragmentShader: /* glsl */ `
      uniform vec3 uLightDir, uStarColor;
      uniform float uStarDim, uSunDiscSize, uIsNebulaCore;
      uniform vec3 uComp1Dir, uComp1Col, uComp2Dir, uComp2Col, uComp3Dir, uComp3Col;
      uniform vec2 uComp1Params, uComp2Params, uComp3Params;
      uniform vec3 uBaseA, uBaseB, uBandNormal, uCoreDir, uCoreColor, uSeedOffset;
      uniform float uBandStrength, uDustStrength, uCoreIntensity;
      uniform vec3 uN0Dir, uN1Dir, uN2Dir, uN3Dir, uN4Dir, uN5Dir, uN6Dir;
      uniform vec4 uN0Params, uN1Params, uN2Params, uN3Params, uN4Params, uN5Params, uN6Params;
      uniform float uN0Twist, uN1Twist, uN2Twist, uN3Twist, uN4Twist, uN5Twist, uN6Twist;
      uniform vec3 uN0ColA, uN0ColB, uN0ColC;
      uniform vec3 uN1ColA, uN1ColB, uN1ColC;
      uniform vec3 uN2ColA, uN2ColB, uN2ColC;
      uniform vec3 uN3ColA, uN3ColB, uN3ColC;
      uniform vec3 uN4ColA, uN4ColB, uN4ColC;
      uniform vec3 uN5ColA, uN5ColB, uN5ColC;
      uniform vec3 uN6ColA, uN6ColB, uN6ColC;
      varying vec3 vDir;
      ${GLSL_NOISE_LIB}

      // Returns rgb = ionized gas emission, a = dark cosmic dust extinction veil
      vec4 evalNebula(
        vec3 d,
        vec3 center,
        vec4 params,
        float twist,
        vec3 cA,
        vec3 cB,
        vec3 cC,
        float w1,
        float w2,
        float w3,
        float ridgeN
      ) {
        if (params.z < 0.01) return vec4(0.0);
        float dt = clamp(dot(d, center), -1.0, 1.0);
        float shape = params.w;
        float mask = 0.0;
        float darkDust = 0.0;

        vec3 upRef = abs(center.y) > 0.9 ? vec3(1.0, 0.0, 0.0) : vec3(0.0, 1.0, 0.0);
        vec3 tU = normalize(cross(upRef, center));
        vec3 tV = normalize(cross(center, tU));
        float u = dot(d, tU);
        float v = dot(d, tV);
        float ang = atan(v, u);

        if (shape < 0.5) {
          // 0: Sweeping triple-warped abstract ionized cosmic filaments
          float base = pow(max(1e-4, dt), max(0.6, params.x * 0.85));
          float fil = 1.0 - smoothstep(0.04, 0.38, abs(w1 * 0.85 + w2 * 0.55 - 0.12));
          float sharp = pow(max(1e-4, ridgeN), 2.1);
          mask = base * mix(smoothstep(-0.3, 0.68, w1 + w3 * 0.4) * 0.55, 0.25 + fil * 0.85 + sharp * 0.48, 0.72);
          darkDust = base * smoothstep(0.32, 0.85, -w2) * 0.42;
        } else if (shape < 1.5) {
          // 1: Asymmetric planetary ring shell + wispy torn arcs
          float ringPos = 0.7 + w2 * 0.14 + 0.06 * sin(ang * 3.0 + twist);
          float shD = (dt - ringPos) * (3.4 + params.x * 1.15);
          float shell = exp(-(shD * shD));
          float innerMist = pow(max(1e-4, dt), max(1.2, params.x * 1.65)) * 0.35;
          mask = (shell + innerMist) * smoothstep(-0.3, 0.68, w1 * 0.58 + w3 * 0.42);
        } else if (shape < 2.5) {
          // 2: Sculpted bipolar hourglass / butterfly wings with equatorial dust pinch
          float axis = abs(dot(d, center));
          float spread = abs(u * cos(twist) - v * sin(twist));
          float lobes = pow(max(1e-4, axis), max(0.7, params.x * 0.72)) * exp(-spread * spread * (2.6 + params.y * 1.9));
          float rimRidge = pow(max(1e-4, ridgeN), 1.8) * 0.55;
          mask = lobes * (smoothstep(-0.34, 0.65, w1 * 0.55 + w2 * 0.45) + rimRidge);
          darkDust = exp(-axis * axis * 18.0) * smoothstep(0.1, 0.6, abs(u) + abs(v)) * 0.52;
        } else if (shape < 3.5) {
          // 3: Lush close-up multi-octave diffuse mist + dark rift cuts
          float base = pow(max(1e-4, dt), max(0.65, params.x * 0.62));
          mask = base * smoothstep(-0.28, 0.74, w1 * 0.5 + w2 * 0.32 + w3 * 0.24);
          darkDust = base * smoothstep(0.4, 0.88, w3 * 0.7 - w1 * 0.5) * 0.48;
        } else if (shape < 4.5) {
          // 4: Abstract sheared nebula VORTEX / cyclone spiral curtains
          float rad = sqrt(max(0.0, 1.0 - dt * dt));
          float swirlAng = ang + twist + (1.0 - max(0.0, dt)) * (2.8 + params.y * 2.1) + w1 * 1.65;
          float curtains = pow(max(1e-4, 0.5 + 0.5 * sin(swirlAng * 3.0 + w2 * 2.8)), 2.4);
          float armSweep = pow(max(1e-4, 0.5 + 0.5 * cos(swirlAng * 2.0 - rad * 6.5 + w3 * 2.2)), 1.9);
          float env = pow(max(1e-4, dt), max(0.55, params.x * 0.65));
          mask = env * (curtains * 0.72 + armSweep * 0.58 + ridgeN * 0.36);
          darkDust = env * pow(max(1e-4, 0.5 + 0.5 * sin(swirlAng * 3.0 + 1.5)), 3.0) * 0.55;
        } else if (shape < 5.5) {
          // 5: Sculpted COSMIC PILLARS (towering dark elephant-trunk dust columns with blazing bright edges!)
          float env = pow(max(1e-4, dt), max(0.6, params.x * 0.68));
          float cT = cos(twist);
          float sT = sin(twist);
          float rx = u * cT - v * sT + w1 * 0.22;
          float ry = u * sT + v * cT + w2 * 0.22;
          float fingerWave = sin(rx * 14.0 + w3 * 3.2) * 0.16 + cos(rx * 25.0 - w2 * 2.4) * 0.08;
          float colHeight = ry - fingerWave;
          float colMask = smoothstep(-0.42, 0.38, colHeight) * exp(-abs(rx) * (2.6 + params.y * 0.9));
          float capD = (colHeight - 0.18) * 9.5;
          float brightCap = exp(-(capD * capD)) * exp(-abs(rx) * 2.2) * (0.65 + 0.35 * ridgeN);
          float ionizedVeil = env * (0.35 + 0.65 * ridgeN) * smoothstep(-0.2, 0.6, w1 + w2 * 0.5);
          mask = ionizedVeil * 0.55 + brightCap * 1.35 * env;
          darkDust = env * colMask * smoothstep(0.08, -0.35, colHeight - 0.08) * 0.78;
        } else {
          // 6: Expanding tangled SHOCKWAVE filaments & ionized blast arcs
          float base = pow(max(1e-4, dt), max(0.62, params.x * 0.7));
          float wAD = (dt - (0.62 + w1 * 0.18)) * 9.5;
          float wBD = (dt - (0.78 + w2 * 0.15)) * 12.0;
          float waveA = exp(-(wAD * wAD));
          float waveB = exp(-(wBD * wBD));
          float web = pow(max(1e-4, ridgeN), 2.4) * (0.6 + 0.4 * sin(ang * 5.0 + twist + w3 * 4.0));
          mask = base * (web * 0.85 + 0.22) + (waveA + waveB * 0.85) * smoothstep(-0.35, 0.65, w2 + w3 * 0.5);
          darkDust = base * smoothstep(0.42, 0.88, -w1) * 0.35;
        }

        float t1 = smoothstep(-0.38, 0.42, w2 + (1.0 - max(0.0, dt)) * 0.28);
        float t2 = smoothstep(-0.18, 0.62, w3 + ridgeN * 0.35 + (1.0 - max(0.0, dt)) * 0.42);
        vec3 col = mix(cA, cB, t1);
        col = mix(col, cC, t2 * 0.76);
        return vec4(col * mask * params.z * 0.96, clamp(darkDust * params.z, 0.0, 0.72));
      }

      vec3 evalStarGlow(vec3 d, vec3 dir, vec3 col, float discSize, float gain) {
        if (gain < 0.01) return vec3(0.0);
        float dt = max(1e-4, dot(d, dir));
        float halo = pow(dt, 14.0) * 0.12 + pow(dt, 58.0) * 0.28 + pow(dt, discSize) * 1.15;
        return col * halo * gain;
      }

      void main() {
        vec3 d = normalize(vDir);
        vec3 baseSpace = vec3(0.004, 0.006, 0.013);

        // Triple-warped curl-like silky noise for vivid abstract ionized tendrils
        vec3 p = d * 2.35 + uSeedOffset;
        vec3 q = vec3(
          fbm3(p + vec3(1.4, -2.1, 0.8)),
          fbm3(p + vec3(-3.2, 1.1, 2.7)),
          fbm3(p + vec3(2.3, 3.4, -1.6))
        );
        vec3 rWarp = vec3(
          fbm3(p * 1.6 + q * 1.4 + vec3(4.1, -1.8, 0.5)),
          fbm3(p * 1.6 + q * 1.4 + vec3(-2.7, 3.1, -2.2)),
          fbm3(p * 1.6 + q * 1.4 + vec3(0.9, -3.5, 4.4))
        );
        float w1 = fbm3(p + q * 1.3 + rWarp * 0.55);
        float w2 = fbm3(d * 4.6 + q * 0.95 - uSeedOffset * 1.1);
        float w3 = snoise(d * 9.8 + rWarp * 0.85 + uSeedOffset * 0.5);
        float ridgeN = 1.0 - abs(w1 * 0.65 + w3 * 0.35);
        float wisp = clamp((w1 * 0.52 + w2 * 0.32 + w3 * 0.16) * 0.5 + 0.5, 0.0, 1.0);

        // Airy deep-space contrast even inside Pusat Nebula so stars & dark voids shine through!
        float coreHazeMult = mix(0.42, 0.62, uIsNebulaCore);
        vec3 sky = baseSpace + mix(uBaseA, uBaseB, wisp) * smoothstep(0.24, 0.92, wisp) * coreHazeMult;
        if (uIsNebulaCore > 0.5) {
          sky += mix(uN0ColA, uN1ColB, clamp(w2 * 0.5 + 0.5, 0.0, 1.0)) * pow(max(1e-4, ridgeN), 3.0) * 0.16;
        }

        // Tilted Galactic Band with dark cosmic dust lanes
        float galLat = abs(dot(d, normalize(uBandNormal)));
        float gb1 = galLat * 3.6;
        float gb2 = galLat * 1.65;
        float gb3 = galLat * 7.8;
        float galBand = exp(-(gb1 * gb1)) * uBandStrength;
        float galWide = exp(-(gb2 * gb2)) * uBandStrength * 0.46;
        vec3 bandCol = mix(uBaseA, mix(uCoreColor, uN0ColB, 0.28) * 0.72, smoothstep(0.22, 0.85, w2 * 0.5 + 0.5));
        float dustNoise = clamp(fbm3(d * 6.2 + q * 1.3 - uSeedOffset) * 0.5 + 0.5, 0.0, 1.0);
        float dustLane = smoothstep(0.36, 0.82, dustNoise) * exp(-(gb3 * gb3)) * uDustStrength;
        sky += bandCol * (galBand * (0.4 + 0.6 * wisp) + galWide * 0.35) * 0.78;
        sky *= 1.0 - dustLane * 0.58;

        // Galactic Core warm starlight cloud
        if (uCoreIntensity > 0.01) {
          float cDot = max(1e-4, dot(d, normalize(uCoreDir)));
          float coreGlow = pow(cDot, 4.2) * 0.52 + pow(cDot, 13.0) * 0.78;
          sky += uCoreColor * coreGlow * uCoreIntensity * (0.74 + 0.26 * wisp);
        }

        // Up to 7 abstract multi-hue nebulae with dust absorption & bright ionization ridges
        vec4 nRes0 = evalNebula(d, uN0Dir, uN0Params, uN0Twist, uN0ColA, uN0ColB, uN0ColC, w1, w2, w3, ridgeN);
        vec4 nRes1 = evalNebula(d, uN1Dir, uN1Params, uN1Twist, uN1ColA, uN1ColB, uN1ColC, w2, w3, w1, ridgeN);
        vec4 nRes2 = evalNebula(d, uN2Dir, uN2Params, uN2Twist, uN2ColA, uN2ColB, uN2ColC, w3, w1, w2, ridgeN);
        vec4 nRes3 = evalNebula(d, uN3Dir, uN3Params, uN3Twist, uN3ColA, uN3ColB, uN3ColC, -w1, w2, w3, ridgeN);
        vec4 nRes4 = evalNebula(d, uN4Dir, uN4Params, uN4Twist, uN4ColA, uN4ColB, uN4ColC, w2, -w1, w3, ridgeN);
        vec4 nRes5 = evalNebula(d, uN5Dir, uN5Params, uN5Twist, uN5ColA, uN5ColB, uN5ColC, -w3, w1, w2, ridgeN);
        vec4 nRes6 = evalNebula(d, uN6Dir, uN6Params, uN6Twist, uN6ColA, uN6ColB, uN6ColC, w1, -w3, w2, ridgeN);

        float nebExtinct = clamp(nRes0.a + nRes1.a + nRes2.a + nRes3.a + nRes4.a + nRes5.a + nRes6.a, 0.0, 0.78);
        sky *= (1.0 - nebExtinct);
        sky += nRes0.rgb + nRes1.rgb + nRes2.rgb + nRes3.rgb + nRes4.rgb + nRes5.rgb + nRes6.rgb;

        // Host star (0.0 for starless Rogue Planets!) + up to 3 companion stars!
        sky += evalStarGlow(d, normalize(uLightDir), uStarColor, uSunDiscSize, clamp(uStarDim, 0.0, 1.45));
        sky += evalStarGlow(d, normalize(uComp1Dir), uComp1Col, uComp1Params.x, uComp1Params.y);
        sky += evalStarGlow(d, normalize(uComp2Dir), uComp2Col, uComp2Params.x, uComp2Params.y);
        sky += evalStarGlow(d, normalize(uComp3Dir), uComp3Col, uComp3Params.x, uComp3Params.y);

        // Soft filmic roll-off so vivid close nebulae & stars never clip harsh white
        sky = sky / (sky + vec3(0.92)) * 1.42;
        gl_FragColor = vec4(sky, 1.0);
      }
    `,
  });

  const bakeMesh = new THREE.Mesh(bakeGeo, bakeMat);
  bakeScene.add(bakeMesh);
  const bakeCam = new THREE.CubeCamera(0.1, 10, target);
  bakeCam.update(renderer, bakeScene);

  bakeGeo.dispose();
  bakeMat.dispose();
  return target;
}

/**
 * Deep-Sky Algorithmic Galaxy, Exotic Remnant, & Spacetime-Lensing Black Hole Shader:
 * - Black Holes render with real Schwarzschild spacetime gravitational lensing bending `uSkyMap`
 *   around the Event Horizon, smeared Einstein star arcs, & gravitational redshift chromatic fringes
 * - Exotic cosmic bodies: Pulsar / Magnetar, Planetary Nebula, Supernova Remnant, Globular Cluster
 * - Broken, uneven, flocculent spiral arms, resonance rings, & colliding twin galaxy bridges
 */
export function createGalaxyMaterial(
  body: DistantBodySpec,
  noiseTex: THREE.DataTexture,
  skyTex?: THREE.CubeTexture,
): THREE.ShaderMaterial {
  const bhMode =
    body.kind === 'blackhole-lensed'
      ? 1
      : body.kind === 'blackhole-quasar'
        ? 2
        : body.kind === 'blackhole-feeding'
          ? 3
          : body.kind === 'blackhole-lens'
            ? 4
            : 0;

  const exoticMode =
    body.kind === 'pulsar'
      ? 1
      : body.kind === 'planetary-nebula'
        ? 2
        : body.kind === 'supernova-remnant'
          ? 3
          : body.kind === 'globular-cluster'
            ? 4
            : 0;

  return new THREE.ShaderMaterial({
    transparent: true,
    depthWrite: false,
    blending: body.isBlackHole ? THREE.NormalBlending : THREE.AdditiveBlending,
    side: THREE.DoubleSide,
    uniforms: {
      uTime: { value: 0 },
      uWander: { value: new THREE.Vector4(0, 0, 0, 0) },
      uNoiseTex: { value: noiseTex },
      uSkyMap: { value: skyTex ?? null },
      uHasSkyMap: { value: skyTex ? 1.0 : 0.0 },
      uLensStrength: { value: body.lensStrength },
      uColorCore: { value: new THREE.Color(body.colorA) },
      uColorArms: { value: new THREE.Color(body.colorB) },
      uColorKnots: { value: new THREE.Color(body.colorC) },
      uColorRim: { value: new THREE.Color(body.colorD) },
      uArms: { value: body.armCount },
      uWinding: { value: body.winding },
      uBulge: { value: body.bulgeSize },
      uBarStrength: { value: body.barStrength },
      uEllipMix: { value: body.ellipticalMix },
      uRingWeight: { value: body.ringWeight },
      uRingRadius: { value: body.ringRadius },
      uChaosWeight: { value: body.chaosWeight },
      uWarp: { value: body.warpAmount },
      uArmSharp: { value: body.armSharpness },
      uArmBreakage: { value: body.armBreakage },
      uLobeAsym: { value: body.lobeAsymmetry },
      uClump: { value: body.clumpiness },
      uCoreOffset: { value: new THREE.Vector2(...body.coreOffset) },
      uHasCompanion: { value: body.hasCompanion ? 1.0 : 0.0 },
      uCompOffset: { value: new THREE.Vector2(...body.companionOffset) },
      uCompScale: { value: Math.max(0.25, body.companionScale) },
      uBridgeStrength: { value: body.bridgeStrength },
      uBhMode: { value: bhMode },
      uExoticMode: { value: exoticMode },
      uJetAngle: { value: body.jetAngle },
      uJetPower: { value: body.jetPower },
      uSpinSpeed: { value: body.spinSpeed },
      uDustStrength: { value: body.dustStrength },
      uBrightness: { value: body.brightness },
      uSeed: { value: body.seed },
    },
    vertexShader: /* glsl */ `
      varying vec2 vUv;
      varying vec3 vWorldPos;
      varying vec3 vPlaneRight;
      varying vec3 vPlaneUp;
      void main() {
        vUv = uv;
        vec4 worldPos = modelMatrix * vec4(position, 1.0);
        vWorldPos = worldPos.xyz;
        vPlaneRight = normalize((modelMatrix * vec4(1.0, 0.0, 0.0, 0.0)).xyz);
        vPlaneUp = normalize((modelMatrix * vec4(0.0, 1.0, 0.0, 0.0)).xyz);
        gl_Position = projectionMatrix * viewMatrix * worldPos;
      }
    `,
    fragmentShader: /* glsl */ `
      uniform float uTime;
      uniform vec4 uWander;
      uniform sampler2D uNoiseTex;
      uniform samplerCube uSkyMap;
      uniform float uHasSkyMap, uLensStrength;
      uniform vec3 uColorCore, uColorArms, uColorKnots, uColorRim;
      uniform float uArms, uWinding, uBulge, uBarStrength;
      uniform float uEllipMix, uRingWeight, uRingRadius, uChaosWeight, uWarp, uArmSharp;
      uniform float uArmBreakage, uLobeAsym, uClump;
      uniform vec2 uCoreOffset, uCompOffset;
      uniform float uHasCompanion, uCompScale, uBridgeStrength;
      uniform int uBhMode, uExoticMode;
      uniform float uJetAngle, uJetPower;
      uniform float uSpinSpeed, uDustStrength, uBrightness, uSeed;
      varying vec2 vUv;
      varying vec3 vWorldPos;
      varying vec3 vPlaneRight;
      varying vec3 vPlaneUp;

      float distToSegment(vec2 p, vec2 a, vec2 b) {
        vec2 pa = p - a, ba = b - a;
        float h = clamp(dot(pa, ba) / max(0.0001, dot(ba, ba)), 0.0, 1.0);
        return length(pa - ba * h);
      }

      void main() {
        vec2 pRaw = vUv * 2.0 - 1.0;
        float rEdge = length(pRaw);
        if (rEdge > 0.99) discard;

        vec2 seedOff = vec2(uSeed * 0.017, uSeed * 0.031);
        float outerFade = pow(max(0.0, 1.0 - smoothstep(0.26, 0.97, rEdge)), 2.4);

        // ============================================================
        // BRANCH A: RELATIVISTIC BLACK HOLES + SPACETIME LENSING FILTER
        // ============================================================
        if (uBhMode > 0) {
          float rHorizon = uBhMode == 4 ? 0.135 : 0.152;
          vec2 p = pRaw;
          float r = length(p);
          float ang = atan(p.y, p.x);

          // Real Schwarzschild Spacetime Deflection + Kerr Frame-Dragging Warp on Skybox (nebulae, stars & galactic band!)
          float lensFade = smoothstep(0.98, rHorizon * 1.15, r);
          vec3 lensedBg = vec3(0.0);
          float lensBgAlpha = 0.0;
          if (uHasSkyMap > 0.5 && r > rHorizon * 0.9 && lensFade > 0.002) {
            vec3 viewDir = normalize(vWorldPos - cameraPosition);
            vec2 rad2D = p / max(0.0001, r);
            vec3 radialW = normalize(rad2D.x * vPlaneRight + rad2D.y * vPlaneUp);
            vec3 tangentW = normalize(-rad2D.y * vPlaneRight + rad2D.x * vPlaneUp);

            float rs = rHorizon * 1.16;
            float bRatio = rs / max(r, rs * 0.88);
            // Stronger curved bending pulling background nebulae & starfield smoothly into an Einstein arc
            float deflect = pow(max(1e-4, bRatio), 1.38) * 0.88 * uLensStrength * lensFade;
            float swirl = pow(max(1e-4, bRatio), 1.95) * 0.42 * sign(uSpinSpeed + 0.0001) * uLensStrength * lensFade;

            // Chromatic gravitational refraction / dispersion near the Einstein sphere
            float disp = deflect * 0.085 * pow(max(1e-4, bRatio), 1.1);
            vec3 dirR = normalize(viewDir - radialW * (deflect + disp) + tangentW * swirl);
            vec3 dirG = normalize(viewDir - radialW * deflect + tangentW * swirl);
            vec3 dirB = normalize(viewDir - radialW * max(0.0, deflect - disp) + tangentW * swirl);

            lensedBg = vec3(
              textureCube(uSkyMap, dirR).r,
              textureCube(uSkyMap, dirG).g,
              textureCube(uSkyMap, dirB).b
            );
            // Subtle gravitational magnification boost right near the Einstein ring
            float eRing = (r - rHorizon * 1.48) * 9.5;
            float magBoost = 1.0 + exp(-(eRing * eRing)) * 0.34 * uLensStrength;
            lensedBg *= magBoost;

            // Tangentially smeared Einstein star-arcs pulled from surrounding stars!
            float arcNoise = texture2D(uNoiseTex, vec2(ang * 0.42 + swirl * 0.6, log(max(r, 0.06)) * 2.1) + seedOff).r;
            float aBand = (r - rHorizon * 1.56) * 10.5;
            float arcBand = exp(-(aBand * aBand)) * smoothstep(0.66, 0.95, arcNoise);
            lensedBg += mix(uColorRim, vec3(0.95, 0.97, 1.0), 0.55) * arcBand * (0.48 + 0.28 * uLensStrength);

            // Subtle gravitational redshift rim just outside the photon sphere
            float eShim = (r - rHorizon * 1.32) * 14.5;
            float einsteinShimmer = exp(-(eShim * eShim)) * 0.28 * uLensStrength;
            lensedBg += mix(uColorRim, uColorArms, 0.45) * einsteinShimmer;

            lensBgAlpha = pow(max(1e-4, lensFade), 1.45) * 0.94;
          }

          // Swirling accretion coordinates with non-periodic wander turbulence
          float flow = uTime * uSpinSpeed + uWander.x * 0.25;
          vec2 diskP = vec2(p.x, p.y * (uBhMode == 2 ? 2.6 : 3.2));
          float rDisk = length(diskP);
          float swAng = atan(diskP.y, diskP.x) + flow / (0.18 + rDisk * 0.95);
          vec4 nAcc = texture2D(uNoiseTex, vec2(cos(swAng) * rDisk * 1.4, sin(swAng) * rDisk * 1.4) + seedOff + uWander.xy * 0.04);
          vec4 nFine = texture2D(uNoiseTex, p * 2.8 + vec2(flow * 0.18, -flow * 0.12) + seedOff);

          // Pitch-black shadow + razor-thin luminous photon ring
          float shadowMask = 1.0 - smoothstep(rHorizon * 0.93, rHorizon * 1.04, r);
          float photonRing = exp(-pow((r - rHorizon * 1.09) * 52.0, 2.0)) * (0.85 + 0.35 * nFine.r);
          float outerLensHalo = exp(-pow((r - rHorizon * 1.42) * 13.0, 2.0)) * (uBhMode == 4 ? 1.1 : 0.45);

          // Doppler relativistic beaming (approaching side glows hotter & brighter!)
          float doppler = 0.62 + 0.58 * cos(ang - uJetAngle + 1.57);

          vec3 col = vec3(0.0);
          float glowAlpha = 0.0;

          if (uBhMode == 1 || uBhMode == 2 || uBhMode == 3) {
            float diskRing = smoothstep(rHorizon * 1.02, rHorizon * 1.24, rDisk) * exp(-max(0.0, rDisk - rHorizon * 1.25) * 3.6);
            float diskStreak = 0.52 + 0.48 * nAcc.r * (0.65 + 0.35 * sin(rDisk * 38.0 - flow * 2.4 + nFine.g * 3.5));
            float diskLight = diskRing * diskStreak * doppler;

            float lensBand = exp(-pow((r - rHorizon * 1.36) * 13.5, 2.0)) * smoothstep(0.18, 0.78, abs(p.y) / max(0.02, r));
            float lowerBand = exp(-pow((r - rHorizon * 1.26) * 18.0, 2.0)) * smoothstep(0.28, 0.85, -p.y / max(0.02, r)) * 0.72;
            float lensedArc = (lensBand + lowerBand) * (0.68 + 0.32 * nFine.a) * (uBhMode == 1 ? 1.35 : 0.88);

            col += mix(uColorArms, uColorCore, clamp(diskLight * 0.85, 0.0, 1.0)) * diskLight * 1.65;
            col += mix(uColorArms, uColorCore, 0.55) * lensedArc * doppler;
            glowAlpha += (diskLight + lensedArc * 0.85);
          }

          if (uBhMode == 2) {
            vec2 jDir = vec2(cos(uJetAngle), sin(uJetAngle));
            vec2 jPerp = vec2(-jDir.y, jDir.x);
            float along = dot(p, jDir);
            float across = abs(dot(p, jPerp));
            float absAlong = abs(along);
            float coneW = 0.022 + absAlong * 0.095;
            float jetCore = exp(-pow(across / coneW, 2.0)) * smoothstep(rHorizon * 0.85, rHorizon * 1.6, absAlong) * exp(-absAlong * 1.85);
            float jetKnots = 0.62 + 0.55 * texture2D(uNoiseTex, vec2(absAlong * 3.2 - uTime * 0.32, across * 6.0) + seedOff).r;
            float jetL = jetCore * jetKnots * uJetPower * 1.55;
            col += mix(uColorKnots, uColorCore, smoothstep(0.0, 0.55, jetCore)) * jetL;
            glowAlpha += jetL * 0.9;
          }

          if (uBhMode == 3 && uHasCompanion > 0.5) {
            vec2 compP = p - uCompOffset * 0.72;
            float compR = length(compP);
            float compBlob = exp(-compR * compR * 36.0) * (0.75 + 0.25 * nFine.b);
            vec2 midCtrl = mix(vec2(0.0), uCompOffset * 0.72, 0.5) + vec2(-uCompOffset.y, uCompOffset.x) * 0.22;
            float dStream = min(distToSegment(p, vec2(0.0), midCtrl), distToSegment(p, midCtrl, uCompOffset * 0.72));
            float stream = exp(-dStream * dStream * 68.0) * (0.55 + 0.45 * nAcc.g) * smoothstep(rHorizon * 0.95, rHorizon * 1.4, r);
            col += uColorKnots * (compBlob * 1.15 + stream * 1.35);
            glowAlpha += (compBlob + stream) * 0.9;
          }

          if (uBhMode == 4) {
            float einstein = exp(-pow((r - rHorizon * 1.48) * 24.0, 2.0)) * (0.75 + 0.25 * sin(ang * 3.0 + uWander.z * 2.0));
            float shimmer = texture2D(uNoiseTex, vec2(ang * 0.45, r * 3.0 - uTime * 0.04) + seedOff).r;
            col += mix(uColorRim, uColorKnots, shimmer) * (einstein * 1.15 + outerLensHalo * 0.55);
            glowAlpha += (einstein + outerLensHalo * 0.5);
          }

          col += mix(uColorCore, vec3(1.0), 0.55) * photonRing * 1.55;
          col += uColorRim * outerLensHalo * 0.55;
          col *= outerFade * uBrightness;
          col = (col / (col + vec3(0.9))) * 1.42;

          // Combine warped lensed spacetime background + black hole emission + pitch-black horizon shadow
          vec3 finalCol = (lensedBg + col) * (1.0 - shadowMask);
          float bhAlpha = clamp(max(shadowMask, max(lensBgAlpha, max(col.r, max(col.g, col.b)) * 1.35 + glowAlpha * 0.35)), 0.0, 1.0);
          float alpha = bhAlpha * smoothstep(0.985, 0.9, rEdge);
          if (alpha < 0.004) discard;
          gl_FragColor = vec4(finalCol, alpha);
          return;
        }

        // ============================================================
        // BRANCH B: EXOTIC DEEP-SKY OBJECTS (PULSAR, PN, SNR, CLUSTER)
        // ============================================================
        if (uExoticMode > 0) {
          vec2 p = pRaw;
          float r = length(p);
          float ang = atan(p.y, p.x);
          vec4 nA = texture2D(uNoiseTex, p * 1.4 + seedOff);
          vec4 nB = texture2D(uNoiseTex, p * 3.1 - seedOff + vec2(nA.r, nA.g) * 0.35);
          vec4 nFine = texture2D(uNoiseTex, p * 6.5 + seedOff * 1.7);
          vec3 col = vec3(0.0);

          if (uExoticMode == 1) {
            // Pulsar / Magnetar: intense magnetosphere core, sweeping lighthouse beams & bow-shock wind nebula
            float beamAngle = uJetAngle + sin(uTime * 0.9 + uWander.x * 0.5) * 0.08;
            vec2 bDir = vec2(cos(beamAngle), sin(beamAngle));
            vec2 bPerp = vec2(-bDir.y, bDir.x);
            float along = dot(p, bDir);
            float across = abs(dot(p, bPerp));
            float coneW = 0.014 + abs(along) * 0.075;
            float pulseBeat = 0.78 + 0.22 * sin(uTime * 7.5 + abs(along) * 4.0);
            float beam = exp(-pow(across / coneW, 2.0)) * exp(-abs(along) * 1.95) * pulseBeat * (1.1 + 0.5 * uJetPower);

            float torus = exp(-pow((r - 0.22) * 11.0, 2.0)) * (0.55 + 0.45 * sin(ang * 2.0 + nB.r * 3.0)) * exp(-abs(along) * 6.0);
            float windShell = exp(-r * 3.6) * (0.45 + 0.55 * nB.g);
            float coreStar = exp(-r * r * 190.0) * 2.2;

            col = uColorCore * (coreStar + beam * 1.35)
                + uColorArms * (torus * 1.25 + windShell * 0.65)
                + uColorKnots * (beam * 0.55 + exp(-pow((r - 0.35) * 7.5, 2.0)) * nA.b * 0.65);
          } else if (uExoticMode == 2) {
            // Planetary Nebula: luminous white dwarf + multi-shell glowing hourglass / ring ionization layers
            float warp = (nA.r - 0.5) * 0.14 + (nB.g - 0.5) * 0.08;
            float rW = r + warp;
            float innerShell = exp(-pow((rW - 0.23) * 12.5, 2.0)) * (0.72 + 0.28 * nB.r);
            float outerShell = exp(-pow((rW - 0.46) * 8.2, 2.0)) * (0.62 + 0.38 * nA.b);
            float bipolarLobe = exp(-abs(p.y * cos(uJetAngle) - p.x * sin(uJetAngle)) * 4.2) * exp(-rW * 2.8) * (0.5 + 0.5 * nB.a);
            float radSpokes = pow(0.5 + 0.5 * cos(ang * 12.0 + nA.r * 5.0), 3.0) * smoothstep(0.12, 0.48, r) * exp(-r * 2.4);
            float centralStar = exp(-r * r * 165.0) * 1.9;

            col = uColorCore * centralStar
                + uColorArms * (innerShell * 1.35 + bipolarLobe * 0.75)
                + uColorRim * (outerShell * 1.35 + radSpokes * 0.55)
                + uColorKnots * (innerShell * outerShell * 1.8 + nB.b * exp(-r * 3.8) * 0.45);
          } else if (uExoticMode == 3) {
            // Supernova Remnant: shattered cosmic blast shell + chaotic tangled synchrotron shock filaments
            float shockR = 0.48 + (nA.r - 0.5) * 0.16 + (nB.g - 0.5) * 0.09;
            float outerBlast = exp(-pow((r - shockR) * 10.5, 2.0)) * (0.6 + 0.4 * smoothstep(0.2, 0.85, nB.a));
            float filamentA = pow(max(0.0, 1.0 - abs(nB.r * 2.0 - 1.0) * 2.1), 2.4) * exp(-r * 2.2);
            float filamentB = pow(max(0.0, 1.0 - abs(nFine.g * 2.0 - 1.0) * 2.2), 2.6) * exp(-r * 2.6);
            float innerKnots = exp(-r * 3.4) * smoothstep(0.52, 0.92, nB.b) * 1.2;
            float pulsarDot = exp(-r * r * 180.0) * 1.1;

            col = uColorCore * (pulsarDot + innerKnots * 0.75)
                + uColorArms * (filamentA * 1.45 + outerBlast * 0.85)
                + uColorKnots * (filamentB * 1.35 + innerKnots)
                + uColorRim * outerBlast * 1.15;
          } else {
            // Globular Cluster: ultra-dense sparkling golden & blue-straggler ancient star swarm
            float kingProfile = pow(1.0 + (r * r) / 0.022, -1.65);
            float sparkle1 = smoothstep(0.58, 0.96, nFine.r) * exp(-r * 2.6);
            float sparkle2 = smoothstep(0.64, 0.98, texture2D(uNoiseTex, p * 12.5 - seedOff).g) * exp(-r * 2.1);
            float sparkle3 = smoothstep(0.72, 0.99, texture2D(uNoiseTex, p * 22.0 + seedOff * 2.0).b) * exp(-r * 1.75);
            float resolvedStars = sparkle1 * 1.3 + sparkle2 * 1.55 + sparkle3 * 1.85;

            col = uColorCore * (kingProfile * 1.45 + sparkle1 * 0.75)
                + uColorArms * (kingProfile * 0.55 + sparkle2 * 0.95)
                + uColorKnots * sparkle3 * 0.95;
            col += mix(uColorCore, vec3(1.0), 0.45) * resolvedStars * 0.35;
          }

          col *= outerFade * uBrightness;
          col = (col / (col + vec3(0.86))) * 1.44;
          float alpha = clamp(max(col.r, max(col.g, col.b)) * 1.25, 0.0, 1.0) * outerFade;
          if (alpha < 0.004) discard;
          gl_FragColor = vec4(col, alpha);
          return;
        }

        // ============================================================
        // BRANCH C: BROKEN REALISTIC SPIRALS, RINGS, & TWIN GALAXIES
        // ============================================================
        vec2 p = pRaw - uCoreOffset * (1.0 - smoothstep(0.45, 0.95, rEdge));
        float r = length(p);

        // Glacial differential rotation + subtle wander shimmer (NO fast pinwheel spin!)
        float rotOffset = (uTime * uSpinSpeed + uWander.x * 0.008) / (0.28 + r * 0.95);
        float cR = cos(rotOffset);
        float sR = sin(rotOffset);
        vec2 pRot = vec2(p.x * cR - p.y * sR, p.x * sR + p.y * cR);

        // Asymmetric galactic warp & non-circular outer bending
        float lobeBend = 1.0 + uLobeAsym * 0.24 * sin(atan(pRot.y, pRot.x) * 2.0 + r * 2.8 + uSeed);
        vec2 pBent = pRot * vec2(lobeBend, 1.0 / max(0.7, lobeBend));
        float rWarp = length(pBent);
        float ang = atan(pBent.y, pBent.x);

        vec4 nA = texture2D(uNoiseTex, pRot * 0.72 + seedOff);
        vec2 flowUv = pRot * (1.45 + uWarp * 0.65) + vec2(nA.r - 0.5, nA.g - 0.5) * (0.36 + uWarp * 0.42);
        vec4 nB = texture2D(uNoiseTex, flowUv - seedOff * 0.5);
        vec2 ribbonUv = pRot * 2.8 + vec2(nB.b - 0.5, nA.a - 0.5) * (0.5 + uWarp * 0.46);
        vec4 nC = texture2D(uNoiseTex, ribbonUv + seedOff * 1.3);
        vec4 nStars = texture2D(uNoiseTex, pRot * 4.3 + vec2(uSeed * 0.07));

        float warpField = (nA.r - 0.5) * (0.85 + uWarp * 0.95) + (nB.g - 0.5) * (0.48 + uWarp * 0.55);

        // 1) Central Galactic Bulge + Elliptical Halo
        float core = exp(-r * r / max(0.005, uBulge * uBulge * 0.19));
        float coreHalo = exp(-r * 3.1) * 0.5;
        float ellipHalo = exp(-pow(rWarp * 2.45, 0.84)) * (0.72 + 0.28 * nA.r) * uEllipMix;

        // 2) Broken, discontinuous, uneven thick/thin Spiral Arms & branching Spurs!
        float barCoord = clamp((r - 0.04) / max(0.18, uBulge * 1.6), 0.0, 1.0);
        float barShape = exp(-abs(pRot.y) * 14.0) * (1.0 - smoothstep(0.12, 0.44, abs(pRot.x))) * uBarStrength;

        float logR = log(max(rWarp, 0.045));
        float radKink = 0.28 * sin(rWarp * 11.5 + uSeed) + (nB.b - 0.5) * 1.35 * uArmBreakage;
        float phase = ang * max(1.0, uArms) - logR * uWinding * max(1.0, uArms) + warpField * (2.4 + uWarp) + radKink + barCoord * uBarStrength * 0.65;

        float localSharp = uArmSharp * mix(0.62, 2.25, nA.b);
        float armGap = smoothstep(0.14 + uArmBreakage * 0.36, 0.76, nB.r * 0.58 + nC.g * 0.42);
        float arm = pow(0.5 + 0.5 * cos(phase), localSharp) * mix(1.0, armGap, uArmBreakage * 0.88);
        float spurA = pow(0.5 + 0.5 * cos(phase * 1.72 + 1.25 + nB.r * 3.4), localSharp * 1.2) * smoothstep(0.28, 0.82, nC.r) * 0.55;
        float spurB = pow(0.5 + 0.5 * cos(phase * 0.64 - 0.9 + nA.g * 2.8), uArmSharp) * smoothstep(0.35, 0.86, nB.a) * 0.34;
        float disk = exp(-r * 2.05) * (0.38 + 0.62 * nA.a);
        float spiralMask = clamp(1.0 - uEllipMix * 0.78 - uChaosWeight * 0.35, 0.1, 1.0);

        // 3) Broken Imperfect Resonance Ring (uneven thick/thin + real gaps!)
        float ringWobble = (nB.r - 0.5) * 0.18 * (0.45 + uWarp) + 0.04 * sin(ang * 3.0 + uSeed);
        float ringThick = mix(0.065, 0.16, nA.b);
        float ringDist = (rWarp - uRingRadius + ringWobble) / ringThick;
        float ringGap = smoothstep(0.18 + uArmBreakage * 0.34, 0.78, nC.g * 0.6 + nB.a * 0.4);
        float ringBand = exp(-ringDist * ringDist) * (0.48 + 0.52 * nC.g) * mix(1.0, ringGap, 0.82) * uRingWeight;

        // 4) Abstract / Colliding Tidal Ribbons
        float ribbonA = pow(max(0.0, 1.0 - abs(nB.r * 2.0 - 1.0) * 1.65), 1.85);
        float ribbonB = pow(max(0.0, 1.0 - abs(nC.b * 2.0 - 1.0) * 1.85), 2.1);
        float tidalSweep = pow(0.5 + 0.5 * sin(ang * 2.0 + warpField * 5.2 + r * 5.4), 2.6);
        float chaosField = (ribbonA * 0.75 + ribbonB * 0.65 + tidalSweep * 0.55) * exp(-r * 1.45) * uChaosWeight;

        // 5) Interacting Companion Galaxy + Curved Luminous Tidal Bridge!
        float compLight = 0.0;
        float compCore = 0.0;
        float bridgeLight = 0.0;
        if (uHasCompanion > 0.5) {
          vec2 p2 = (pRaw - uCompOffset) / uCompScale;
          float r2 = length(p2);
          float a2 = atan(p2.y, p2.x) - log(max(r2, 0.05)) * 2.4 + nB.r * 1.8;
          float arm2 = pow(0.5 + 0.5 * cos(a2 * 2.0), 2.1) * smoothstep(0.2, 0.78, nC.r);
          compCore = exp(-r2 * r2 / 0.028) * 1.2;
          compLight = (arm2 * 0.85 + 0.32 * nA.g) * exp(-r2 * 2.2);

          vec2 ctrl = mix(uCoreOffset, uCompOffset, 0.5) + vec2(-uCompOffset.y, uCompOffset.x) * 0.32;
          float dBr = min(distToSegment(pRaw, uCoreOffset, ctrl), distToSegment(pRaw, ctrl, uCompOffset));
          bridgeLight = exp(-dBr * dBr * 32.0) * (0.45 + 0.55 * nB.a) * uBridgeStrength;
        }

        // Dark dust absorption lanes interwoven through arms & bridge
        float dustBand = pow(0.5 + 0.5 * cos(phase - 0.62), 3.4) * smoothstep(0.22, 0.84, nB.r);
        float dustChaos = smoothstep(0.54, 0.88, nC.r) * uChaosWeight;
        float dust = clamp((dustBand + dustChaos * 0.55) * uDustStrength, 0.0, 0.74);

        // Clumpy H-II nebular star-forming knots & sparkling stars
        float h2Knots = ((arm + spurA) * spiralMask + ringBand * 0.9 + chaosField * 0.65 + bridgeLight * 0.85)
          * smoothstep(0.56 - uClump * 0.18, 0.92, nB.a)
          * smoothstep(0.08, 0.28, r)
          * (1.0 - smoothstep(0.7, 0.97, r));
        float stars = (arm * spiralMask + ringBand + chaosField + ellipHalo * 0.5 + compLight)
          * smoothstep(0.64, 0.96, nStars.b) * (0.65 + uClump * 0.75);

        float mainLight = ((arm + spurA + spurB) * disk * spiralMask + ringBand * 1.15 + ellipHalo * 0.85) * (1.0 - dust * 0.68);
        vec3 col = uColorArms * (mainLight * 1.32 + stars * 1.15 + compLight * 0.95);
        col += uColorRim * (chaosField * 1.38 + bridgeLight * 1.15 + smoothstep(0.25, 0.82, r) * (ringBand + arm * spiralMask * 0.45) * 0.58) * (1.0 - dust * 0.42);
        col += uColorKnots * h2Knots * (1.15 + uClump * 0.55);
        col += uColorCore * (core * (1.42 - uChaosWeight * 0.35) + compCore + barShape * 0.85 + coreHalo * (0.65 + 0.32 * arm));
        col += mix(uColorArms, uColorRim, 0.5) * exp(-r * 3.4) * 0.22;
        col *= outerFade * uBrightness;

        col = (col / (col + vec3(0.86))) * 1.44;
        float alpha = clamp(max(col.r, max(col.g, col.b)) * 1.25, 0.0, 1.0) * outerFade;
        if (alpha < 0.004) discard;
        gl_FragColor = vec4(col, alpha);
      }
    `,
  });
}

/** Ultra-fast 1-tap baked sky dome material. */
export function createSpaceBackdropMaterial(
  skyTarget: THREE.WebGLCubeRenderTarget,
): THREE.ShaderMaterial {
  return new THREE.ShaderMaterial({
    side: THREE.BackSide,
    depthWrite: false,
    uniforms: {
      uSkyMap: { value: skyTarget.texture },
    },
    vertexShader: /* glsl */ `
      varying vec3 vDir;
      void main() {
        vDir = normalize(position);
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
      }
    `,
    fragmentShader: /* glsl */ `
      uniform samplerCube uSkyMap;
      varying vec3 vDir;
      void main() {
        gl_FragColor = vec4(textureCube(uSkyMap, normalize(vDir)).rgb, 1.0);
      }
    `,
  });
}

/**
 * Live Planet Shader with:
 * - Pre-baked cubemap base (instant 60 FPS)
 * - Fast shared-texture micro-detail LOD in camera-facing cone (NO 3D noise loop!)
 * - Dual-star lighting (host star + brightest companion star!)
 * - Silky-smooth Rayleigh/Mie terminator & ring penumbra shadow
 * - Smooth organic storm lightning (NO square cells!)
 */
export function createFastPlanetMaterial(
  genome: PlanetGenome,
  baked: BakedPlanetTextures,
  noiseTex: THREE.DataTexture,
): THREE.ShaderMaterial {
  const ring = genome.rings;
  const comp = getPrimaryCompanion(genome);
  const stormCenters = [0, 1, 2, 3].map((i) =>
    genome.storms[i] ? new THREE.Vector3(...genome.storms[i].center).normalize() : new THREE.Vector3(0, 1, 0),
  );
  const stormData = [0, 1, 2, 3].map((i) =>
    genome.storms[i]
      ? new THREE.Vector3(genome.storms[i].size, genome.storms[i].intensity, genome.storms[i].spinDir)
      : new THREE.Vector3(0.01, 0, 1),
  );
  const stormMorph = [0, 1, 2, 3].map((i) =>
    genome.storms[i]
      ? new THREE.Vector4(
          genome.storms[i].aspect,
          genome.storms[i].armCount,
          genome.storms[i].winding,
          genome.storms[i].tilt,
        )
      : new THREE.Vector4(1.2, 2, 3.5, 0),
  );
  const stormVel = [0, 1, 2, 3].map((i) =>
    genome.storms[i]
      ? new THREE.Vector2(genome.storms[i].driftSpeed, genome.storms[i].spinSpeed)
      : new THREE.Vector2(0, 0),
  );
  const stormStyle = [0, 1, 2, 3].map((i) => genome.storms[i]?.styleMix ?? 0.5);
  const starPower = genome.isRoguePlanet ? 0.48 : THREE.MathUtils.clamp(genome.lighting.intensity / 2.2, 0.38, 1.48);

  return new THREE.ShaderMaterial({
    uniforms: {
      uTime: { value: 0 },
      uWander: { value: new THREE.Vector4(0, 0, 0, 0) },
      uAlbedoMap: { value: baked.albedoTarget.texture },
      uNormalMap: { value: baked.normalTarget.texture },
      uCloudMap: { value: baked.cloudTarget ? baked.cloudTarget.texture : baked.albedoTarget.texture },
      uHasCloudShadow: { value: baked.cloudTarget && !genome.isGasGiant ? 1.0 : 0.0 },
      uCloudShadowOpacity: { value: genome.hasClouds ? genome.cloudOpacity * 0.52 : 0.0 },
      uCloudRelMat: { value: new THREE.Matrix3() },
      uNoiseTex: { value: noiseTex },
      uLightDir: { value: new THREE.Vector3(...genome.lighting.direction).normalize() },
      uStarColor: { value: new THREE.Color(genome.lighting.starColor) },
      uStarPower: { value: starPower },
      uCompDir: { value: comp.dir },
      uCompColor: { value: comp.color },
      uCompInt: { value: comp.intensity },
      uFillColor: { value: new THREE.Color(genome.lighting.fillColor) },
      uAmbientColor: { value: new THREE.Color(genome.lighting.ambientColor) },
      uAtmoInner: { value: new THREE.Color(genome.atmosphereInnerColor) },
      uAtmoMid: { value: new THREE.Color(genome.atmosphereMidColor) },
      uSunsetColor: { value: new THREE.Color(genome.sunsetColor) },
      uAtmoDensity: { value: genome.hasAtmosphere ? genome.atmosphereDensity : 0 },
      uAtmoMode: { value: genome.atmosphereModeIndex },
      uSpecularStrength: { value: genome.specularStrength },
      uEmissiveStrength: { value: genome.emissiveStrength },
      uEmissiveColor: { value: new THREE.Color(genome.emissiveColor) },
      uOceanTint: { value: new THREE.Color(genome.oceanTint) },
      uIsGas: { value: genome.isGasGiant ? 1.0 : 0.0 },
      uIsOcean: { value: genome.isPureOcean ? 1.0 : 0.0 },
      uIsRogue: { value: genome.isRoguePlanet ? 1.0 : 0.0 },
      uSurfaceComplexity: { value: genome.surfaceComplexity },
      uSurfaceMotion: { value: genome.surfaceMotionFactor },
      uFlowSpeed: { value: genome.surfaceFlowSpeed },
      uBandFreq: { value: genome.bandFrequency },
      uStormC0: { value: stormCenters[0] },
      uStormC1: { value: stormCenters[1] },
      uStormC2: { value: stormCenters[2] },
      uStormD0: { value: stormData[0] },
      uStormD1: { value: stormData[1] },
      uStormD2: { value: stormData[2] },
      uStormM0: { value: stormMorph[0] },
      uStormM1: { value: stormMorph[1] },
      uStormM2: { value: stormMorph[2] },
      uStormV0: { value: stormVel[0] },
      uStormV1: { value: stormVel[1] },
      uStormV2: { value: stormVel[2] },
      uStormStyle: { value: new THREE.Vector4(...stormStyle) },
      uStormCol0: { value: new THREE.Color(genome.storms[0]?.color ?? genome.biomeRamp[3]) },
      uStormCol1: { value: new THREE.Color(genome.storms[0]?.colorB ?? genome.biomeRamp[4]) },
      uHasLightning: { value: genome.hasLightning && genome.isGasGiant ? 1.0 : 0.0 },
      uLightningColor: { value: new THREE.Color(genome.lightningColor) },
      uLightningIntensity: { value: genome.lightningIntensity },
      uDetailStrength: { value: 0.0 },
      uFocusDir: { value: new THREE.Vector3(0, 0, 1) },
      uHasRing: { value: ring ? 1.0 : 0.0 },
      uRingNormal: { value: new THREE.Vector3(0, 1, 0) },
      uRingCenter: { value: new THREE.Vector3(0, 0, 0) },
      uRingInner: { value: ring ? ring.innerRadius : 1.0 },
      uRingOuter: { value: ring ? ring.outerRadius : 2.0 },
      uRingBandFreq: { value: ring ? ring.bandFreq : 16.0 },
      uRingGapSeed: { value: ring ? ring.gapSeed : 1.0 },
      uRingGapWidth: { value: ring ? ring.gapWidth : 0.045 },
      uRingDoublePos: { value: ring ? ring.doubleGapPos : 0.5 },
      uRingOpacity: { value: ring ? ring.opacity : 0.0 },
      uRingBandPos: { value: ring ? new THREE.Vector4(...ring.bandPositions) : new THREE.Vector4(0.15, 0.38, 0.62, 0.85) },
      uRingBandWidths: { value: ring ? new THREE.Vector4(...ring.bandWidths) : new THREE.Vector4(0.08, 0.1, 0.07, 0.08) },
      uRingBandOpacities: { value: ring ? new THREE.Vector4(...ring.bandOpacities) : new THREE.Vector4(0.6, 0.9, 0.4, 0.7) },
      uRingBounceColor: { value: new THREE.Color(ring ? ring.colorMid : '#ffffff') },
    },
    vertexShader: /* glsl */ `
      varying vec3 vLocalDir;
      varying vec3 vWorldPos;
      varying vec3 vWorldNormal;
      varying vec3 vBasisX;
      varying vec3 vBasisY;
      varying vec3 vBasisZ;
      void main() {
        vLocalDir = normalize(position);
        vec4 worldPosition = modelMatrix * vec4(position, 1.0);
        vWorldPos = worldPosition.xyz;
        mat3 m = mat3(modelMatrix);
        vBasisX = normalize(m[0]);
        vBasisY = normalize(m[1]);
        vBasisZ = normalize(m[2]);
        vWorldNormal = normalize(m * normal);
        gl_Position = projectionMatrix * viewMatrix * worldPosition;
      }
    `,
    fragmentShader: /* glsl */ `
      uniform float uTime;
      uniform vec4 uWander;
      uniform samplerCube uAlbedoMap;
      uniform samplerCube uNormalMap;
      uniform samplerCube uCloudMap;
      uniform float uHasCloudShadow, uCloudShadowOpacity;
      uniform mat3 uCloudRelMat;
      uniform sampler2D uNoiseTex;
      uniform vec3 uLightDir, uStarColor, uCompDir, uCompColor;
      uniform float uStarPower, uCompInt;
      uniform vec3 uFillColor, uAmbientColor;
      uniform vec3 uAtmoInner, uAtmoMid, uSunsetColor;
      uniform float uAtmoDensity;
      uniform int uAtmoMode;
      uniform float uSpecularStrength, uEmissiveStrength;
      uniform vec3 uEmissiveColor, uOceanTint;
      uniform float uIsGas, uIsOcean, uIsRogue, uHasLightning;
      uniform float uSurfaceComplexity, uSurfaceMotion, uFlowSpeed, uBandFreq;
      uniform vec3 uStormC0, uStormC1, uStormC2;
      uniform vec3 uStormD0, uStormD1, uStormD2;
      uniform vec4 uStormM0, uStormM1, uStormM2, uStormStyle;
      uniform vec2 uStormV0, uStormV1, uStormV2;
      uniform vec3 uStormCol0, uStormCol1;
      uniform vec3 uLightningColor;
      uniform float uLightningIntensity;
      uniform float uDetailStrength;
      uniform vec3 uFocusDir;

      uniform float uHasRing;
      uniform vec3 uRingNormal, uRingCenter, uRingBounceColor;
      uniform float uRingInner, uRingOuter, uRingBandFreq, uRingGapSeed, uRingGapWidth, uRingDoublePos, uRingOpacity;
      uniform vec4 uRingBandPos, uRingBandWidths, uRingBandOpacities;

      varying vec3 vLocalDir, vWorldPos, vWorldNormal, vBasisX, vBasisY, vBasisZ;
      ${GLSL_TRIPLANAR_NOISE}

      float evalRingBand(float rNorm, float center, float width, float opac) {
        if (opac <= 0.001) return 0.0;
        float d = abs(rNorm - center) / max(0.008, width);
        return exp(-(d * d) * 1.45) * opac;
      }

      float sampleRingDensity(float rNorm) {
        float bSum = 0.0;
        bSum = max(bSum, evalRingBand(rNorm, uRingBandPos.x, uRingBandWidths.x, uRingBandOpacities.x));
        bSum = max(bSum, evalRingBand(rNorm, uRingBandPos.y, uRingBandWidths.y, uRingBandOpacities.y));
        bSum = max(bSum, evalRingBand(rNorm, uRingBandPos.z, uRingBandWidths.z, uRingBandOpacities.z));
        bSum = max(bSum, evalRingBand(rNorm, uRingBandPos.w, uRingBandWidths.w, uRingBandOpacities.w));
        float fine = 0.78 + 0.22 * sin(rNorm * uRingBandFreq * 5.2 + uRingGapSeed * 2.1 + cos(rNorm * 17.3 + uRingGapSeed) * 1.6);
        float gap1 = smoothstep(uRingGapWidth * 0.42, uRingGapWidth * 1.18, abs(rNorm - uRingDoublePos));
        float edge = smoothstep(0.0, 0.08, rNorm) * (1.0 - smoothstep(0.9, 1.0, rNorm));
        return clamp(bSum * fine * gap1 * edge, 0.0, 1.0) * uRingOpacity;
      }

      vec3 rotateY(vec3 v, float a) {
        float c = cos(a);
        float s = sin(a);
        return vec3(v.x * c - v.z * s, v.y, v.x * s + v.z * c);
      }

      vec3 rotateAroundAxis(vec3 v, vec3 k, float a) {
        float c = cos(a);
        float s = sin(a);
        return v * c + cross(k, v) * s + k * dot(k, v) * (1.0 - c);
      }

      void applyLiveStormEddy(vec3 dir, vec3 center, vec3 data, vec4 morph, vec2 vel, float styleMix, inout vec3 sampleDir, inout float stormMask) {
        if (data.y < 0.02) return;
        // Independent per-storm slow zonal drift (Storm A and B never share the same speed!)
        vec3 liveCenter = normalize(rotateY(center, uTime * vel.x + uWander.x * 0.018 * data.z));
        liveCenter = normalize(liveCenter + vec3(0.0, uWander.y * 0.01, 0.0));

        vec3 upRef = abs(liveCenter.y) > 0.92 ? vec3(1.0, 0.0, 0.0) : vec3(0.0, 1.0, 0.0);
        vec3 tU = normalize(cross(upRef, liveCenter));
        vec3 tV = normalize(cross(liveCenter, tU));
        vec3 delta = dir - liveCenter;
        float u0 = dot(delta, tU);
        float v0 = dot(delta, tV);
        float cT = cos(morph.w);
        float sT = sin(morph.w);
        float u = (u0 * cT - v0 * sT) / max(0.75, morph.x);
        float v = u0 * sT + v0 * cT;

        vec4 eddyNoise = sampleTriNoise(uNoiseTex, dir * 4.8 + vec3(uWander.x * 0.06, uWander.y * 0.05, uWander.z * 0.06));
        float uw = u + (eddyNoise.r - 0.5) * data.x * 0.12;
        float vw = v + (eddyNoise.g - 0.5) * data.x * 0.12;
        float rNorm = length(vec2(uw, vw)) / max(0.001, data.x);
        if (rNorm >= 1.12) return;

        float m = pow(max(1e-4, 1.0 - smoothstep(0.22, 1.08, rNorm)), 1.65) * data.y;
        if (m < 0.002) return;

        // Gentle non-stretching swirl perturbation (eliminates pulled/distorted texture artifacts!)
        float swirlPhase = uTime * vel.y * data.z;
        float swirlSpin = m * data.z * (0.28 * sin(swirlPhase * 0.45 + rNorm * 2.1) + 0.16 * mix(0.6, 1.1, styleMix));
        sampleDir = normalize(rotateAroundAxis(sampleDir, liveCenter, swirlSpin));

        float ang = atan(vw, uw) - swirlPhase * 0.35;
        float logArms = 0.5 + 0.5 * cos(ang * morph.y - log(rNorm + 0.11) * morph.z * data.z + eddyNoise.r * 2.2);
        float ovalR = (rNorm - 0.36) * 3.1;
        float ovalRing = exp(-(ovalR * ovalR)) * (0.65 + 0.35 * sin(rNorm * 12.0 + eddyNoise.g * 2.8))
          + exp(-rNorm * rNorm * 5.2) * 0.78;
        float spiralPat = logArms * smoothstep(0.06, 0.3, rNorm) * (1.0 - smoothstep(0.45, 1.0, rNorm))
          + exp(-rNorm * rNorm * 8.2) * 0.5;
        float pattern = mix(ovalRing, spiralPat, styleMix);
        stormMask = clamp(stormMask + m * clamp(0.42 + pattern * 0.58, 0.0, 1.05), 0.0, 1.0);
      }

      void main() {
        vec3 localDir = normalize(vLocalDir);
        vec3 sampleDir = localDir;
        float liveStormOverlay = 0.0;

        // Gentle realistic zonal drift & independent storms (no forced texture pulling!)
        if (uSurfaceMotion > 0.02) {
          float latShear = sin(localDir.y * max(2.2, uBandFreq * 0.92) + uWander.w * 0.25) * 0.38
            + cos(localDir.y * 2.18 + uWander.y * 0.18) * 0.22;
          float angleFlow = (uTime * uFlowSpeed + uWander.x * 0.022) * uSurfaceMotion * (0.65 + 0.35 * latShear);
          sampleDir = normalize(rotateY(localDir, angleFlow));
          applyLiveStormEddy(localDir, uStormC0, uStormD0, uStormM0, uStormV0, uStormStyle.x, sampleDir, liveStormOverlay);
          applyLiveStormEddy(localDir, uStormC1, uStormD1, uStormM1, uStormV1, uStormStyle.y, sampleDir, liveStormOverlay);
          applyLiveStormEddy(localDir, uStormC2, uStormD2, uStormM2, uStormV2, uStormStyle.z, sampleDir, liveStormOverlay);
        }

        vec4 albSample = textureCube(uAlbedoMap, sampleDir);
        vec4 normSample = textureCube(uNormalMap, sampleDir);

        vec3 albedo = albSample.rgb;
        float emissiveMask = albSample.a;
        vec3 localN = normalize(normSample.rgb * 2.0 - 1.0);
        float specMask = normSample.a;

        if (uSurfaceMotion > 0.02) {
          vec4 eddyTex = sampleTriNoise(uNoiseTex, sampleDir * 3.1 + vec3(uTime * uFlowSpeed * 0.12 + uWander.x * 0.03, uWander.y * 0.02, -uTime * uFlowSpeed * 0.09 + uWander.z * 0.03));
          float zonalWave = sin(sampleDir.y * (14.0 + uBandFreq * 1.8) + eddyTex.r * 4.8 + uWander.w * 0.9) * 0.5 + 0.5;
          vec3 stormTint = mix(uStormCol0, uStormCol1, liveStormOverlay * 0.65);
          albedo = mix(albedo, mix(albedo * 1.09, stormTint, 0.38), liveStormOverlay * (0.38 + 0.34 * eddyTex.g) * uSurfaceMotion);
          albedo *= 1.0 + (zonalWave - 0.5) * 0.065 * uSurfaceMotion;
        }

        // Camera-focused adaptive micro-detail LOD: crisp multi-octave sharpening strictly inside the camera view cone!
        float coneMask = smoothstep(0.18, 0.88, dot(localDir, uFocusDir));
        float lodWeight = uDetailStrength * coneMask * mix(0.36, 1.0, uSurfaceComplexity);
        if (lodWeight > 0.01) {
          vec3 drift = uIsOcean > 0.5
            ? vec3(uTime * 0.016, 0.0, -uTime * 0.012)
            : uIsGas > 0.5 || uSurfaceMotion > 0.12
              ? vec3(uTime * (0.006 + abs(uFlowSpeed) * 0.16), 0.0, uTime * 0.003)
              : vec3(0.0);
          vec4 nt = sampleTriNoise(uNoiseTex, sampleDir * 4.6 + drift);
          vec4 ntFine = sampleTriNoise(uNoiseTex, sampleDir * 12.2 + drift * 1.35 + vec3(0.37, 0.71, 0.19));
          float detail = (nt.r - 0.5) * 0.4 + (nt.g - 0.5) * 0.24 + (ntFine.r - 0.5) * 0.22 + (ntFine.g - 0.5) * 0.14;
          if (uIsGas > 0.5) {
            float bandEddy = sin(sampleDir.y * 78.0 + nt.r * 4.8 + ntFine.g * 1.8 + uTime * 0.05) * 0.5 + 0.5;
            albedo *= 1.0 + (detail * 0.15 + (bandEddy - 0.5) * 0.08) * lodWeight;
            localN = normalize(localN + vec3(nt.r - 0.5, (bandEddy - 0.5) * 0.3, ntFine.b - 0.5) * 0.036 * lodWeight);
          } else if (uIsOcean > 0.5 || specMask > 0.65) {
            localN = normalize(localN + vec3(detail * 0.17, (ntFine.b - 0.5) * 0.14, (nt.a - 0.5) * 0.08) * lodWeight);
            albedo = mix(albedo, vec3(0.92, 0.96, 1.0), smoothstep(0.68, 0.94, nt.r * 0.5 + ntFine.b * 0.5) * 0.12 * lodWeight);
          } else {
            float fissure = 1.0 - smoothstep(0.0, 0.09, abs(nt.g - 0.5));
            float grit = (ntFine.a - 0.5) * 0.16;
            albedo *= 1.0 + (detail * 0.28 + grit - fissure * 0.09) * lodWeight;
            localN = normalize(localN + vec3((nt.r - 0.5) * 0.7 + (ntFine.r - 0.5) * 0.5, (nt.g - 0.5) * 0.7 + (ntFine.g - 0.5) * 0.5, (nt.b - 0.5) * 0.65 + (ntFine.b - 0.5) * 0.45) * 0.25 * lodWeight);
          }
        }

        vec3 N = normalize(vBasisX * localN.x + vBasisY * localN.y + vBasisZ * localN.z);
        vec3 baseN = normalize(vWorldNormal);
        vec3 V = normalize(cameraPosition - vWorldPos);
        vec3 L = normalize(uLightDir);
        float ndlRaw = dot(N, L);
        float ndlBase = dot(baseN, L);
        float ndvBase = clamp(dot(baseN, V), 0.0, 1.0);
        float termSoft = uAtmoMode == 0 ? 0.045 : 0.19;
        float diff = smoothstep(-termSoft, 1.0, ndlRaw);

        // Low-angle grazing micro-relief self-shadowing near the terminator
        float reliefShadow = mix(0.62, 1.0, smoothstep(-0.08, 0.24, ndlRaw));
        diff *= mix(reliefShadow, 1.0, smoothstep(0.18, 0.6, ndlBase) * (1.0 - uIsGas * 0.65));

        // Minnaert-inspired soft planetary limb darkening for realistic spherical depth (especially gas giants)
        float limbDark = mix(1.0, pow(max(0.06, ndvBase), 0.28), 0.28 + 0.42 * uIsGas);
        diff *= limbDark;

        // Soft drifting cloud-layer shadow projected onto continents and oceans below
        float cloudShadow = 1.0;
        if (uHasCloudShadow > 0.5 && ndlBase > -0.05 && uIsRogue < 0.5) {
          vec3 lightLocal = normalize(vec3(dot(L, vBasisX), dot(L, vBasisY), dot(L, vBasisZ)));
          vec3 cloudSampleDir = normalize(uCloudRelMat * normalize(localDir + lightLocal * 0.028));
          float cDens = textureCube(uCloudMap, cloudSampleDir).r;
          cloudShadow = 1.0 - smoothstep(0.08, 0.85, cDens) * uCloudShadowOpacity * smoothstep(-0.05, 0.35, ndlBase);
        }

        // Soft ring penumbra shadow + subtle Cassini-style ring-shine bounce onto winter/night hemisphere
        float ringShadow = 1.0;
        vec3 ringBounce = vec3(0.0);
        if (uHasRing > 0.5) {
          float denom = dot(L, uRingNormal);
          if (abs(denom) > 0.001) {
            float t = dot(uRingCenter - vWorldPos, uRingNormal) / denom;
            if (t > 0.02) {
              vec3 hit = vWorldPos + L * t;
              float dist = length(hit - uRingCenter);
              if (dist > uRingInner && dist < uRingOuter) {
                float rNorm = (dist - uRingInner) / (uRingOuter - uRingInner);
                ringShadow = 1.0 - sampleRingDensity(rNorm) * 0.78;
              }
            }
          }
          float hemiSign = dot(vWorldPos - uRingCenter, uRingNormal) >= 0.0 ? 1.0 : -1.0;
          float viewRing = max(0.0, dot(baseN, uRingNormal * (-hemiSign)));
          float sunOnRing = smoothstep(-0.25, 0.55, abs(denom));
          float nightSideBoost = smoothstep(0.32, -0.35, ndlBase);
          ringBounce = uRingBounceColor * uStarColor * viewRing * sunOnRing * uRingOpacity * (0.1 + 0.16 * nightSideBoost) * (1.0 - 0.5 * (1.0 - ringShadow));
        }

        float combinedShadow = ringShadow * cloudShadow;

        // Primary star diffuse scaled by true star brightness + silky twilight scatter
        float tBase = ndlBase * 3.8;
        float terminator = exp(-(tBase * tBase)) * uAtmoDensity;
        vec3 diffuseLight = uIsRogue > 0.5
          ? uStarColor * (0.2 + 0.34 * diff) * uStarPower * combinedShadow
          : uStarColor * diff * uStarPower * combinedShadow * 1.12 + uSunsetColor * terminator * uStarPower * (uAtmoMode == 3 ? 0.32 : uAtmoMode == 5 ? 0.25 : 0.18) * combinedShadow;

        // Companion star diffuse & terminator (multi-star systems!)
        float compDiff = 0.0;
        float compNdlBase = -1.0;
        if (uCompInt > 0.01) {
          vec3 L2 = normalize(uCompDir);
          compNdlBase = dot(baseN, L2);
          compDiff = smoothstep(-termSoft, 1.0, dot(N, L2)) * limbDark;
          diffuseLight += uCompColor * compDiff * uCompInt * 0.85;
          float ctBase = compNdlBase * 4.0;
          float compTerm = exp(-(ctBase * ctBase)) * uAtmoDensity * uCompInt;
          diffuseLight += mix(uCompColor, uSunsetColor, 0.35) * compTerm * 0.18;
        }

        float backFill = max(0.0, dot(N, -L)) * (uAtmoMode == 0 ? 0.014 : 0.038);
        vec3 ambient = uIsRogue > 0.5
          ? uAmbientColor * 1.45 + uFillColor * 0.18 + ringBounce * uStarPower
          : uAmbientColor * (uAtmoMode == 0 ? 0.16 : 0.44) + uFillColor * (uAtmoMode == 0 ? 0.01 : 0.026 + backFill) + ringBounce * uStarPower;

        // Physically balanced Schlick Fresnel ocean/ice sun-glint
        vec3 H = normalize(L + V);
        float ndh = max(1e-4, dot(N, H));
        float hdv = clamp(dot(H, V), 0.0, 1.0);
        float fresnelWater = 0.03 + 0.97 * pow(max(1e-4, 1.0 - hdv), 5.0);
        float shininess = mix(18.0, 68.0, specMask);
        float rogueSpecScale = uIsRogue > 0.5 ? 0.25 : 1.0;
        float specMaskLit = smoothstep(-0.04, 0.32, ndlBase) * combinedShadow * rogueSpecScale * uStarPower;
        float specCore = pow(ndh, shininess) * 0.9 + pow(ndh, max(8.0, shininess * 0.28)) * 0.22 * (1.0 - ndvBase);
        float spec = specCore * uSpecularStrength * specMask * (0.45 + 0.8 * fresnelWater) * specMaskLit;
        vec3 specCol = mix(uStarColor, uOceanTint, 0.28) * spec * 1.02;
        if (uCompInt > 0.01) {
          vec3 H2 = normalize(normalize(uCompDir) + V);
          float spec2 = pow(max(1e-4, dot(N, H2)), shininess) * uSpecularStrength * specMask * smoothstep(-0.04, 0.32, compNdlBase) * uCompInt * 0.72;
          specCol += mix(uCompColor, uOceanTint, 0.25) * spec2;
        }

        // Subtle distance fade for small emissive details & lightning when camera pulls far away
        float camDist = length(cameraPosition - vWorldPos);
        float emDistFade = 1.0 - smoothstep(14.0, 56.0, camDist) * 0.42;
        float nightMask = uIsRogue > 0.5 ? 1.0 : smoothstep(0.22, -0.35, max(ndlBase, compNdlBase * uCompInt));
        float pulse = uIsGas > 0.5 ? (0.5 + 0.5 * pow(max(1e-4, sin(uTime * 0.85)), 4.0)) : (0.85 + 0.15 * sin(uTime * 0.65));
        vec3 emissive = uEmissiveColor * emissiveMask * uEmissiveStrength * pulse * mix(0.42, 0.92, nightMask) * emDistFade;

        // Smooth noise-texture lightning inside night-side gas storms
        if (uHasLightning > 0.5 && emissiveMask > 0.25 && nightMask > 0.12) {
          vec4 lTex = sampleTriNoise(uNoiseTex, sampleDir * 2.4 + vec3(uTime * 0.06, -uTime * 0.04, uTime * 0.05));
          float node = smoothstep(0.64, 0.92, lTex.r) * smoothstep(0.68, 0.95, lTex.a);
          float pulseGate = pow(max(1e-4, sin(uTime * 4.2 + lTex.r * 16.0)), 16.0);
          emissive += uLightningColor * node * pulseGate * nightMask * emissiveMask * uLightningIntensity * 1.45 * emDistFade;
        }

        // Ultra-smooth Rayleigh/Mie atmospheric limb scatter fading seamlessly into deep space
        vec3 rimGlow = vec3(0.0);
        if (uAtmoMode > 0) {
          float fresPower = uAtmoMode == 1 ? 3.8 : uAtmoMode == 2 ? 2.5 : uAtmoMode == 5 ? 4.1 : 3.2;
          float fresnel = pow(max(1e-4, 1.0 - ndvBase), fresPower);
          float sunWrap = uIsRogue > 0.5 ? 0.36 : smoothstep(-0.32, 0.68, ndlBase);
          float mieFwd = uIsRogue > 0.5 ? 0.0 : pow(max(1e-4, dot(-V, L)), 3.4) * 0.32;
          float compWrap = uCompInt > 0.01 ? smoothstep(-0.32, 0.68, compNdlBase) * uCompInt * 0.62 : 0.0;
          vec3 limbTint = mix(uAtmoInner, uAtmoMid, clamp(fresnel * 1.05, 0.0, 1.0));
          limbTint = mix(limbTint, mix(uStarColor, vec3(1.0), 0.38), fresnel * (0.18 + 0.24 * mieFwd));
          if (uIsRogue < 0.5) {
            limbTint = mix(limbTint, uSunsetColor, terminator * (uAtmoMode == 3 ? 0.6 : 0.36));
          }
          if (compWrap > 0.02) {
            limbTint = mix(limbTint, mix(uCompColor, uAtmoMid, 0.5), clamp(compWrap * 0.6, 0.0, 0.64));
          }
          rimGlow = limbTint * fresnel * uAtmoDensity * uStarPower * max(sunWrap, compWrap) * (0.48 + mieFwd) * (uIsRogue > 0.5 ? 0.58 : 1.0);
        }

        vec3 color = albedo * (diffuseLight + ambient) + specCol + emissive + rimGlow;
        if (uIsGas > 0.5) {
          color += albedo * (0.04 + 0.05 * smoothstep(-0.28, 0.6, max(ndlBase, compNdlBase * uCompInt))) * uStarPower * limbDark;
        }
        // Gentle filmic shoulder so ACESFilmicToneMapping produces crisp natural contrast instead of flat double-tonemapped midtones
        color = max(color, vec3(0.0));
        color = color / (color * 0.42 + vec3(0.86));
        gl_FragColor = vec4(color, 1.0);
      }
    `.replace('uGapSafe()', 'uRingGapSeed * 2.1'),
  });
}

/** Moving Cloud Deck shader with silky feathered shading, algorithmic swirl shear, dual-star tinting & lightning. */
export function createFastCloudMaterial(
  genome: PlanetGenome,
  cloudTarget: THREE.WebGLCubeRenderTarget,
  noiseTex: THREE.DataTexture,
  isSecondary = false,
): THREE.ShaderMaterial {
  const comp = getPrimaryCompanion(genome);
  return new THREE.ShaderMaterial({
    transparent: true,
    depthWrite: false,
    uniforms: {
      uTime: { value: 0 },
      uWander: { value: new THREE.Vector4(0, 0, 0, 0) },
      uCloudMap: { value: cloudTarget.texture },
      uNoiseTex: { value: noiseTex },
      uLightDir: { value: new THREE.Vector3(...genome.lighting.direction).normalize() },
      uStarColor: { value: new THREE.Color(genome.lighting.starColor) },
      uStarPower: { value: genome.isRoguePlanet ? 0.48 : THREE.MathUtils.clamp(genome.lighting.intensity / 2.2, 0.38, 1.48) },
      uCompDir: { value: comp.dir },
      uCompColor: { value: comp.color },
      uCompInt: { value: comp.intensity },
      uCloudColor: { value: new THREE.Color(genome.cloudColor) },
      uStormColor: { value: new THREE.Color(genome.cloudStormColor) },
      uSunsetColor: { value: new THREE.Color(genome.sunsetColor) },
      uOpacity: { value: isSecondary ? genome.cloudOpacity * 0.42 : genome.cloudOpacity },
      uCloudFlow: { value: isSecondary ? genome.cloudSpeed2 : genome.cloudSpeed },
      uCloudSwirl: { value: genome.cloudSwirl },
      uIsRogue: { value: genome.isRoguePlanet ? 1.0 : 0.0 },
      uHasLightning: { value: !isSecondary && genome.hasLightning ? 1.0 : 0.0 },
      uLightningColor: { value: new THREE.Color(genome.lightningColor) },
      uLightningIntensity: { value: genome.lightningIntensity },
    },
    vertexShader: /* glsl */ `
      varying vec3 vLocalDir;
      varying vec3 vWorldNormal;
      varying vec3 vWorldPos;
      void main() {
        vLocalDir = normalize(position);
        vec4 wp = modelMatrix * vec4(position, 1.0);
        vWorldPos = wp.xyz;
        vWorldNormal = normalize(mat3(modelMatrix) * normal);
        gl_Position = projectionMatrix * viewMatrix * wp;
      }
    `,
    fragmentShader: /* glsl */ `
      uniform float uTime;
      uniform vec4 uWander;
      uniform samplerCube uCloudMap;
      uniform sampler2D uNoiseTex;
      uniform vec3 uLightDir, uStarColor, uCompDir, uCompColor;
      uniform float uStarPower, uCompInt;
      uniform vec3 uCloudColor, uStormColor, uSunsetColor;
      uniform float uOpacity, uCloudFlow, uCloudSwirl, uIsRogue, uHasLightning;
      uniform vec3 uLightningColor;
      uniform float uLightningIntensity;
      varying vec3 vLocalDir, vWorldNormal, vWorldPos;
      ${GLSL_TRIPLANAR_NOISE}

      void main() {
        vec3 ld = normalize(vLocalDir);
        // Gentle non-periodic cloud drift (no stretched/pulled streaks!)
        vec4 flowNoise = sampleTriNoise(uNoiseTex, ld * 1.9 + vec3(uTime * uCloudFlow * 0.18 + uWander.x * 0.035, uWander.y * 0.025, -uTime * uCloudFlow * 0.14 + uWander.z * 0.035));
        float shearAng = (flowNoise.r - 0.5) * 0.032 * uCloudSwirl + (flowNoise.g - 0.5) * 0.015 * uCloudSwirl;
        vec3 sampleLd = normalize(ld + vec3(-ld.z * shearAng, (flowNoise.b - 0.5) * 0.01 * uCloudSwirl, ld.x * shearAng));

        vec2 sampleCG = textureCube(uCloudMap, sampleLd).rg;
        float density = sampleCG.r * (0.86 + 0.22 * flowNoise.a);
        float stormMask = sampleCG.g;
        float alpha = smoothstep(0.02, 0.96, density) * uOpacity;
        if (alpha < 0.012) discard;

        vec3 N = normalize(vWorldNormal);
        vec3 L = normalize(uLightDir);
        vec3 V = normalize(cameraPosition - vWorldPos);
        float ndl = dot(N, L);
        float lit = uIsRogue > 0.5 ? (0.3 + 0.26 * smoothstep(-0.6, 0.8, ndl)) : smoothstep(-0.32, 0.88, ndl);
        float compLit = uCompInt > 0.01 ? smoothstep(-0.32, 0.88, dot(N, normalize(uCompDir))) * uCompInt : 0.0;
        float totalLit = clamp(lit + compLit * 0.72, 0.0, 1.2);
        float nightMask = uIsRogue > 0.5 ? 1.0 : smoothstep(0.18, -0.35, max(ndl, dot(N, normalize(uCompDir)) * uCompInt));
        float tC = ndl * 3.8;
        float term = exp(-(tC * tC));
        float limb = pow(max(1e-4, 1.0 - clamp(dot(N, V), 0.0, 1.0)), 2.4);
        float silverLining = uIsRogue > 0.5 ? 0.0 : pow(max(1e-4, dot(-V, L)), 4.0) * (1.0 - density * 0.55) * 0.36;

        vec3 baseCol = mix(uCloudColor, uStormColor, stormMask * 0.48);
        vec3 lightSum = uStarColor * (lit * 1.04 + silverLining * clamp(lit + 0.25, 0.0, 1.0)) * uStarPower + uCompColor * compLit * 0.76 + (uIsRogue > 0.5 ? vec3(0.08, 0.1, 0.14) : vec3(0.02, 0.025, 0.042));
        vec3 col = baseCol * lightSum;
        if (uIsRogue < 0.5) {
          col += uSunsetColor * term * uStarPower * 0.28;
        }
        col += baseCol * limb * clamp(totalLit, 0.0, 1.0) * uStarPower * 0.15;

        float flashAlpha = 0.0;
        if (uHasLightning > 0.5 && stormMask > 0.28 && nightMask > 0.12) {
          float emDistFade = 1.0 - smoothstep(14.0, 56.0, length(cameraPosition - vWorldPos)) * 0.48;
          vec4 lTex = sampleTriNoise(uNoiseTex, sampleLd * 2.2 + vec3(uTime * 0.06, uTime * 0.03, -uTime * 0.05));
          float node = smoothstep(0.62, 0.92, lTex.r) * smoothstep(0.68, 0.96, lTex.a);
          float pulse = pow(max(1e-4, sin(uTime * 4.4 + lTex.r * 18.0)), 16.0);
          float burst = node * pulse * stormMask * nightMask * uLightningIntensity * emDistFade;
          col += uLightningColor * burst * 1.85;
          flashAlpha = burst * 0.65;
        }

        gl_FragColor = vec4(col, clamp(alpha * (0.1 + 0.9 * clamp(totalLit, 0.0, 1.0)) + flashAlpha, 0.0, 1.0));
      }
    `,
  });
}

/** Ultra-silky multi-hue outer atmosphere halo with algorithmic live wind/scatter drift & dual-star scatter. */
export function createAtmosphereHaloMaterial(genome: PlanetGenome): THREE.ShaderMaterial {
  const comp = getPrimaryCompanion(genome);
  return new THREE.ShaderMaterial({
    transparent: true,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
    side: THREE.BackSide,
    uniforms: {
      uTime: { value: 0 },
      uWander: { value: new THREE.Vector4(0, 0, 0, 0) },
      uLightDir: { value: new THREE.Vector3(...genome.lighting.direction).normalize() },
      uStarColor: { value: new THREE.Color(genome.lighting.starColor) },
      uStarPower: { value: genome.isRoguePlanet ? 0.45 : THREE.MathUtils.clamp(genome.lighting.intensity / 2.2, 0.38, 1.48) },
      uCompDir: { value: comp.dir },
      uCompColor: { value: comp.color },
      uCompInt: { value: comp.intensity },
      uInnerColor: { value: new THREE.Color(genome.atmosphereInnerColor) },
      uMidColor: { value: new THREE.Color(genome.atmosphereMidColor) },
      uOuterColor: { value: new THREE.Color(genome.atmosphereOuterColor) },
      uSunsetColor: { value: new THREE.Color(genome.sunsetColor) },
      uDensity: { value: genome.atmosphereDensity },
      uPower: { value: genome.fresnelPower },
      uMode: { value: genome.atmosphereModeIndex },
      uRipple: { value: genome.atmosphereRipple },
      uAtmoFlow: { value: genome.atmoFlowSpeed },
      uIsRogue: { value: genome.isRoguePlanet ? 1.0 : 0.0 },
    },
    vertexShader: /* glsl */ `
      varying vec3 vWorldNormal;
      varying vec3 vWorldPos;
      varying vec3 vLocalDir;
      void main() {
        vLocalDir = normalize(position);
        vec4 wp = modelMatrix * vec4(position, 1.0);
        vWorldPos = wp.xyz;
        vWorldNormal = normalize(mat3(modelMatrix) * normal);
        gl_Position = projectionMatrix * viewMatrix * wp;
      }
    `,
    fragmentShader: /* glsl */ `
      uniform float uTime;
      uniform vec4 uWander;
      uniform vec3 uLightDir, uStarColor, uCompDir, uCompColor;
      uniform float uStarPower, uCompInt;
      uniform vec3 uInnerColor, uMidColor, uOuterColor, uSunsetColor;
      uniform float uDensity, uPower, uRipple, uAtmoFlow, uIsRogue;
      uniform int uMode;
      varying vec3 vWorldNormal, vWorldPos, vLocalDir;

      void main() {
        vec3 N = normalize(vWorldNormal);
        vec3 V = normalize(cameraPosition - vWorldPos);
        vec3 L = normalize(uLightDir);

        // Ultra-smooth exponential + double-smoothstep feather so atmosphere dissolves seamlessly into black space!
        float facing = clamp(-dot(N, V), 0.0, 1.0);
        float outerFeather = smoothstep(0.0, 0.42, facing) * smoothstep(0.04, 0.62, facing);
        float expFalloff = exp(-(1.0 - facing) * max(2.6, uPower * 1.45));
        float halo = pow(max(1e-4, facing), max(2.2, uPower * 1.55)) * outerFeather * mix(0.65, 1.15, expFalloff);

        // Subtle calm atmospheric circulation shimmer
        float azim = atan(vLocalDir.z, vLocalDir.x);
        float wA = sin(azim * 3.0 + uTime * uAtmoFlow * 0.41 + uWander.x * 0.8 + vLocalDir.y * 4.2);
        float wB = cos(azim * 5.0 - uTime * uAtmoFlow * 0.27 + uWander.z * 0.9 + vLocalDir.x * 3.4);
        float atmoWave = 0.94 + 0.06 * (wA * 0.58 + wB * 0.42);
        halo *= mix(1.0, atmoWave, clamp(0.2 + uRipple * 0.25, 0.0, 0.55));

        float ndl = dot(N, L);
        float sunBias = smoothstep(-0.38, 0.72, ndl);
        float mieBack = uIsRogue > 0.5 ? 0.0 : pow(max(1e-4, dot(-V, L)), 3.2) * 0.28;
        float compBias = uCompInt > 0.01 ? smoothstep(-0.38, 0.72, dot(N, normalize(uCompDir))) * uCompInt * 0.64 : 0.0;
        float twD = ndl * 2.5;
        float twilight = exp(-(twD * twD));

        vec3 col = mix(uOuterColor * 0.45, uMidColor * 0.88, smoothstep(0.14, 0.6, facing));
        col = mix(col, uInnerColor, smoothstep(0.56, 0.96, facing));
        col = mix(col, mix(uStarColor, vec3(0.95, 0.97, 1.0), 0.55), smoothstep(0.58, 1.0, facing) * 0.26);
        float gain = 0.82 + mieBack;

        if (uMode == 2) {
          halo = pow(max(1e-4, facing), max(1.9, uPower * 1.25)) * outerFeather * mix(0.7, 1.15, expFalloff);
          sunBias = smoothstep(-0.5, 0.64, ndl);
          gain = 0.92 + mieBack * 0.75;
        } else if (uMode == 3) {
          col = mix(col, uSunsetColor, smoothstep(0.0, 0.68, twilight) * 0.68);
          gain = 0.9 + mieBack;
        } else if (uMode == 4) {
          float w = 0.8 + 0.2 * sin(azim * 5.0 + uTime * uAtmoFlow * 0.85 + vLocalDir.y * 3.8);
          halo *= mix(1.0, w, uRipple * 0.35);
          sunBias = mix(0.16, 1.0, sunBias);
          gain = 0.95;
        } else if (uMode == 5) {
          col = mix(uSunsetColor, uMidColor, 0.5);
          halo = pow(max(1e-4, facing), max(2.4, uPower * 1.65)) * outerFeather;
          gain = 0.8;
        } else if (uIsRogue < 0.5) {
          col = mix(col, uSunsetColor, twilight * 0.34);
        }

        if (compBias > 0.02) {
          col = mix(col, mix(uCompColor, uMidColor, 0.45), clamp(compBias * 0.48, 0.0, 0.58));
        }

        float camDist = length(cameraPosition - vWorldPos);
        float distFade = 1.0 - smoothstep(18.0, 82.0, camDist) * 0.4;
        float lightWrap = uIsRogue > 0.5
          ? 0.28 + 0.22 * sunBias
          : 0.015 + 0.985 * clamp(max(sunBias, compBias), 0.0, 1.0);
        float alpha = halo * uDensity * uStarPower * lightWrap * gain * distFade;
        gl_FragColor = vec4(col, clamp(alpha, 0.0, 0.74));
      }
    `,
  });
}

/** Smooth BackSide Fresnel glow halo for moons (replaces harsh flat MeshBasicMaterial!). */
export function createMoonAtmosphereMaterial(
  color: string,
  parent: PlanetGenome,
): THREE.ShaderMaterial {
  return new THREE.ShaderMaterial({
    transparent: true,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
    side: THREE.BackSide,
    uniforms: {
      uColor: { value: new THREE.Color(color) },
      uLightDir: { value: new THREE.Vector3(...parent.lighting.direction).normalize() },
    },
    vertexShader: /* glsl */ `
      varying vec3 vNormalW;
      varying vec3 vPosW;
      void main() {
        vec4 wp = modelMatrix * vec4(position, 1.0);
        vPosW = wp.xyz;
        vNormalW = normalize(mat3(modelMatrix) * normal);
        gl_Position = projectionMatrix * viewMatrix * wp;
      }
    `,
    fragmentShader: /* glsl */ `
      uniform vec3 uColor;
      uniform vec3 uLightDir;
      varying vec3 vNormalW;
      varying vec3 vPosW;
      void main() {
        vec3 N = normalize(vNormalW);
        vec3 V = normalize(cameraPosition - vPosW);
        float facing = clamp(-dot(N, V), 0.0, 1.0);
        float halo = pow(max(1e-4, facing), 3.1) * smoothstep(0.0, 0.46, facing);
        float sunWrap = smoothstep(-0.55, 0.65, dot(N, normalize(uLightDir)));
        float distFade = 1.0 - smoothstep(12.0, 48.0, length(cameraPosition - vPosW)) * 0.55;
        gl_FragColor = vec4(uColor, halo * (0.14 + 0.86 * sunWrap) * 0.42 * distFade);
      }
    `,
  });
}

/**
 * Silky velvety multi-color Aurora shader driven by seamless noise texture:
 * - ZERO harsh barcode sine stripes!
 * - Smooth grazing-angle, end, vertical & distance feathering!
 * - Full-spectrum 3-color gradient free from green bias!
 */
export function createAuroraMaterial(
  aurora: AuroraGenome,
  noiseTex: THREE.DataTexture,
): THREE.ShaderMaterial {
  const shapeIdx =
    aurora.shape === 'ribbon' ? 0 : aurora.shape === 'spiral' ? 1 : aurora.shape === 'arcs' ? 2 : 3;
  return new THREE.ShaderMaterial({
    transparent: true,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
    side: THREE.DoubleSide,
    uniforms: {
      uTime: { value: 0 },
      uWander: { value: new THREE.Vector4(0, 0, 0, 0) },
      uNoiseTex: { value: noiseTex },
      uColorA: { value: new THREE.Color(aurora.colorA) },
      uColorB: { value: new THREE.Color(aurora.colorB) },
      uColorC: { value: new THREE.Color(aurora.colorC) },
      uIntensity: { value: aurora.intensity },
      uSpeed: { value: aurora.speed },
      uShape: { value: shapeIdx },
      uSeed: { value: aurora.seed },
    },
    vertexShader: /* glsl */ `
      varying vec2 vUv;
      varying vec3 vWorldNormal;
      varying vec3 vWorldPos;
      void main() {
        vUv = uv;
        vec4 wp = modelMatrix * vec4(position, 1.0);
        vWorldPos = wp.xyz;
        vWorldNormal = normalize(mat3(modelMatrix) * normal);
        gl_Position = projectionMatrix * viewMatrix * wp;
      }
    `,
    fragmentShader: /* glsl */ `
      uniform float uTime;
      uniform vec4 uWander;
      uniform sampler2D uNoiseTex;
      uniform vec3 uColorA, uColorB, uColorC;
      uniform float uIntensity, uSpeed, uSeed;
      uniform int uShape;
      varying vec2 vUv;
      varying vec3 vWorldNormal, vWorldPos;

      void main() {
        float u = vUv.x;
        float v = vUv.y;
        float t = uTime * uSpeed * 0.068;

        // Soft feathered horizontal ends
        float endFade = (uShape == 0 || uShape == 1)
          ? smoothstep(0.0, 0.18, u) * (1.0 - smoothstep(0.82, 1.0, u))
          : smoothstep(0.0, 0.05, u) * (1.0 - smoothstep(0.95, 1.0, u));

        // Non-periodic organic noise-sculpted aurora curtains driven by Simplex wander!
        float nWide = texture2D(uNoiseTex, vec2(u * 2.2 - t + uWander.x * 0.08, v * 0.4 + uSeed * 0.01 + uWander.y * 0.05)).r;
        float nRay = texture2D(uNoiseTex, vec2(u * 6.8 + t * 1.414 + uWander.z * 0.1, v * 0.18 - uSeed * 0.03)).a;
        float nFine = texture2D(uNoiseTex, vec2(u * 13.5 - t * 1.618, v * 0.12 + nWide * 0.25 + uWander.w * 0.07)).g;

        float arcMask = uShape == 2
          ? smoothstep(0.32, 0.72, nWide)
          : 1.0;

        float curtain = smoothstep(0.18, 0.88, nWide * 0.58 + nRay * 0.42);
        float verticalStreaks = mix(0.45, 1.0, smoothstep(0.15, 0.85, nRay * 0.65 + nFine * 0.35));
        float vertical = smoothstep(0.0, 0.22, v) * pow(1.0 - v, 1.75);

        // Soft grazing-angle fade so ribbons never look like stiff paper edges up close!
        vec3 N = normalize(vWorldNormal);
        vec3 V = normalize(cameraPosition - vWorldPos);
        float facing = abs(dot(N, V));
        float grazeFade = smoothstep(0.0, 0.28, facing) * 0.65 + 0.35;

        // 3-color vertical + curtain shimmer blend + distance attenuation when zooming far out
        float distFade = 1.0 - smoothstep(14.0, 52.0, length(cameraPosition - vWorldPos)) * 0.68;
        vec3 col = mix(uColorA, uColorB, smoothstep(0.06, 0.54, v));
        col = mix(col, uColorC, smoothstep(0.46, 0.96, v) * 0.76 + curtain * 0.24);

        float alpha = vertical * endFade * arcMask * (0.24 + 0.76 * curtain) * verticalStreaks * grazeFade * uIntensity * 0.52 * distFade;
        if (alpha < 0.008) discard;
        gl_FragColor = vec4(col, clamp(alpha, 0.0, 0.76));
      }
    `,
  });
}

export function createRingMaterial(genome: PlanetGenome, noiseTex?: THREE.DataTexture): THREE.ShaderMaterial {
  const ring = genome.rings!;
  const comp = getPrimaryCompanion(genome);
  const starPower = genome.isRoguePlanet ? 0.45 : THREE.MathUtils.clamp(genome.lighting.intensity / 2.2, 0.38, 1.48);
  return new THREE.ShaderMaterial({
    transparent: true,
    depthWrite: false,
    side: THREE.DoubleSide,
    uniforms: {
      uInner: { value: ring.innerRadius },
      uOuter: { value: ring.outerRadius },
      uBandFreq: { value: ring.bandFreq },
      uGapSeed: { value: ring.gapSeed },
      uGapWidth: { value: ring.gapWidth },
      uDoublePos: { value: ring.doubleGapPos },
      uOpacity: { value: ring.opacity },
      uBandPos: { value: new THREE.Vector4(...ring.bandPositions) },
      uBandWidths: { value: new THREE.Vector4(...ring.bandWidths) },
      uBandOpacities: { value: new THREE.Vector4(...ring.bandOpacities) },
      uArcPatchiness: { value: ring.arcPatchiness },
      uIrregularity: { value: ring.ringIrregularity },
      uNoiseTex: { value: noiseTex ?? null },
      uHasNoise: { value: noiseTex ? 1.0 : 0.0 },
      uColorInner: { value: new THREE.Color(ring.colorInner) },
      uColorMid: { value: new THREE.Color(ring.colorMid) },
      uColorOuter: { value: new THREE.Color(ring.colorOuter) },
      uLightDir: { value: new THREE.Vector3(...genome.lighting.direction).normalize() },
      uStarColor: { value: new THREE.Color(genome.lighting.starColor) },
      uStarPower: { value: starPower },
      uCompDir: { value: comp.dir },
      uCompColor: { value: comp.color },
      uCompInt: { value: comp.intensity },
      uPlanetCenter: { value: new THREE.Vector3(0, 0, 0) },
      uPlanetRadius: { value: genome.radius * 0.985 },
    },
    vertexShader: /* glsl */ `
      varying vec3 vLocalPos;
      varying vec3 vWorldPos;
      varying vec3 vRingNormalW;
      void main() {
        vLocalPos = position;
        vec4 wp = modelMatrix * vec4(position, 1.0);
        vWorldPos = wp.xyz;
        vRingNormalW = normalize(mat3(modelMatrix) * normal);
        gl_Position = projectionMatrix * viewMatrix * wp;
      }
    `,
    fragmentShader: /* glsl */ `
      uniform float uInner, uOuter, uBandFreq, uGapSeed, uGapWidth, uDoublePos, uOpacity;
      uniform vec4 uBandPos, uBandWidths, uBandOpacities;
      uniform float uArcPatchiness, uIrregularity, uHasNoise, uStarPower;
      uniform sampler2D uNoiseTex;
      uniform vec3 uColorInner, uColorMid, uColorOuter;
      uniform vec3 uLightDir, uStarColor, uCompDir, uCompColor;
      uniform float uCompInt;
      uniform vec3 uPlanetCenter;
      uniform float uPlanetRadius;
      varying vec3 vLocalPos, vWorldPos, vRingNormalW;

      float evalBand(float rNorm, float center, float width, float opac, float azim, float seedOff) {
        if (opac <= 0.001) return 0.0;
        // Organic non-uniform width/eccentricity wobble so bands are never rigidly straight!
        float wobble = (sin(azim * 2.0 + seedOff) * 0.011 + cos(azim * 3.0 - seedOff * 1.4) * 0.006) * uIrregularity;
        float wMod = width * (1.0 + 0.34 * sin(azim + seedOff * 0.7) * uIrregularity);
        float d = abs((rNorm + wobble) - center) / max(0.007, wMod);
        return exp(-(d * d) * 1.45) * opac;
      }

      void main() {
        float dist = length(vLocalPos.xy);
        float rNorm = (dist - uInner) / max(uOuter - uInner, 0.001);
        if (rNorm < 0.0 || rNorm > 1.0) discard;
        float azim = atan(vLocalPos.y, vLocalPos.x);

        // Grazing-angle damping so fine ringlet stripes never Moiré or break into square dots
        vec3 V = normalize(cameraPosition - vWorldPos);
        vec3 ringPlaneN = normalize(vRingNormalW);
        float grazeAA = smoothstep(0.015, 0.2, abs(dot(V, ringPlaneN)));
        float fineAmp = mix(0.06, 0.24, grazeAA);

        // 4 DISTINCT concentric bands with independent positions, widths & opacities!
        float bA = evalBand(rNorm, uBandPos.x, uBandWidths.x, uBandOpacities.x, azim, uGapSeed);
        float bB = evalBand(rNorm, uBandPos.y, uBandWidths.y, uBandOpacities.y, azim, uGapSeed + 1.9);
        float bC = evalBand(rNorm, uBandPos.z, uBandWidths.z, uBandOpacities.z, azim, uGapSeed + 4.2);
        float bD = evalBand(rNorm, uBandPos.w, uBandWidths.w, uBandOpacities.w, azim, uGapSeed + 6.7);
        float bandDensity = max(max(bA, bB), max(bC, bD));

        // Non-periodic organic ringlets & azimuthal arc patchiness (like Neptune's Adams ring arcs!)
        float rNoise = uHasNoise > 0.5
          ? texture2D(uNoiseTex, vec2(rNorm * 3.1 + uGapSeed * 0.03, sin(azim) * 0.25 + cos(azim) * 0.25)).r
          : 0.5 + 0.5 * sin(rNorm * 19.0 + uGapSeed);
        float fine = (1.0 - fineAmp) + fineAmp * sin(rNorm * uBandFreq * 5.2 + uGapSeed * 2.1 + rNoise * 3.4);
        float fine2 = (1.0 - fineAmp * 0.6) + fineAmp * 0.6 * cos(rNorm * uBandFreq * 11.3 + rNoise * 2.7);
        float arcWave = 0.5 + 0.5 * sin(azim * 2.0 + uGapSeed + rNorm * 7.5 + sin(azim * 3.0 - uGapSeed * 0.7) * 0.8);
        float arcMask = mix(1.0, smoothstep(0.18, 0.88, arcWave * 0.68 + rNoise * 0.32), uArcPatchiness);

        float gap1 = smoothstep(uGapWidth * 0.42, uGapWidth * 1.18, abs(rNorm - uDoublePos));
        float edge = smoothstep(0.0, 0.08, rNorm) * (1.0 - smoothstep(0.9, 1.0, rNorm));
        float alpha = clamp(bandDensity * fine * fine2 * arcMask * gap1 * edge, 0.0, 1.0) * uOpacity;
        if (alpha < 0.008) discard;

        vec3 L = normalize(uLightDir);
        vec3 oc = vWorldPos - uPlanetCenter;
        float proj = dot(oc, L);
        float shadow = 1.0;
        float shadowEdge = 0.0;
        if (proj < 0.0) {
          vec3 closest = oc - L * proj;
          float perp = length(closest);
          shadow = smoothstep(uPlanetRadius * 0.92, uPlanetRadius * 1.1, perp);
          float shE = (perp - uPlanetRadius * 1.0) / max(0.05, uPlanetRadius * 0.09);
          shadowEdge = exp(-(shE * shE)) * 0.24;
        }

        vec3 col = mix(uColorInner, uColorMid, smoothstep(0.0, 0.52, rNorm));
        col = mix(col, uColorOuter, smoothstep(0.52, 1.0, rNorm));
        col *= (0.72 + 0.44 * rNoise);

        // Opposition surge + forward Mie scattering scaled by true star power
        float cosTheta = dot(-V, L);
        float forwardMie = pow(max(1e-4, cosTheta), 3.4) * 0.42 * (1.0 - alpha * 0.35);
        float opposition = pow(max(1e-4, -cosTheta), 6.0) * 0.18;
        vec3 warmEdge = vec3(1.0, 0.62, 0.42) * shadowEdge;
        vec3 lit = col * (uStarColor * uStarPower * (0.03 + 0.98 * shadow + (forwardMie + opposition) * shadow) + warmEdge * uStarPower + uCompColor * uCompInt * 0.4);
        gl_FragColor = vec4(lit, clamp(alpha * (0.64 + 0.36 * shadow + forwardMie * 0.24), 0.0, 0.95));
      }
    `,
  });
}

export interface BakedMoonTextures {
  albedoTarget: THREE.WebGLCubeRenderTarget;
  normalTarget: THREE.WebGLCubeRenderTarget;
  dispose: () => void;
}

/**
 * Pure Continuous Algorithmic Texture System for Moons (Zero Rigid Presets!):
 * Bakes high-detail Albedo + Emissive + Perturbed Normal + Specular cubemaps per moon
 * by smoothly combining maria basins, intersecting tectonic lineae, impact ejecta rays,
 * wind/tidal dunes, multi-scale craters, and domain-warped fissures in continuous ratios.
 */
export function bakeMoonCubeMaps(
  renderer: THREE.WebGLRenderer,
  moon: MoonGenome,
  isSoftwareGl: boolean,
): BakedMoonTextures {
  const faceSize = isSoftwareGl ? 64 : 128;
  const opts: THREE.RenderTargetOptions = {
    type: THREE.UnsignedByteType,
    generateMipmaps: true,
    minFilter: THREE.LinearMipmapLinearFilter,
    magFilter: THREE.LinearFilter,
  };
  const albedoTarget = new THREE.WebGLCubeRenderTarget(faceSize, opts);
  const normalTarget = new THREE.WebGLCubeRenderTarget(faceSize, opts);

  const sharedUniforms = {
    uOffset: { value: new THREE.Vector3(...moon.noiseOffset) },
    uScale: { value: moon.noiseScale },
    uRidgeWeight: { value: moon.ridgeWeight },
    uCraterDensity: { value: moon.craterDensity },
    uCraterDepth: { value: moon.craterDepth },
    uCraterComp: { value: moon.craterComplexity },
    uCraterScale: { value: moon.craterScaleMix },
    uSmooth: { value: moon.smoothnessFactor },
    uMareMix: { value: moon.mareMix },
    uMareThresh: { value: moon.mareThreshold },
    uLineaeMix: { value: moon.lineaeMix },
    uRayMix: { value: moon.rayMix },
    uDuneMix: { value: moon.duneMix },
    uDuneFreq: { value: moon.duneFreq },
    uSwirl: { value: moon.swirlWarp },
    uEmissiveMode: { value: moon.emissiveMode },
    uSpecularStrength: { value: moon.specularStrength },
    uC0: { value: new THREE.Color(moon.palette[0]) },
    uC1: { value: new THREE.Color(moon.palette[1]) },
    uC2: { value: new THREE.Color(moon.palette[2]) },
    uC3: { value: new THREE.Color(moon.palette[3]) },
  };

  const moonHeightChunk = /* glsl */ `
    uniform vec3 uOffset;
    uniform float uScale, uRidgeWeight, uCraterDensity, uCraterDepth, uCraterComp, uCraterScale, uSmooth;
    uniform float uMareMix, uMareThresh, uLineaeMix, uRayMix, uDuneMix, uDuneFreq, uSwirl;
    uniform float uEmissiveMode, uSpecularStrength;
    uniform vec3 uC0, uC1, uC2, uC3;
    varying vec3 vDir;
    ${GLSL_NOISE_LIB}

    // Returns vec4(height, basinMask, fractureMask, rayEjecta) + craterRim/Floor outputs
    vec4 evalMoonSurface(vec3 dir, out float rimOut, out float floorOut) {
      vec3 p = dir * uScale + uOffset * 0.28;
      vec3 warp = vec3(
        fbm3(p + vec3(1.4, 5.1, 2.7)),
        fbm3(p + vec3(7.2, 1.9, 4.3)),
        fbm3(p + vec3(3.1, 8.4, 0.9))
      );
      float baseN = fbm5(p + warp * uSwirl) * 0.5 + 0.5;
      float ridgeN = ridgedFbm(p * 1.2 + warp * (uSwirl * 0.75));
      float fineN = fbm3(p * 3.4 - warp * 0.25) * 0.5 + 0.5;

      // Smooth moons (high uSmooth) keep gentle rolling plains; rugged moons emphasize ridges & micro relief
      float h = mix(baseN, ridgeN, uRidgeWeight) + (fineN - 0.5) * mix(0.15, 0.03, uSmooth);

      // Multi-scale algorithmic Crater Bowls + Uplifted Rims + Central Rebound Peaks!
      vec4 c1 = craterFieldEx(dir * (2.2 + uCraterScale * 2.4) + uOffset * 0.15, uCraterComp);
      vec4 c2 = craterFieldEx(dir * (6.8 + uCraterDensity * 3.8) + uOffset * 0.35, uCraterComp * 0.55);
      float craters = (c1.x * 0.28 + c2.x * 0.12) * uCraterDepth * uCraterDensity;
      h = clamp(h + craters, 0.0, 1.0);
      floorOut = clamp((c1.y * 0.85 + c2.y * 0.5) * uCraterDensity, 0.0, 1.0);
      rimOut = clamp((c1.z + c1.w + c2.z * 0.65) * uCraterDensity, 0.0, 1.0);

      // Continuous Maria / Hydrocarbon Basin flattening
      float rawBasin = 1.0 - smoothstep(uMareThresh - 0.08, uMareThresh + 0.08, h);
      float basin = rawBasin * uMareMix;
      h = mix(h, uMareThresh * 0.72 + (fineN - 0.5) * 0.04, basin * 0.82);

      // Continuous Aeolian / Cryo Dune ripples across highlands & plains
      float dunes = sin(dir.x * uDuneFreq + dir.z * (uDuneFreq * 0.62) + warp.y * 4.5) * 0.5 + 0.5;
      h = clamp(h + (dunes - 0.5) * 0.09 * uDuneMix * (1.0 - basin * 0.85), 0.0, 1.0);

      // Continuous Intersecting Tectonic Lineae / Volcanic Fissures
      float l1 = 1.0 - smoothstep(0.0, 0.075, abs(snoise(dir * 3.6 + warp * 0.7 + vec3(2.1))));
      float l2 = 1.0 - smoothstep(0.0, 0.055, abs(snoise(dir * 6.8 - warp * 0.5 + vec3(9.4))));
      float crack = clamp((l1 * 0.75 + l2 * 0.65) * uLineaeMix, 0.0, 1.0);
      h = clamp(h - crack * 0.18 * uLineaeMix, 0.0, 1.0);

      // Continuous Radial Crater Ejecta Rays anchored to bright crater rims!
      float rayPattern = pow(max(0.0, abs(snoise(dir * 5.2 + warp * 1.8))), 3.1);
      float rays = clamp(rayPattern * smoothstep(-0.08, 0.08, c1.x + c1.z * 0.5) * uRayMix, 0.0, 1.0);

      return vec4(h, basin, crack, rays);
    }
  `;

  const bakeVert = /* glsl */ `
    varying vec3 vDir;
    void main() {
      vDir = position;
      gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
    }
  `;

  const bakeGeo = new THREE.BoxGeometry(2, 2, 2);
  const bakeScene = new THREE.Scene();
  const bakeCam = new THREE.CubeCamera(0.1, 10, albedoTarget);

  const albedoMat = new THREE.ShaderMaterial({
    side: THREE.BackSide,
    uniforms: sharedUniforms,
    vertexShader: bakeVert,
    fragmentShader: /* glsl */ `
      ${moonHeightChunk}
      void main() {
        vec3 d = normalize(vDir);
        float cRim = 0.0;
        float cFloor = 0.0;
        vec4 info = evalMoonSurface(d, cRim, cFloor);
        float h = info.x;
        float basin = info.y;
        float crack = info.z;
        float rays = info.w;

        vec3 col = mix(uC0, uC1, smoothstep(0.14, 0.54, h));
        col = mix(col, uC2, smoothstep(0.54, 0.92, h));
        // Darkened crater impact melt floors & vivid OKLCH rim/ray ejecta contrast!
        col = mix(col, uC0 * 0.68, clamp(cFloor * 0.72, 0.0, 0.8));
        col = mix(col, mix(uC2, uC3, 0.65), clamp(cRim * 0.8, 0.0, 0.88));
        // Smooth basin darkening/tinting proportional to mareMix
        col = mix(col, mix(uC0 * 0.68, uC3 * 0.62, uEmissiveMode * 0.35), basin * 0.85);
        // Smooth intersecting fracture veins & ejecta ray streaks
        col = mix(col, uC3, clamp(crack * 0.82, 0.0, 0.88));
        col = mix(col, mix(uC2, uC3, 0.75), clamp(rays * 0.76, 0.0, 0.85));

        // Continuous emissive distribution (smoothly blends fissures vs deep basin lava)
        float fissureGlow = smoothstep(0.32, 0.88, crack);
        float basinGlow = smoothstep(0.45, 0.92, basin) * (1.0 - smoothstep(0.0, 0.35, h));
        float emissiveMask = clamp(mix(fissureGlow, max(fissureGlow, basinGlow), uEmissiveMode), 0.0, 1.0);

        gl_FragColor = vec4(col, emissiveMask);
      }
    `,
  });

  const bakeMesh = new THREE.Mesh(bakeGeo, albedoMat);
  bakeScene.add(bakeMesh);
  bakeCam.renderTarget = albedoTarget;
  bakeCam.update(renderer, bakeScene);

  const normalMat = new THREE.ShaderMaterial({
    side: THREE.BackSide,
    uniforms: sharedUniforms,
    vertexShader: bakeVert,
    fragmentShader: /* glsl */ `
      ${moonHeightChunk}
      void main() {
        vec3 d = normalize(vDir);
        float rDummy = 0.0;
        float fDummy = 0.0;
        vec4 info = evalMoonSurface(d, rDummy, fDummy);
        float h = info.x;
        vec3 up = abs(d.y) > 0.92 ? vec3(1.0, 0.0, 0.0) : vec3(0.0, 1.0, 0.0);
        vec3 t1 = normalize(cross(up, d));
        vec3 t2 = normalize(cross(d, t1));
        float eps = 0.012;
        float hx = evalMoonSurface(normalize(d + t1 * eps), rDummy, fDummy).x;
        float hy = evalMoonSurface(normalize(d + t2 * eps), rDummy, fDummy).x;
        float sx = clamp((hx - h) / eps, -4.0, 4.0);
        float sy = clamp((hy - h) / eps, -4.0, 4.0);
        float bump = mix(0.24, 0.14, max(uDuneMix * 0.65, uSmooth * 0.5)) * (1.0 - info.y * 0.8);
        vec3 N = normalize(d - (t1 * sx + t2 * sy) * bump);

        float spec = mix(uSpecularStrength * 0.45, min(1.0, uSpecularStrength + 0.35), info.y + info.z * 0.25);
        gl_FragColor = vec4(N * 0.5 + 0.5, clamp(spec, 0.0, 1.0));
      }
    `,
  });
  bakeMesh.material = normalMat;
  bakeCam.renderTarget = normalTarget;
  bakeCam.update(renderer, bakeScene);

  bakeGeo.dispose();
  albedoMat.dispose();
  normalMat.dispose();

  return {
    albedoTarget,
    normalTarget,
    dispose: () => {
      albedoTarget.dispose();
      normalTarget.dispose();
    },
  };
}

export function createFastMoonMaterial(
  moon: MoonGenome,
  parent: PlanetGenome,
  bakedMoon: BakedMoonTextures,
  noiseTex: THREE.DataTexture,
): THREE.ShaderMaterial {
  const comp = getPrimaryCompanion(parent);
  return new THREE.ShaderMaterial({
    uniforms: {
      uAlbedoMap: { value: bakedMoon.albedoTarget.texture },
      uNormalMap: { value: bakedMoon.normalTarget.texture },
      uNoiseTex: { value: noiseTex },
      uLightDir: { value: new THREE.Vector3(...parent.lighting.direction).normalize() },
      uStarColor: { value: new THREE.Color(parent.lighting.starColor) },
      uStarPower: { value: parent.isRoguePlanet ? 0.45 : THREE.MathUtils.clamp(parent.lighting.intensity / 2.2, 0.38, 1.48) },
      uCompDir: { value: comp.dir },
      uCompColor: { value: comp.color },
      uCompInt: { value: comp.intensity },
      uBounceColor: {
        value: new THREE.Color(
          parent.hasAtmosphere ? parent.atmosphereInnerColor : parent.lighting.fillColor,
        ),
      },
      uEclipseTint: { value: new THREE.Color(parent.sunsetColor) },
      uParentCenter: { value: new THREE.Vector3(0, 0, 0) },
      uParentRadius: { value: parent.radius },
      uParentHasAtmo: { value: parent.hasAtmosphere ? 1.0 : 0.0 },
      uIsRogue: { value: parent.isRoguePlanet ? 1.0 : 0.0 },
      uSpecularStrength: { value: moon.specularStrength },
      uEmissiveStrength: { value: moon.emissiveStrength },
      uEmissiveColor: { value: new THREE.Color(moon.emissiveColor) },
      uDetailStrength: { value: 0.0 },
      uFocusDir: { value: new THREE.Vector3(0, 0, 1) },
    },
    vertexShader: /* glsl */ `
      varying vec3 vLocalDir;
      varying vec3 vWorldNormal;
      varying vec3 vWorldPos;
      varying vec3 vBasisX;
      varying vec3 vBasisY;
      varying vec3 vBasisZ;
      void main() {
        vLocalDir = normalize(position);
        vec4 wp = modelMatrix * vec4(position, 1.0);
        vWorldPos = wp.xyz;
        mat3 m = mat3(modelMatrix);
        vBasisX = normalize(m[0]);
        vBasisY = normalize(m[1]);
        vBasisZ = normalize(m[2]);
        vWorldNormal = normalize(m * normal);
        gl_Position = projectionMatrix * viewMatrix * wp;
      }
    `,
    fragmentShader: /* glsl */ `
      uniform samplerCube uAlbedoMap;
      uniform samplerCube uNormalMap;
      uniform sampler2D uNoiseTex;
      uniform vec3 uLightDir, uStarColor, uCompDir, uCompColor, uBounceColor, uEclipseTint, uParentCenter;
      uniform float uStarPower, uCompInt, uParentRadius, uParentHasAtmo, uIsRogue, uSpecularStrength, uEmissiveStrength;
      uniform vec3 uEmissiveColor;
      uniform float uDetailStrength;
      uniform vec3 uFocusDir;
      varying vec3 vLocalDir, vWorldNormal, vWorldPos, vBasisX, vBasisY, vBasisZ;
      ${GLSL_TRIPLANAR_NOISE}

      void main() {
        vec3 ld = normalize(vLocalDir);
        vec4 albSample = textureCube(uAlbedoMap, ld);
        vec4 normSample = textureCube(uNormalMap, ld);
        vec3 albedo = albSample.rgb;
        float emissiveMask = albSample.a;
        vec3 localN = normalize(normSample.rgb * 2.0 - 1.0);
        float specMask = normSample.a;

        // Close-zoom multi-octave micro-detail strictly inside camera focus cone!
        float cone = smoothstep(0.16, 0.86, dot(ld, uFocusDir));
        float lod = uDetailStrength * cone;
        if (lod > 0.01) {
          vec4 nt = sampleTriNoise(uNoiseTex, ld * 4.8);
          vec4 ntFine = sampleTriNoise(uNoiseTex, ld * 12.6 + vec3(0.41, 0.23, 0.77));
          float detail = (nt.r - 0.5) * 0.36 + (nt.g - 0.5) * 0.26 + (ntFine.r - 0.5) * 0.24 + (ntFine.g - 0.5) * 0.14;
          albedo *= 1.0 + detail * 0.32 * lod;
          localN = normalize(localN + vec3((nt.r - 0.5) * 0.65 + (ntFine.r - 0.5) * 0.55, (nt.g - 0.5) * 0.65 + (ntFine.g - 0.5) * 0.55, (nt.b - 0.5) * 0.6 + (ntFine.b - 0.5) * 0.5) * 0.26 * lod);
        }

        vec3 N = normalize(vBasisX * localN.x + vBasisY * localN.y + vBasisZ * localN.z);
        vec3 baseN = normalize(vWorldNormal);
        vec3 L = normalize(uLightDir);
        vec3 V = normalize(cameraPosition - vWorldPos);
        float ndlRaw = dot(N, L);
        float ndlBase = dot(baseN, L);
        float ndvBase = max(0.04, dot(baseN, V));

        // Lommel-Seeliger-inspired dusty regolith diffuse (crisp flat airless moon feel + dramatic terminator relief!)
        float lambert = smoothstep(-0.08, 1.0, ndlRaw);
        float lommel = max(0.0, ndlRaw) / max(0.18, max(0.0, ndlRaw) + ndvBase);
        float diff = mix(lambert, lommel * 1.65, 0.42) * smoothstep(-0.06, 0.14, ndlRaw);
        // Grazing micro-relief shadow contrast right near the terminator
        diff *= mix(mix(0.45, 1.0, smoothstep(-0.04, 0.22, ndlRaw)), 1.0, smoothstep(0.12, 0.55, ndlBase));

        // Realistic planetary eclipse shadow cone (with blood-moon atmospheric refraction!)
        float eclipseShadow = 1.0;
        float bloodMoon = 0.0;
        if (uIsRogue < 0.5) {
          vec3 toParent = uParentCenter - vWorldPos;
          float proj = dot(toParent, L);
          if (proj > 0.0) {
            float perpDist = length(toParent - L * proj);
            eclipseShadow = smoothstep(uParentRadius * 0.9, uParentRadius * 1.18, perpDist);
            if (uParentHasAtmo > 0.5) {
              bloodMoon = (1.0 - eclipseShadow) * smoothstep(0.0, 1.0, max(0.0, ndlRaw)) * 0.48;
            }
          }
        }

        float compDiff = uCompInt > 0.01 ? smoothstep(-0.08, 1.0, dot(N, normalize(uCompDir))) * uCompInt * 0.78 : 0.0;
        vec3 toParentDir = normalize(uParentCenter - vWorldPos);
        float parentLit = smoothstep(-0.2, 0.85, dot(-toParentDir, L));
        float bounce = max(0.0, dot(N, toParentDir)) * (0.06 + 0.2 * parentLit);

        vec3 H = normalize(L + V);
        float spec = pow(max(1e-4, dot(N, H)), 38.0) * uSpecularStrength * specMask * eclipseShadow * smoothstep(-0.02, 0.35, ndlBase) * (uIsRogue > 0.5 ? 0.22 : 1.0);

        vec3 directLight = uIsRogue > 0.5
          ? uStarColor * (0.18 + 0.32 * diff) * uStarPower + vec3(0.03, 0.035, 0.055)
          : uStarColor * diff * uStarPower * eclipseShadow * 1.12 + uEclipseTint * bloodMoon * uStarPower + uCompColor * compDiff + uBounceColor * bounce * uStarPower + vec3(0.01, 0.013, 0.02);

        float emFade = 1.0 - smoothstep(14.0, 52.0, length(cameraPosition - vWorldPos)) * 0.5;
        vec3 col = albedo * directLight + uStarColor * spec * uStarPower * 0.82;
        col += uEmissiveColor * emissiveMask * uEmissiveStrength * emFade;
        gl_FragColor = vec4(col, 1.0);
      }
    `,
  });
}

/** Volumetric 3D tapered Comet Plume material with soft Fresnel boundary dissolve & non-periodic FBM plasma advection. */
export function createCometRibbonMaterial(
  color: string,
  starColor: string,
  isIon: boolean,
  opacity = 0.75,
  brightness = 1.0,
  noiseTex?: THREE.DataTexture,
): THREE.ShaderMaterial {
  return new THREE.ShaderMaterial({
    transparent: true,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
    side: THREE.FrontSide,
    uniforms: {
      uTime: { value: 0 },
      uNoiseTex: { value: noiseTex ?? null },
      uHasNoise: { value: noiseTex ? 1.0 : 0.0 },
      uColor: { value: new THREE.Color(color) },
      uStarColor: { value: new THREE.Color(starColor) },
      uIsIon: { value: isIon ? 1.0 : 0.0 },
      uOpacity: { value: opacity },
      uBrightness: { value: brightness },
      uSolarHeat: { value: 1.0 },
    },
    vertexShader: /* glsl */ `
      varying vec2 vUv;
      varying vec3 vNormalW;
      varying vec3 vWorldPos;
      void main() {
        vUv = uv;
        vec4 wp = modelMatrix * vec4(position, 1.0);
        vWorldPos = wp.xyz;
        vNormalW = normalize(mat3(modelMatrix) * normal);
        gl_Position = projectionMatrix * viewMatrix * wp;
      }
    `,
    fragmentShader: /* glsl */ `
      uniform float uTime;
      uniform sampler2D uNoiseTex;
      uniform float uHasNoise;
      uniform vec3 uColor;
      uniform vec3 uStarColor;
      uniform float uIsIon;
      uniform float uOpacity;
      uniform float uBrightness;
      uniform float uSolarHeat;
      varying vec2 vUv;
      varying vec3 vNormalW;
      varying vec3 vWorldPos;

      void main() {
        float t = vUv.y;
        vec3 N = normalize(vNormalW);
        vec3 V = normalize(cameraPosition - vWorldPos);
        float facing = abs(dot(N, V));
        float volSoft = pow(max(1e-4, facing), uIsIon > 0.5 ? 1.7 : 1.35);

        float along = pow(max(1e-4, 1.0 - t), uIsIon > 0.5 ? 1.55 : 1.95) * smoothstep(0.0, 0.08, t);

        float flow = 0.72;
        if (uHasNoise > 0.5) {
          float speed = uIsIon > 0.5 ? 0.36 : 0.14;
          vec2 nUv1 = vec2(vUv.x * 1.4, t * 1.15 - uTime * speed);
          vec2 nUv2 = vec2(vUv.x * 2.6 + 0.37, t * 2.4 - uTime * speed * 1.45);
          float n1 = texture2D(uNoiseTex, nUv1).r;
          float n2 = texture2D(uNoiseTex, nUv2).g;
          float streak = smoothstep(0.18, 0.88, n1 * 0.62 + n2 * 0.38);
          flow = mix(0.42, 1.15, streak);
        }

        float distFade = 1.0 - smoothstep(14.0, 56.0, length(cameraPosition - vWorldPos)) * 0.62;
        float alpha = volSoft * along * flow * uOpacity * uSolarHeat * distFade;
        if (alpha < 0.005) discard;

        vec3 baseTint = uIsIon > 0.5
          ? mix(uColor, uStarColor, 0.2)
          : mix(uColor, uStarColor, 0.58);
        vec3 core = mix(baseTint, mix(vec3(0.95, 0.97, 1.0), uStarColor, 0.35), pow(max(1e-4, 1.0 - t), 2.8) * facing * 0.6) * uBrightness * uSolarHeat;
        gl_FragColor = vec4(core, clamp(alpha, 0.0, 0.85));
      }
    `,
  });
}

/** Gossamer dynamic rolling comet trail shader (like smoke/sparkler bending naturally with orbital turns & solar wind!). */
export function createCometTrailMaterial(
  color: string,
  starColor: string,
  isIon: boolean,
  opacity: number,
  brightness: number,
  noiseTex?: THREE.DataTexture,
): THREE.ShaderMaterial {
  return new THREE.ShaderMaterial({
    transparent: true,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
    side: THREE.DoubleSide,
    uniforms: {
      uTime: { value: 0 },
      uNoiseTex: { value: noiseTex ?? null },
      uHasNoise: { value: noiseTex ? 1.0 : 0.0 },
      uColor: { value: new THREE.Color(color) },
      uStarColor: { value: new THREE.Color(starColor) },
      uIsIon: { value: isIon ? 1.0 : 0.0 },
      uOpacity: { value: opacity },
      uBrightness: { value: brightness },
      uSolarHeat: { value: 1.0 },
    },
    vertexShader: /* glsl */ `
      varying vec2 vUv;
      varying vec3 vWorldPos;
      void main() {
        vUv = uv;
        vec4 wp = modelMatrix * vec4(position, 1.0);
        vWorldPos = wp.xyz;
        gl_Position = projectionMatrix * viewMatrix * wp;
      }
    `,
    fragmentShader: /* glsl */ `
      uniform float uTime;
      uniform sampler2D uNoiseTex;
      uniform float uHasNoise;
      uniform vec3 uColor, uStarColor;
      uniform float uIsIon, uOpacity, uBrightness, uSolarHeat;
      varying vec2 vUv;
      varying vec3 vWorldPos;

      void main() {
        // vUv.x = age (0 = head, 1 = faded tip), vUv.y = cross-ribbon (0..1, center at 0.5)
        float t = clamp(vUv.x, 0.0, 1.0);
        float across = abs(vUv.y * 2.0 - 1.0);
        float widthSoft = pow(max(1e-4, 1.0 - smoothstep(0.0, 1.0, across)), uIsIon > 0.5 ? 2.1 : 1.75);
        float along = smoothstep(0.0, 0.055, t) * pow(max(1e-4, 1.0 - t), uIsIon > 0.5 ? 1.5 : 1.9);

        float wisp = 0.78;
        if (uHasNoise > 0.5) {
          float spd = uIsIon > 0.5 ? 0.32 : 0.12;
          float n1 = texture2D(uNoiseTex, vec2(t * 1.6 - uTime * spd, vUv.y * 1.3 + t * 0.2)).r;
          float n2 = texture2D(uNoiseTex, vec2(t * 3.1 - uTime * spd * 1.35, vUv.y * 2.1 + 0.31)).g;
          wisp = mix(0.42, 1.18, smoothstep(0.18, 0.88, n1 * 0.62 + n2 * 0.38));
        }

        float distFade = 1.0 - smoothstep(14.0, 56.0, length(cameraPosition - vWorldPos)) * 0.66;
        float alpha = widthSoft * along * wisp * uOpacity * uSolarHeat * distFade;
        if (alpha < 0.004) discard;

        vec3 baseTint = uIsIon > 0.5 ? mix(uColor, uStarColor, 0.2) : mix(uColor, uStarColor, 0.55);
        vec3 col = mix(baseTint, mix(vec3(0.95, 0.97, 1.0), uStarColor, 0.3), pow(max(1e-4, 1.0 - t), 3.0) * (1.0 - across) * 0.55) * uBrightness * uSolarHeat;
        gl_FragColor = vec4(col, clamp(alpha, 0.0, 0.78));
      }
    `,
  });
}
