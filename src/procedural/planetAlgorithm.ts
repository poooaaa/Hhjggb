import { clampChroma, formatHex, interpolate, samples } from 'culori';
import PoissonDiskSampling from 'poisson-disk-sampling';
import Delaunator from 'delaunator';
import chroma from 'chroma-js';
import { JUPITER_MEAN_RADIUS_KM, KM_PER_AU } from 'astronomy-engine';
import { randomBeta, randomLogNormal, randomPareto } from 'd3-random';
import { interpolateCubehelixLong } from 'd3-interpolate';
import Spline from 'cubic-spline';
import { SeededRNG, clamp, hslToHex, wrapHue } from './prng';

export type PaletteHarmony =
  | 'Analog'
  | 'Komplementer'
  | 'Split-Komplementer'
  | 'Triadik'
  | 'Termal'
  | 'Spektral'
  | 'Multi-Bioma';

export type PlanetSurfaceType =
  | 'ocean'
  | 'terrestrial'
  | 'highland'
  | 'gas'
  | 'ice'
  | 'volcanic'
  | 'barren';

export type AtmosphereAlgorithm =
  | 'Tidak Ada'
  | 'Rayleigh Tipis'
  | 'Haze Tebal'
  | 'Scatter Ganda'
  | 'Ion Terionisasi'
  | 'Debu Rendah';

export type AuroraShape = 'ribbon' | 'spiral' | 'arcs' | 'tilted';

export type RingProfile =
  | 'Ark Tipis Neptunus'
  | 'Pita Tipis'
  | 'Berlapis Klasik'
  | 'Cincin Ganda'
  | 'Halo Raksasa';

export interface MaterialYouTheme {
  primary: string;
  onPrimary: string;
  primaryContainer: string;
  onPrimaryContainer: string;
  secondaryContainer: string;
  onSecondaryContainer: string;
  surface: string;
  surfaceContainer: string;
  surfaceContainerHigh: string;
  onSurface: string;
  onSurfaceVariant: string;
  outline: string;
  outlineVariant: string;
}

export interface RingGenome {
  profile: RingProfile;
  innerRadius: number;
  outerRadius: number;
  thicknessRatio: number;
  tiltX: number;
  tiltZ: number;
  opacity: number;
  bandFreq: number;
  bandSharpness: number;
  gapSeed: number;
  gapWidth: number;
  doubleGapPos: number;
  colorInner: string;
  colorMid: string;
  colorOuter: string;
  shardCount: number;
  orbitSpeed: number;
  bandPositions: [number, number, number, number];
  bandWidths: [number, number, number, number];
  bandOpacities: [number, number, number, number];
  arcPatchiness: number;
  ringIrregularity: number;
}

export interface StormSpec {
  center: [number, number, number];
  size: number;
  intensity: number;
  spinDir: number;
  driftSpeed: number; // independent per-storm zonal drift rate
  spinSpeed: number; // independent per-storm internal swirl rate
  styleMix: number; // 0 = Jupiter oval anticyclone, 1 = logarithmic spiral hurricane
  aspect: number; // 1.0 = circular, up to 2.25 = elongated Jupiter band storm
  armCount: number; // 1..5 spiral feeder bands
  winding: number; // spiral curl tightness
  tilt: number; // orientation angle on local tangent plane
  color: string;
  colorB: string;
}

export interface AuroraGenome {
  shape: AuroraShape;
  shapeLabel: string;
  positionLabel: string;
  tiltX: number;
  tiltY: number;
  tiltZ: number;
  hasNorth: boolean;
  hasSouth: boolean;
  hasSecondaryRibbon: boolean;
  secTiltX: number;
  secTiltY: number;
  secTiltZ: number;
  latitudeOffset: number; // full free range from equator (-0.85) to polar caps (1.18)
  arcSpan: number; // radians: short sweeping arcs to giant global wraps
  heightScale: number; // fraction of planetRadius
  waveAmp: number;
  colorA: string;
  colorB: string;
  colorC: string;
  intensity: number;
  speed: number;
  waveFreq: number;
  seed: number;
}

export interface MoonletGenome {
  id: string;
  seed: number;
  radius: number;
  orbitRadius: number;
  eccentricity: number;
  inclination: number;
  ascendingNode: number;
  phase: number;
  orbitSpeed: number;
  spinSpeed: number;
  color: string;
}

export interface MoonGenome {
  id: string;
  name: string;
  seed: number;
  surfaceTypeLabel: string;
  radius: number;
  radiusKm: number;
  orbitRadius: number;
  orbitInclination: number;
  ascendingNode: number;
  eccentricity: number;
  initialPhase: number;
  orbitSpeed: number;
  rotationSpeed: number;
  isTidallyLocked: boolean;
  isShepherd: boolean;
  axialTilt: number;
  oblateness: number;
  displacementAmp: number;
  craterDensity: number;
  craterDepth: number;
  craterComplexity: number;
  craterScaleMix: number;
  smoothnessFactor: number;
  noiseScale: number;
  ridgeWeight: number;
  mareMix: number;
  mareThreshold: number;
  lineaeMix: number;
  rayMix: number;
  duneMix: number;
  duneFreq: number;
  swirlWarp: number;
  emissiveMode: number;
  noiseOffset: [number, number, number];
  palette: [string, string, string, string];
  roughness: number;
  specularStrength: number;
  hasGlow: boolean;
  glowColor: string;
  emissiveStrength: number;
  emissiveColor: string;
  moonlets: MoonletGenome[];
}

export interface AsteroidBeltGenome {
  rockCount: number;
  innerRadius: number;
  outerRadius: number;
  verticalSpread: number;
  tiltX: number;
  tiltZ: number;
  baseSpeed: number;
  archetypeCount: number;
  palette: [string, string, string];
  strayCount: number;
}

export interface MeteorGenome {
  id: string;
  semiMajor: number;
  eccentricity: number;
  inclination: number;
  ascendingNode: number;
  phase: number;
  speed: number;
  size: number;
  ionTailLength: number;
  dustTailLength: number;
  ionOpacity: number;
  dustOpacity: number;
  tailCurve: number;
  comaSize: number;
  comaBrightness: number;
  coreColor: string;
  ionColor: string;
  dustColor: string;
  sparkleCount: number;
  seed: number;
}

export type NebulaShape =
  | 'filament'
  | 'ring'
  | 'bipolar'
  | 'diffuse'
  | 'vortex'
  | 'pillar'
  | 'shockwave';

export interface NebulaCloudSpec {
  dir: [number, number, number];
  shape: NebulaShape;
  size: number;
  stretch: number;
  twist: number;
  brightness: number;
  isClose: boolean;
  proximityLabel: string;
  colorA: string;
  colorB: string;
  colorC: string;
}

export interface StarfieldGenome {
  count: number;
  densityLabel: string;
  isGalacticCore: boolean;
  coreDir: [number, number, number];
  coreColor: string;
  coreIntensity: number;
  clusterCount: number;
  bandStrength: number;
  bandTilt: [number, number, number];
  dustStrength: number;
  voidStrength: number;
  distributionLabel: string;
}

export type DistantBodyKind =
  | 'planet'
  | 'galaxy'
  | 'barred-galaxy'
  | 'elliptical'
  | 'ring-galaxy'
  | 'abstract-galaxy'
  | 'interacting-pair'
  | 'blackhole-lensed'
  | 'blackhole-quasar'
  | 'blackhole-feeding'
  | 'blackhole-lens'
  | 'pulsar'
  | 'planetary-nebula'
  | 'supernova-remnant'
  | 'globular-cluster';

export interface DistantBodySpec {
  dir: [number, number, number];
  distance: number;
  radius: number;
  colorA: string;
  colorB: string;
  colorC: string;
  colorD: string;
  hasGlow: boolean;
  isBlackHole: boolean;
  kind: DistantBodyKind;
  galaxyLabel: string;
  armCount: number;
  winding: number;
  bulgeSize: number;
  barStrength: number;
  ellipticalMix: number;
  ringWeight: number;
  ringRadius: number;
  chaosWeight: number;
  warpAmount: number;
  armSharpness: number;
  armBreakage: number;
  lobeAsymmetry: number;
  clumpiness: number;
  coreOffset: [number, number];
  hasCompanion: boolean;
  companionOffset: [number, number];
  companionScale: number;
  bridgeStrength: number;
  jetAngle: number;
  jetPower: number;
  lensStrength: number;
  spinSpeed: number;
  dustStrength: number;
  tiltX: number;
  tiltY: number;
  tiltZ: number;
  brightness: number;
  isClose: boolean;
  proximityLabel: string;
  seed: number;
}

export interface CompanionStarSpec {
  id: string;
  dir: [number, number, number];
  starKelvin: number;
  color: string;
  discSize: number;
  angularScale: number;
  intensity: number;
  distanceAU: number;
  distanceLabel: string;
}

export interface LightGenome {
  azimuth: number;
  elevation: number;
  direction: [number, number, number];
  starKelvin: number;
  starDistanceAU: number;
  starDimFactor: number; // dim twilight star vs blazing bright star
  distanceLabel: string;
  starColor: string;
  sunDiscSize: number;
  intensity: number;
  systemTypeLabel: string;
  companionStars: CompanionStarSpec[];
  fillColor: string;
  ambientColor: string;
  rimColor: string;
  nebulae: NebulaCloudSpec[];
  isNebulaCore: boolean;
  nebulaBaseA: string;
  nebulaBaseB: string;
  vignetteStrength: number;
  cosmicDustCount: number;
  cosmicDustColor: string;
  distantBodies: DistantBodySpec[];
  starfield: StarfieldGenome;
}

export type OrbitalRegime = 'rogue' | 'tidally-locked' | 'circumbinary' | 'retrograde' | 'standard';

export interface PlanetGenome {
  seed: string;
  numericSeed: number;
  name: string;
  surfaceType: PlanetSurfaceType;
  classification: string;
  harmony: PaletteHarmony;
  uiTheme: MaterialYouTheme;

  // Real astrophysical orbital & magnetospheric context
  isRoguePlanet: boolean;
  orbitalRegime: OrbitalRegime;
  orbitalRegimeLabel: string;
  habitableZoneLabel: string;
  magnetosphereStrength: number;
  magnetosphereLabel: string;

  // Physical & positional traits
  radius: number;
  radiusKm: number;
  positionOffset: [number, number, number];
  oblateness: number;
  axialTilt: number;
  rotationSpeed: number;
  planetSpinAxis: [number, number, number];
  cloudSpinAxis: [number, number, number];
  cloudSpinAxis2: [number, number, number];
  auroraSpinSpeed: number;
  ringWobbleSpeed: number;
  surfaceGravityG: number;
  massEarth: number;
  ageGyr: number;
  temperatureK: number;
  atmospherePressureAtm: number;

  // Continuous terrain & surface architecture (zero rigid presets!)
  isGasGiant: boolean;
  isPureOcean: boolean;
  surfaceLabel: string;
  gasMix: number;
  oceanLevel: number;
  volcanism: number;
  icyFactor: number;
  craterDensity: number;
  craterDepth: number;
  craterStyleMix: number;
  surfaceComplexity: number; // 0.08 = ultra-clean minimalist plains + few craters, 1.0 = intricate layered geology
  tectonicScale: number; // realistic continental/mountain belt clustering (prevents uniform all-highland globes)
  /** [continentScale, continentWeight, continentBias, continentSharpness] — continuous landmass generator from Pangaea supercontinents to archipelagos */
  continentParams: [number, number, number, number];
  ridgeWeight: number;
  strataStrength: number; // layered height-based rock/cliff strata
  duneStrength: number; // wind-sculpted bands/dunes
  fractureStrength: number; // tectonic / cryo / glowing rifts
  regionalBiomeMix: number; // how strongly different areas shift hue/palette!
  warpStrength: number;
  noiseScale: number;
  bandFrequency: number;
  bandTurbulence: number;
  polarCapLat: number;
  surfaceMotionFactor: number; // >0 enables Jupiter-style live drifting jet bands & swirling vortex storms!
  surfaceFlowSpeed: number;
  storms: StormSpec[];
  tectonicPlates: Array<{ center: [number, number, number]; drift: [number, number, number] }>;
  noiseOffset: [number, number, number];
  bumpStrength: number;
  specularStrength: number;
  roughnessBase: number;
  emissiveThreshold: number;
  emissiveStrength: number;

  // High-grade OKLCH perceptual biome palettes (7-stop ramp + regional + crater contrast!)
  biomeRamp: [string, string, string, string, string, string, string];
  regionalTintA: string;
  regionalTintB: string;
  regionalTintC: string;
  craterRimColor: string;
  emissiveColor: string;
  oceanTint: string;

  // Distinct algorithmic atmosphere models (with continuous algorithmic thickness, wind flow & multi-color gradient!)
  hasAtmosphere: boolean;
  atmosphereAlgo: AtmosphereAlgorithm;
  atmosphereThicknessLabel: string;
  atmosphereModeIndex: number; // 0=none, 1=rayleigh, 2=thick haze, 3=dual scatter, 4=ionized, 5=low dust
  atmosphereDensity: number;
  atmosphereScale: number;
  fresnelPower: number;
  atmoFlowSpeed: number;
  atmosphereInnerColor: string;
  atmosphereMidColor: string;
  atmosphereOuterColor: string;
  sunsetColor: string;
  atmosphereRipple: number;

  // Moving clouds with continuous algorithmic morphology (thick blankets, long bands, giant puffs, broken patchy, wisps!)
  hasClouds: boolean;
  cloudStyle: 'blanket' | 'bands' | 'puffs' | 'broken' | 'wisps';
  cloudStyleLabel: string;
  cloudCoverage: number;
  cloudScale: number;
  cloudStretchXZ: number;
  cloudStretchY: number;
  cloudEdgeSoftness: number;
  cloudSpeed: number;
  cloudSwirl: number;
  cloudColor: string;
  cloudStormColor: string;
  cloudOpacity: number;
  hasSecondaryClouds: boolean;
  cloudSpeed2: number;
  hasLightning: boolean;
  lightningColor: string;
  lightningIntensity: number;
  aurora: AuroraGenome | null;

  // Optional structures
  rings: RingGenome | null;
  moons: MoonGenome[];
  asteroids: AsteroidBeltGenome;
  meteors: MeteorGenome[];
  lighting: LightGenome;
}

const ONSETS = [
  'K', 'V', 'Z', 'T', 'S', 'R', 'N', 'M', 'L', 'X', 'A', 'E', 'O',
  'Kr', 'Vr', 'Th', 'Sh', 'Dr', 'Br', 'Cl', 'Sy', 'Ny', 'Or', 'Ar', 'El', 'Ul', 'Cy', 'Ph',
];
const VOWELS = ['a', 'e', 'i', 'o', 'u', 'ae', 'ei', 'ia', 'oa', 'y', 'au', 'io'];
const CODAS = ['', '', '', 'n', 'r', 's', 'x', 'l', 'th', 'v', 'k', 'm', 'z', 'nd', 'rn', 'st'];
const SUFFIXES = ['', '', 'is', 'on', 'os', 'ar', 'us', 'ia', 'ea', 'or', 'um', 'en', 'ax', 'ir'];

function buildProceduralName(rng: SeededRNG, isMoon = false): string {
  const syllables = isMoon ? rng.int(1, 2) : rng.int(2, 3);
  let raw = '';
  for (let i = 0; i < syllables; i++) {
    const o = rng.pick(ONSETS);
    const v = rng.pick(VOWELS);
    const c = i === syllables - 1 ? rng.pick(CODAS) : rng.chance(0.3) ? rng.pick(['r', 'n', 'l', 's']) : '';
    raw += (i === 0 ? o : o.toLowerCase()) + v + c;
  }
  if (!isMoon && rng.chance(0.45) && raw.length < 7) {
    raw += rng.pick(SUFFIXES);
  }
  const clean = raw.charAt(0).toUpperCase() + raw.slice(1).toLowerCase();
  if (isMoon) {
    return rng.chance(0.45) ? `${clean}-${rng.int(1, 9)}` : clean;
  }
  const numeral = rng.chance(0.55) ? ` ${rng.pick(['I', 'II', 'III', 'IV', 'V', 'VI', 'VII', 'IX', 'XI', 'b', 'c', 'd', 'e'])}` : '';
  const catalog = rng.chance(0.28) ? `-${rng.int(10, 998)}` : '';
  return `${clean}${catalog}${numeral}`;
}

function oklchToHex(l: number, c: number, h: number): string {
  const safe = clampChroma(
    { mode: 'oklch', l: clamp(l, 0.04, 0.97), c: clamp(c, 0, 0.34), h: wrapHue(h) },
    'oklch',
  );
  return formatHex(safe) ?? '#888888';
}

function buildOklchGradient(stopsHex: string[], count: number): string[] {
  const oklchInterp = interpolate(stopsHex, 'oklch');
  const helixInterp =
    stopsHex.length >= 2
      ? interpolateCubehelixLong(stopsHex[0], stopsHex[stopsHex.length - 1])
      : null;
  return samples(count).map((t) => {
    const baseHex = formatHex(clampChroma(oklchInterp(t), 'oklch')) ?? stopsHex[0];
    if (!helixInterp) return baseHex;
    // Blend subtle cubehelix perceptual luminance curve for silky midtones
    return formatHex(clampChroma(interpolate([baseHex, helixInterp(t)], 'oklch')(0.18), 'oklch')) ?? baseHex;
  });
}

function kelvinToHex(kelvin: number): string {
  return chroma.temperature(clamp(kelvin, 1800, 15000)).hex();
}

function buildMaterialYouTheme(sourceHue: number, sourceSat: number): MaterialYouTheme {
  const h = wrapHue(sourceHue);
  const s = clamp(sourceSat, 0.28, 0.72);
  return {
    primary: hslToHex(h, clamp(s * 1.05, 0.45, 0.85), 0.78),
    onPrimary: hslToHex(h, clamp(s * 0.9, 0.35, 0.78), 0.14),
    primaryContainer: hslToHex(h, clamp(s * 0.72, 0.28, 0.62), 0.26),
    onPrimaryContainer: hslToHex(h, clamp(s * 0.7, 0.32, 0.72), 0.9),
    secondaryContainer: hslToHex(wrapHue(h + 24), clamp(s * 0.36, 0.12, 0.34), 0.21),
    onSecondaryContainer: hslToHex(wrapHue(h + 18), 0.28, 0.9),
    surface: hslToHex(h, 0.12, 0.06),
    surfaceContainer: hslToHex(h, 0.14, 0.1),
    surfaceContainerHigh: hslToHex(h, 0.15, 0.145),
    onSurface: hslToHex(h, 0.1, 0.93),
    onSurfaceVariant: hslToHex(h, 0.1, 0.71),
    outline: hslToHex(h, 0.14, 0.38),
    outlineVariant: hslToHex(h, 0.14, 0.22),
  };
}

function generateHarmonicHues(rng: SeededRNG): { harmony: PaletteHarmony; hues: [number, number, number, number, number, number] } {
  const base = rng.range(0, 360);
  const harmony = rng.pick<PaletteHarmony>([
    'Analog',
    'Komplementer',
    'Split-Komplementer',
    'Triadik',
    'Termal',
    'Spektral',
    'Multi-Bioma',
  ]);

  let hues: [number, number, number, number, number, number];
  switch (harmony) {
    case 'Analog': {
      const step = rng.range(18, 38) * rng.sign();
      hues = [base, wrapHue(base + step), wrapHue(base + step * 2), wrapHue(base - step * 1.4), wrapHue(base + step * 3), wrapHue(base - step * 2.2)];
      break;
    }
    case 'Komplementer': {
      const shift = rng.range(-18, 18);
      hues = [base, wrapHue(base + 18 + shift), wrapHue(base + 180 + shift), wrapHue(base + 160), wrapHue(base + 48), wrapHue(base + 212)];
      break;
    }
    case 'Split-Komplementer': {
      const spread = rng.range(22, 42);
      hues = [base, wrapHue(base + 180 - spread), wrapHue(base + 180 + spread), wrapHue(base + spread * 0.6), wrapHue(base + 95), wrapHue(base - 65)];
      break;
    }
    case 'Triadik': {
      const jitter = rng.range(-16, 16);
      hues = [base, wrapHue(base + 120 + jitter), wrapHue(base + 240 - jitter), wrapHue(base + 60), wrapHue(base + 180), wrapHue(base + 300)];
      break;
    }
    case 'Termal': {
      const warm = rng.range(4, 48);
      const cool = wrapHue(warm + rng.range(165, 220));
      hues = [cool, wrapHue(cool + 18), warm, wrapHue(warm + 32), wrapHue(cool - 26), wrapHue(warm - 24)];
      break;
    }
    case 'Spektral': {
      const step = rng.range(38, 68) * rng.sign();
      hues = [base, wrapHue(base + step), wrapHue(base + step * 2.1), wrapHue(base + step * 3.1), wrapHue(base + step * 4.2), wrapHue(base + step * 5.1)];
      break;
    }
    case 'Multi-Bioma': {
      hues = [rng.range(0, 360), rng.range(0, 360), rng.range(0, 360), rng.range(0, 360), rng.range(0, 360), rng.range(0, 360)];
      break;
    }
  }
  return { harmony, hues };
}

function randomUnitVec(rng: SeededRNG): [number, number, number] {
  const theta = rng.range(0, Math.PI * 2);
  const phi = Math.acos(rng.range(-1, 1));
  return [
    Math.sin(phi) * Math.cos(theta),
    Math.cos(phi),
    Math.sin(phi) * Math.sin(theta),
  ];
}

export function generatePlanetGenome(seedInput: string): PlanetGenome {
  const seed = seedInput.trim() || 'AETH-0001';
  const rng = new SeededRNG(seed);
  const numericSeed = Math.floor(rng.next() * 0xffffffff);

  // ~9% chance of a true Rogue Planet (Planet Pengembara) wandering interstellar space without a host star!
  const isRoguePlanet = rng.chance(0.09);

  // Pure continuous planetary constitution: NO discrete planet templates!
  // Every physical trait evolves continuously and independently, allowing infinite hybrids.
  const gasMix = rng.weighted([
    { value: 0.0, weight: 0.62 },                    // solid / oceanic / hybrid lithosphere
    { value: rng.range(0.18, 0.56), weight: 0.14 },  // semi-gaseous / super-dense shroud hybrid!
    { value: rng.range(0.68, 1.0), weight: 0.24 },   // deep gas / ice giant atmosphere
  ]);
  const isGasGiant = gasMix > 0.62;

  const radius = isGasGiant
    ? rng.range(2.25, 3.35)
    : rng.range(1.06, 2.38) + gasMix * 0.45;
  const radiusKm = Math.round(
    isGasGiant
      ? clamp((radius - 2.0) * (JUPITER_MEAN_RADIUS_KM * 0.62) + rng.range(12000, 26000), 18500, 82000)
      : clamp(radius * 4850 + rng.range(-900, 2800), 1950, 16800),
  );

  const positionOffset: [number, number, number] = [
    rng.range(-1.4, 1.4),
    rng.range(-0.7, 0.7),
    rng.range(-1.2, 1.2),
  ];

  // Continuous thermal, volcanic, cryo & liquid spectrum
  const baseTempRaw = isRoguePlanet
    ? rng.weighted([
        { value: rng.range(28, 140), weight: 0.68 },
        { value: rng.range(150, 560), weight: 0.32 }, // internal radiogenic / Kelvin-Helmholtz warmth
      ])
    : Math.pow(rng.next(), 1.35) * 1180 + 42;
  const tempK = Math.round(baseTempRaw);

  const volcanism = isGasGiant
    ? rng.chance(0.15) ? rng.range(0.12, 0.42) : 0.0
    : clamp(
        (tempK > 460 ? rng.range(0.45, 1.0) : Math.pow(rng.next(), 2.2) * 0.85) +
          (isRoguePlanet ? rng.range(0.0, 0.24) : 0),
        0,
        1,
      );

  const icyFactor = isGasGiant
    ? clamp((200 - tempK) / 145, 0, 0.9)
    : clamp((255 - tempK) / 170 + rng.range(-0.18, 0.28), 0, 1);

  const oceanLevel = isGasGiant
    ? 0
    : clamp(
        Math.pow(rng.next(), 1.1) * (1 - volcanism * 0.35) +
          (rng.chance(0.16) ? rng.range(0.78, 0.98) : 0),
        0,
        0.99,
      );
  const isPureOcean = !isGasGiant && oceanLevel > 0.82 && volcanism < 0.35;

  // Emergent descriptive surfaceType (derived AFTER continuous genes, never driving them!)
  const surfaceType: PlanetSurfaceType = isGasGiant
    ? 'gas'
    : volcanism > 0.62
      ? 'volcanic'
      : icyFactor > 0.64 && oceanLevel < 0.5
        ? 'ice'
        : isPureOcean
          ? 'ocean'
          : oceanLevel < 0.14
            ? 'barren'
            : rng.chance(0.45)
              ? 'highland'
              : 'terrestrial';

  // Simple/classic world archetype bias: ~48% of worlds stay clean & restrained like Mars, Mercury, or Earth!
  const isSimpleWorld = rng.chance(isGasGiant ? 0.38 : 0.52);

  // Atmosphere (can genuinely be NONE on solid planets, or paper-thin to giant swollen shroud!)
  const hasAtmosphere = isGasGiant
    ? true
    : rng.chance(
        clamp(
          (isSimpleWorld ? 0.34 : 0.48) + oceanLevel * 0.42 + volcanism * 0.14,
          0.22,
          0.92,
        ),
      );

  let atmosphereAlgo: AtmosphereAlgorithm = 'Tidak Ada';
  let atmosphereThicknessLabel = 'Hampa';
  let atmosphereModeIndex = 0;
  let atmosphereDensity = 0;
  let atmosphereScale = 1.0;
  let fresnelPower = 3.0;
  let atmosphereRipple = 0;

  if (hasAtmosphere) {
    const modePick = rng.weighted<{ algo: AtmosphereAlgorithm; idx: number }>([
      { value: { algo: 'Rayleigh Tipis', idx: 1 }, weight: isSimpleWorld ? 0.38 : 0.25 },
      { value: { algo: 'Haze Tebal', idx: 2 }, weight: isGasGiant ? 0.34 : 0.22 },
      { value: { algo: 'Scatter Ganda', idx: 3 }, weight: isSimpleWorld ? 0.16 : 0.24 },
      { value: { algo: 'Ion Terionisasi', idx: 4 }, weight: isSimpleWorld ? 0.06 : 0.14 },
      { value: { algo: 'Debu Rendah', idx: 5 }, weight: isGasGiant ? 0.08 : isSimpleWorld ? 0.2 : 0.15 },
    ]);
    atmosphereAlgo = modePick.algo;
    atmosphereModeIndex = modePick.idx;

    // Continuous algorithmic thickness gene (independent of fixed presets: from paper-thin exosphere to deep swollen shroud!)
    const thicknessGene = Math.pow(rng.next(), isGasGiant ? 0.78 : isSimpleWorld ? 1.35 : 1.05);
    atmosphereDensity = clamp(0.18 + thicknessGene * 0.72 + rng.range(-0.06, 0.06), 0.14, 0.92);
    atmosphereScale = clamp(1.035 + thicknessGene * (isGasGiant ? 0.28 : 0.3) + rng.range(-0.01, 0.025), 1.03, 1.38);
    fresnelPower = clamp(4.05 - thicknessGene * 2.1 + rng.range(-0.28, 0.28), 1.65, 4.45);
    atmosphereRipple = atmosphereModeIndex === 4 ? rng.range(0.32, 0.76) : rng.range(0.08, 0.36);

    atmosphereThicknessLabel =
      thicknessGene < 0.22
        ? 'Sangat Tipis'
        : thicknessGene < 0.45
          ? 'Tipis'
          : thicknessGene < 0.72
            ? 'Sedang'
            : thicknessGene < 0.88
              ? 'Tebal'
              : 'Sangat Tebal';
  }
  const atmoFlowSpeed = hasAtmosphere ? rng.range(0.06, 0.42) * (rng.chance(0.25) ? -1 : 1) : 0;

  const atmospherePressureAtm = Number(
    (!hasAtmosphere
      ? 0
      : isGasGiant
        ? rng.range(18, 145)
        : Math.pow(atmosphereDensity, 1.7) * rng.range(0.28, 4.5)
    ).toFixed(2),
  );

  const surfaceGravityG = Number(
    (isGasGiant ? rng.range(0.85, 2.75) : clamp((radiusKm / 6371) * rng.range(0.65, 1.28), 0.18, 2.45)).toFixed(2),
  );
  // Physically grounded Earth-mass ratio: M/Me = g_ratio * (R/Re)^2
  const rRatio = radiusKm / 6371;
  const rawMassEarth = surfaceGravityG * rRatio * rRatio;
  const massEarth =
    rawMassEarth >= 10
      ? Math.round(rawMassEarth)
      : rawMassEarth >= 1
        ? Number(rawMassEarth.toFixed(1))
        : Number(Math.max(0.01, rawMassEarth).toFixed(2));
  // Deterministic planetary age in billions of years (Gyr)
  const ageGyr = Number(
    rng.weighted([
      { value: rng.range(0.2, 1.4), weight: 0.16 }, // young proto/active world
      { value: rng.range(1.5, 5.8), weight: 0.56 }, // mature Earth/Jupiter-like age
      { value: rng.range(5.9, 12.6), weight: 0.28 }, // ancient cosmic world
    ]).toFixed(1),
  );

  const axialTilt = rng.weighted([
    { value: rng.range(0.02, 0.28), weight: 0.54 },
    { value: rng.range(0.28, 0.62), weight: 0.32 },
    { value: rng.range(0.62, 1.48), weight: 0.14 }, // includes Uranus-like extreme sideways roll!
  ]);

  let rotationSpeed = rng.range(0.008, isGasGiant ? 0.042 : 0.024) * (rng.chance(0.18) ? -1 : 1);
  const oblateness = isGasGiant ? rng.range(0.035, 0.095) : rng.range(0.0, 0.018);

  // Algorithmic magnetosphere strength (driven by rapid spin + mass; protects atmosphere & powers auroras)
  const magnetosphereStrength = clamp(
    (isGasGiant ? 0.78 : Math.abs(rotationSpeed) * 18.0 + (radiusKm / 12000) * 0.4) + rng.range(-0.22, 0.28),
    0.02,
    1.0,
  );
  const magnetosphereLabel =
    magnetosphereStrength < 0.18
      ? 'Sangat Lemah'
      : magnetosphereStrength < 0.42
        ? 'Lemah'
        : magnetosphereStrength < 0.74
          ? 'Sedang'
          : 'Kuat (Dipol Aktif)';

  // Independent algorithmic rotation axes so clouds, auroras, planet & rings never feel rigidly locked
  const planetSpinAxis: [number, number, number] = [
    rng.range(-0.14, 0.14),
    1.0,
    rng.range(-0.14, 0.14),
  ];
  const cloudSpinAxis: [number, number, number] = [
    rng.range(-0.34, 0.34),
    rng.range(0.82, 1.0),
    rng.range(-0.34, 0.34),
  ];
  const cloudSpinAxis2: [number, number, number] = [
    rng.range(-0.52, 0.52),
    rng.range(0.6, 1.0),
    rng.range(-0.52, 0.52),
  ];
  const auroraSpinSpeed = rng.range(0.006, 0.032) * rng.sign();
  const ringWobbleSpeed = rng.range(0.003, 0.014) * rng.sign();

  // Perceptual OKLCH high-grade multi-biome color palette (via culori — zero muddy midtones!)
  const { harmony, hues } = generateHarmonicHues(rng);
  const [h0, h1, h2, h3, h4, h5] = hues;
  const satBoost = rng.range(0.28, 0.92);
  const oklchChroma = clamp(satBoost * 0.24, 0.03, 0.26);

  const deepL = clamp(0.24 + gasMix * 0.14 + icyFactor * 0.12 + volcanism * 0.28, 0.2, 0.68);
  const midL = clamp(0.48 + gasMix * 0.16 + icyFactor * 0.2, 0.36, 0.78);
  const highL = clamp(0.68 + icyFactor * 0.18 + gasMix * 0.1, 0.54, 0.89);
  const peakL = clamp(0.84 + icyFactor * 0.1, 0.72, 0.96);

  const anchorA = oklchToHex(deepL, oklchChroma * (1.05 + volcanism * 0.25), h0);
  const anchorB = oklchToHex(midL, oklchChroma * 0.96, h1);
  const anchorC = oklchToHex(highL, oklchChroma * 0.82, h2);
  const anchorD = oklchToHex(clamp(peakL - 0.06, 0.6, 0.92), oklchChroma * (0.62 - icyFactor * 0.18), h3);
  const anchorE = oklchToHex(peakL, oklchChroma * (0.42 - icyFactor * 0.18), h4);

  const grad7 = buildOklchGradient([anchorA, anchorB, anchorC, anchorD, anchorE], 7);
  const biomeRamp: [string, string, string, string, string, string, string] = [
    grad7[0], grad7[1], grad7[2], grad7[3], grad7[4], grad7[5], grad7[6],
  ];

  const emissiveHue = volcanism > 0.35 ? wrapHue(rng.chance(0.75) ? rng.range(16, 48) : h2) : h2;
  const emissiveColor = oklchToHex(0.74, 0.26, emissiveHue);
  const oceanTint = oklchToHex(0.64, clamp(oklchChroma * 1.15, 0.08, 0.24), wrapHue(h0 + rng.range(10, 36)));

  // Regional & crater high-grade contrast accents (OKLCH!)
  const regionalBiomeMix = clamp(
    (harmony === 'Multi-Bioma' ? rng.range(0.58, 0.98) : rng.range(0.22, 0.84)) * (isPureOcean ? 0.65 : 1.0),
    0.15,
    0.98,
  );
  const regionalTintA = oklchToHex(rng.range(0.42, 0.68), oklchChroma * 0.98, h4);
  const regionalTintB = oklchToHex(rng.range(0.52, 0.78), oklchChroma * 0.92, h5);
  const regionalTintC = oklchToHex(rng.range(0.56, 0.84), oklchChroma * 0.84, wrapHue(h3 + rng.range(28, 76)));
  const craterRimColor = oklchToHex(
    rng.range(0.64, 0.92),
    clamp(oklchChroma * rng.range(0.45, 1.15), 0.02, 0.22),
    wrapHue(h2 + rng.range(45, 195)),
  );

  // Perceptual OKLCH multi-color atmospheric spectral gradient!
  const atmoHue = wrapHue(
    atmosphereModeIndex === 4
      ? rng.range(0, 360)
      : h0 + rng.range(-38, 48) + gasMix * rng.range(-25, 25),
  );
  const atmoGradient = buildOklchGradient(
    [
      oklchToHex(0.82, rng.range(0.12, 0.24), atmoHue),
      oklchToHex(0.7, rng.range(0.14, 0.26), wrapHue(atmoHue + rng.range(28, 118) * rng.sign())),
      oklchToHex(0.6, rng.range(0.15, 0.28), wrapHue(atmoHue + rng.range(-75, 165))),
    ],
    3,
  );
  const atmosphereInnerColor = atmoGradient[0];
  const atmosphereMidColor = atmoGradient[1];
  const atmosphereOuterColor = atmoGradient[2];
  const sunsetColor = oklchToHex(0.72, 0.24, wrapHue(atmoHue + rng.range(105, 220)));

  const uiTheme = buildMaterialYouTheme(
    hasAtmosphere ? atmoHue : h1,
    hasAtmosphere ? satBoost : clamp(satBoost * 0.72, 0.25, 0.58),
  );

  // Pure Continuous Algorithmic Clouds (zero preset cloudStyle switches!)
  const hasClouds = !isGasGiant && hasAtmosphere && rng.chance(clamp(0.45 + atmosphereDensity * 0.45, 0.35, 0.94));
  const cloudCoverage = hasClouds ? rng.range(0.18, 0.92) : 0;
  const cloudScale = hasClouds ? rng.range(0.95, 6.2) : 2.6;
  const cloudStretchXZ = hasClouds ? rng.range(0.34, 1.55) : 1.0;
  const cloudStretchY = hasClouds ? rng.range(0.65, 4.4) : 1.0;
  const cloudEdgeSoftness = hasClouds ? rng.range(0.12, 0.45) : 0.24;
  const cloudSwirl = hasClouds ? rng.range(0.28, 2.15) : 0.9;
  const cloudOpacity = hasClouds ? clamp(atmosphereDensity * rng.range(0.42, 1.05), 0.26, 0.96) : 0;

  // Emergent label describing the cloud morphology without constraining generation
  const cloudStyle: 'blanket' | 'bands' | 'puffs' | 'broken' | 'wisps' = !hasClouds
    ? 'wisps'
    : cloudStretchY / Math.max(0.25, cloudStretchXZ) > 2.4
      ? 'bands'
      : cloudCoverage > 0.66
        ? 'blanket'
        : cloudScale > 3.8
          ? 'broken'
          : cloudEdgeSoftness > 0.3
            ? 'wisps'
            : 'puffs';
  const cloudStyleLabel = !hasClouds
    ? 'Tanpa Awan'
    : cloudStyle === 'blanket'
      ? 'Selimut Tebal'
      : cloudStyle === 'bands'
        ? 'Pita Panjang'
        : cloudStyle === 'puffs'
          ? 'Gumpal Besar'
          : cloudStyle === 'broken'
            ? 'Putus-putus'
            : 'Serat Tipis';

  const cloudColor = hslToHex(
    wrapHue(atmoHue + rng.range(-40, 40)),
    rng.range(0.06, 0.44),
    clamp(0.74 + (1 - volcanism) * 0.22, 0.62, 0.98),
  );
  const cloudStormColor = hslToHex(wrapHue(atmoHue + rng.range(-28, 42)), rng.range(0.18, 0.45), rng.range(0.28, 0.48));
  const hasSecondaryClouds = hasClouds && rng.chance(0.65);
  const cloudSpeed = rng.range(0.003, 0.016) * (rotationSpeed >= 0 ? 1 : -1);
  const cloudSpeed2 = cloudSpeed * rng.range(1.18, 2.05) * (rng.chance(0.32) ? -1 : 1);

  // Procedural storm vortices via Poisson-Disk blue-noise + d3-random astrophysical distributions!
  const stormBeta = randomBeta.source(() => rng.next())(1.8, 2.2);
  const stormLog = randomLogNormal.source(() => rng.next())(0, 0.28);
  const stormCount = isGasGiant
    ? rng.weighted([
        { value: 0, weight: isSimpleWorld ? 0.34 : 0.16 },
        { value: 1, weight: 0.3 },
        { value: 2, weight: 0.28 },
        { value: 3, weight: 0.16 },
        { value: 4, weight: 0.08 },
      ])
    : hasClouds && rng.chance(isSimpleWorld ? 0.22 : 0.46)
      ? rng.int(1, 2)
      : 0;
  const storms: StormSpec[] = [];
  if (stormCount > 0) {
    const pdsStorm = new PoissonDiskSampling(
      { shape: [1, 1], minDistance: 0.28, maxDistance: 0.56, tries: 16 },
      () => rng.next(),
    );
    const stormPts = pdsStorm.fill();
    for (let i = 0; i < stormCount; i++) {
      const sRng = rng.fork(`storm-${i}`);
      const pt = stormPts[i % Math.max(1, stormPts.length)];
      const th = pt ? pt[0] * Math.PI * 2 : sRng.range(0, Math.PI * 2);
      const lat = pt ? (pt[1] - 0.5) * 1.24 : sRng.range(-0.62, 0.62);
      const styleMix = isGasGiant ? clamp(stormBeta() * 0.85, 0.0, 1.0) : clamp(0.45 + stormBeta() * 0.55, 0.0, 1.0);
      const isOval = styleMix < 0.48;
      const aspect = isOval ? clamp(1.38 + stormLog() * 0.42, 1.25, 2.25) : clamp(1.0 + stormBeta() * 0.28, 1.0, 1.28);
      const armCount = isOval ? sRng.int(1, 2) : sRng.int(2, 5);
      const winding = isOval ? sRng.range(1.6, 3.2) : sRng.range(3.2, 6.6);
      const tilt = isGasGiant && isOval ? sRng.range(-0.22, 0.22) : sRng.range(-Math.PI, Math.PI);
      const colPrimary = oklchToHex(sRng.range(0.56, 0.74), sRng.range(0.14, 0.24), wrapHue(h2 + sRng.range(-48, 48)));
      const colSecondary = formatHex(clampChroma(interpolateCubehelixLong(colPrimary, biomeRamp[5])(0.55), 'oklch')) ?? biomeRamp[5];
      // Independent, realistically slow per-storm drift & internal swirl speeds!
      const stormDriftSpeed = sRng.weighted([
        { value: sRng.range(0.002, 0.009), weight: 0.42 },
        { value: sRng.range(0.011, 0.026), weight: 0.42 },
        { value: sRng.range(0.028, 0.048), weight: 0.16 },
      ]) * (sRng.chance(0.28) ? -1 : 1);
      const stormSpinSpeed = sRng.range(0.018, isGasGiant ? 0.14 : 0.095);
      storms.push({
        center: [Math.cos(lat) * Math.cos(th), Math.sin(lat), Math.cos(lat) * Math.sin(th)],
        size: isGasGiant ? clamp(0.14 + stormLog() * 0.14, 0.13, 0.34) : clamp(0.15 + stormLog() * 0.12, 0.14, 0.31),
        intensity: clamp(0.45 + stormBeta() * 0.48, 0.42, 0.94),
        spinDir: sRng.sign(),
        driftSpeed: stormDriftSpeed,
        spinSpeed: stormSpinSpeed,
        styleMix,
        aspect,
        armCount,
        winding,
        tilt,
        color: colPrimary,
        colorB: colSecondary,
      });
    }
  }

  // Synthesize 6 tectonic plates via Poisson-Disk points + Delaunay neighbor convergence!
  const pdsPlates = new PoissonDiskSampling(
    { shape: [1, 1], minDistance: 0.24, maxDistance: 0.48, tries: 18 },
    () => rng.next(),
  );
  const rawPlatePts = pdsPlates.fill();
  while (rawPlatePts.length < 6) {
    rawPlatePts.push([rng.next(), rng.next()]);
  }
  const platePts2D = rawPlatePts.slice(0, 6);
  const del = Delaunator.from(platePts2D);
  const plateCenters3D: [number, number, number][] = platePts2D.map(([u, v]) => {
    const th = u * Math.PI * 2;
    const ph = Math.acos(clamp(v * 2 - 1, -0.94, 0.94));
    return [Math.sin(ph) * Math.cos(th), Math.cos(ph), Math.sin(ph) * Math.sin(th)];
  });
  const plateNeighborBias: [number, number, number][] = plateCenters3D.map(() => [0, 0, 0]);
  for (let e = 0; e < del.triangles.length; e += 3) {
    const a = del.triangles[e];
    const b = del.triangles[e + 1];
    const c = del.triangles[e + 2];
    const pairs: [number, number][] = [[a, b], [b, c], [c, a]];
    for (const [p0, p1] of pairs) {
      const ca = plateCenters3D[p0];
      const cb = plateCenters3D[p1];
      const sign = rng.chance(0.55) ? 1 : -1; // convergent mountain vs divergent rift!
      plateNeighborBias[p0][0] += (cb[0] - ca[0]) * sign;
      plateNeighborBias[p0][1] += (cb[1] - ca[1]) * sign;
      plateNeighborBias[p0][2] += (cb[2] - ca[2]) * sign;
    }
  }
  const tectonicPlates = plateCenters3D.map((center, idx) => {
    const b = plateNeighborBias[idx];
    const len = Math.hypot(b[0], b[1], b[2]) || 1;
    return {
      center,
      drift: [b[0] / len, b[1] / len, b[2] / len] as [number, number, number],
    };
  });

  // Storm Lightning (optional — inside dense storms/gas bands, restrained on simple worlds!)
  const hasLightning =
    (hasClouds || isGasGiant) &&
    atmosphereDensity > 0.5 &&
    rng.chance(isSimpleWorld ? (stormCount > 0 ? 0.24 : 0.08) : stormCount > 0 ? 0.46 : 0.18);
  const lightningHue = rng.chance(0.65) ? rng.range(190, 265) : rng.range(28, 52);
  const lightningColor = hslToHex(lightningHue, 0.92, 0.76);
  const lightningIntensity = hasLightning ? rng.range(0.45, 0.95) : 0;

  // Fully unconstrained algorithmic Auroras — rarer on calm/simple worlds for natural cosmic balance
  let aurora: AuroraGenome | null = null;
  if (
    hasAtmosphere &&
    atmosphereDensity > 0.38 &&
    rng.chance(isSimpleWorld ? 0.16 : atmosphereModeIndex === 4 ? 0.58 : 0.32)
  ) {
    const shape = rng.pick<AuroraShape>(['ribbon', 'spiral', 'arcs', 'tilted']);
    const shapeLabel =
      shape === 'ribbon'
        ? 'Pita Bebas'
        : shape === 'spiral'
          ? 'Spiral Plasma'
          : shape === 'arcs'
            ? 'Busur Pecah'
            : 'Selubung Miring';

    // Pure 360° hue freedom with 3 distinct vivid harmonizing/contrasting colors
    const aHue = rng.range(0, 360);
    const shiftB = rng.range(36, 128) * rng.sign();
    const shiftC = rng.range(95, 215) * (rng.chance(0.5) ? 1 : -1);

    // Choose arbitrary 3D orientation & zone (poles, mid-latitude, equator, or global diagonal!)
    const posZone = rng.weighted<'polar' | 'mid' | 'equator' | 'diagonal'>([
      { value: 'polar', weight: 0.24 },
      { value: 'mid', weight: 0.26 },
      { value: 'equator', weight: 0.22 },
      { value: 'diagonal', weight: 0.28 },
    ]);
    const positionLabel =
      posZone === 'polar'
        ? 'Kutub'
        : posZone === 'mid'
          ? 'Lintang Tengah'
          : posZone === 'equator'
            ? 'Ekuator'
            : 'Diagonal Global';

    let latitudeOffset = rng.range(-0.18, 0.22);
    let tiltX = rng.range(-0.28, 0.28);
    let tiltY = rng.range(-Math.PI, Math.PI);
    let tiltZ = rng.range(-0.28, 0.28);

    if (posZone === 'mid') {
      latitudeOffset = rng.range(0.32, 0.68) * rng.sign();
      tiltX = rng.range(-0.65, 0.65);
      tiltZ = rng.range(-0.65, 0.65);
    } else if (posZone === 'equator') {
      latitudeOffset = rng.range(-0.98, -0.78); // maps near 0° latitude!
      tiltX = rng.range(-0.42, 0.42);
      tiltZ = rng.range(-0.42, 0.42);
    } else if (posZone === 'diagonal') {
      latitudeOffset = rng.range(-0.92, 0.16);
      tiltX = rng.range(-Math.PI, Math.PI);
      tiltZ = rng.range(-Math.PI, Math.PI);
    }

    const northRoll = rng.next();
    const hasNorth = posZone === 'equator' ? true : northRoll > 0.2;
    const hasSouth = posZone === 'equator' ? rng.chance(0.45) : northRoll < 0.8;
    const arcSpan =
      shape === 'ribbon'
        ? rng.range(Math.PI * 0.58, Math.PI * 1.85)
        : shape === 'spiral'
          ? rng.range(Math.PI * 1.25, Math.PI * 2.35)
          : rng.range(Math.PI * 0.9, Math.PI * 2.0);
    const heightScale = rng.range(0.14, 0.42);

    aurora = {
      shape,
      shapeLabel,
      positionLabel,
      tiltX,
      tiltY,
      tiltZ,
      hasNorth,
      hasSouth,
      hasSecondaryRibbon: rng.chance(0.44),
      secTiltX: rng.range(-Math.PI, Math.PI),
      secTiltY: rng.range(-Math.PI, Math.PI),
      secTiltZ: rng.range(-Math.PI, Math.PI),
      latitudeOffset,
      arcSpan,
      heightScale,
      waveAmp: rng.range(0.08, 0.28),
      colorA: hslToHex(aHue, rng.range(0.76, 0.98), rng.range(0.56, 0.72)),
      colorB: hslToHex(wrapHue(aHue + shiftB), rng.range(0.74, 0.96), rng.range(0.52, 0.68)),
      colorC: hslToHex(wrapHue(aHue + shiftC), rng.range(0.7, 0.95), rng.range(0.58, 0.76)),
      intensity: rng.range(0.55, 1.05),
      speed: rng.range(0.55, 1.55),
      waveFreq: rng.range(2.2, 8.8),
      seed: rng.range(0.0, 99.0),
    };
  }

  // Surface Complexity Spectrum: strong Mars/Earth-style serene cratered worlds (~44%) OR rugged tectonic worlds!
  const surfaceComplexity = isGasGiant
    ? rng.range(0.32, 0.88)
    : rng.weighted([
        { value: rng.range(0.08, 0.28), weight: isSimpleWorld ? 0.62 : 0.26 }, // simple serene plains + crisp scattered craters!
        { value: rng.range(0.34, 0.68), weight: isSimpleWorld ? 0.28 : 0.44 }, // balanced continents, lowlands & craters
        { value: rng.range(0.72, 1.0), weight: isSimpleWorld ? 0.1 : 0.3 },    // intricate mountain chains, strata & rifts
      ]);
  const tectonicScale = rng.range(0.55, 1.85);
  // Continuous algorithmic landmass architecture (Pangaea supercontinent <-> twin/multi continents <-> inland seas <-> archipelagos!)
  const continentMode = rng.weighted([
    { value: 'super', weight: 0.24 },     // 1-2 giant sweeping Pangaea-like landmasses
    { value: 'earth', weight: 0.44 },     // 2-5 distinct broad Earth-like continents & wide oceans
    { value: 'belt', weight: 0.14 },      // elongated tectonic landmasses with deep rifts & inland seas
    { value: 'islands', weight: 0.18 },   // scattered volcanic island chains & archipelagos
  ]);
  const continentScale =
    continentMode === 'super'
      ? rng.range(0.42, 0.72)
      : continentMode === 'earth'
        ? rng.range(0.76, 1.28)
        : continentMode === 'belt'
          ? rng.range(1.05, 1.52)
          : rng.range(1.75, 2.55);
  const continentWeight =
    isGasGiant
      ? 0
      : continentMode === 'super'
        ? rng.range(0.74, 0.96)
        : continentMode === 'earth'
          ? rng.range(0.58, 0.86)
          : continentMode === 'belt'
            ? rng.range(0.48, 0.76)
            : rng.range(0.18, 0.44);
  const continentBias =
    continentMode === 'super'
      ? rng.range(-0.08, 0.16)
      : continentMode === 'earth'
        ? rng.range(-0.1, 0.1)
        : continentMode === 'belt'
          ? rng.range(-0.06, 0.14)
          : rng.range(-0.18, 0.04);
  const continentSharpness = rng.range(0.28, 0.92);
  const continentParams: [number, number, number, number] = [
    continentScale,
    continentWeight,
    continentBias,
    continentSharpness,
  ];
  const isMinimalistWorld = !isGasGiant && surfaceComplexity < 0.32;

  // Continuous height-based terrain, dunes, fractures & crater params
  const noiseScale = isMinimalistWorld ? rng.range(0.85, 1.75) : rng.range(1.45, 3.85);
  const warpStrength = isMinimalistWorld ? rng.range(0.12, 0.55) : rng.range(0.42, 2.15);
  const ridgeWeight = isMinimalistWorld ? rng.range(0.02, 0.24) : rng.range(0.14, 0.96);
  const strataStrength = isGasGiant ? rng.range(0.0, 0.35) : isMinimalistWorld ? rng.range(0.0, 0.18) : rng.range(0.1, 0.98);
  const duneStrength = !isMinimalistWorld && rng.chance(0.48) ? rng.range(0.2, 0.95) : rng.chance(0.25) ? rng.range(0.08, 0.32) : 0.0;
  const fractureStrength = !isMinimalistWorld && rng.chance(0.45) ? rng.range(0.25, 1.0) : 0.0;
  const craterDensity = isGasGiant
    ? 0
    : isMinimalistWorld
      ? rng.range(0.18, 0.72)
      : rng.range(0.0, 1.0);
  const craterDepth = craterDensity > 0.05 ? rng.range(0.24, 0.98) : 0;
  const craterStyleMix = rng.range(0.0, 1.0); // bowl vs complex terraced + central rebound peak + rays
  const bandFrequency = isGasGiant ? rng.range(4.5, 16.5) : rng.range(1.2, 5.2);
  const bandTurbulence = isGasGiant ? rng.range(0.35, 1.6) : rng.range(0.1, 0.65);
  const polarCapLat = clamp(1.15 - icyFactor * 0.95 + rng.range(-0.15, 0.15), 0.18, 1.25);

  // Live Jupiter-style moving planet surface — MUCH calmer & gentler so textures never appear stretched/pulled!
  const surfaceMotionFactor = isGasGiant
    ? rng.range(0.38, 0.72)
    : gasMix > 0.16
      ? rng.range(0.18, 0.42)
      : isPureOcean
        ? rng.range(0.08, 0.22)
        : (volcanism > 0.6 || (hasClouds && stormCount > 0)) && rng.chance(0.28)
          ? rng.range(0.06, 0.2)
          : 0.0;
  const surfaceFlowSpeed = surfaceMotionFactor > 0
    ? rng.range(0.004, isGasGiant ? 0.022 : 0.014) * (rotationSpeed >= 0 ? 1 : -1)
    : 0.0;

  // Algorithmic host star distance + variable star dimness (or starless Rogue Planet!)
  const starDistanceAU = isRoguePlanet
    ? 0
    : Number(
        rng.weighted([
          { value: rng.range(0.35, 0.85), weight: 0.28 }, // close blazing star
          { value: rng.range(0.9, 1.9), weight: 0.44 },   // temperate distance
          { value: rng.range(2.2, 6.5), weight: 0.28 },   // far dim distant star!
        ]).toFixed(2),
      );
  const starDimFactor = isRoguePlanet
    ? 0
    : rng.weighted([
        { value: rng.range(0.58, 0.78), weight: 0.24 }, // dim red/far moody star
        { value: rng.range(0.84, 1.08), weight: 0.5 },  // balanced bright star
        { value: rng.range(1.14, 1.38), weight: 0.26 }, // blazing luminous star
      ]);
  const distanceLabel = isRoguePlanet
    ? 'Ruang Antarbintang'
    : starDistanceAU < 0.88
      ? 'Dekat'
      : starDistanceAU > 2.15
        ? 'Jauh'
        : 'Sedang';
  const distLightScale = isRoguePlanet
    ? 0.38
    : clamp((1.22 / Math.pow(Math.max(0.2, starDistanceAU), 0.22)) * starDimFactor, 0.62, 1.52);
  const sunDiscSize = isRoguePlanet
    ? 180
    : clamp(240 / Math.pow(Math.max(0.2, starDistanceAU), 0.62), 95, 520);

  const starKelvin = isRoguePlanet
    ? 0
    : rng.weighted([
        { value: rng.range(3100, 4400), weight: 0.2 },
        { value: rng.range(4800, 6800), weight: 0.5 },
        { value: rng.range(7200, 12200), weight: 0.3 },
      ]);
  const azimuth = rng.range(-Math.PI * 0.84, Math.PI * 0.84);
  const elevation = rng.range(-0.3, 0.58);
  const lx = Math.cos(elevation) * Math.cos(azimuth);
  const ly = Math.sin(elevation);
  const lz = Math.cos(elevation) * Math.sin(azimuth);

  // Realistic cosmic probability: Galactic Core is genuinely RARE (~2.5%)!
  const isGalacticCore = rng.chance(0.025);
  const sfMode = isGalacticCore
    ? 'dense'
    : rng.weighted<'sparse' | 'mixed' | 'dense'>([
        { value: 'sparse', weight: 0.32 },
        { value: 'mixed', weight: 0.48 },
        { value: 'dense', weight: 0.2 },
      ]);
  const starCount = isGalacticCore
    ? rng.int(3400, 4600)
    : sfMode === 'sparse'
      ? rng.int(480, 1050)
      : sfMode === 'mixed'
        ? rng.int(1400, 2400)
        : rng.int(2500, 3400);
  const bandStrength = isGalacticCore ? rng.range(0.72, 0.98) : rng.range(0.22, 0.85);
  const bandTilt: [number, number, number] = [
    rng.range(-0.95, 0.95),
    rng.range(0, Math.PI * 2),
    rng.range(-0.95, 0.95),
  ];
  const dustStrength = rng.range(0.32, 0.88);
  const voidStrength = isGalacticCore ? rng.range(0.04, 0.18) : rng.range(0.14, 0.78);
  const coreHue = wrapHue(rng.chance(0.72) ? rng.range(26, 54) : rng.range(195, 285));
  const starfield: StarfieldGenome = {
    count: starCount,
    densityLabel: isGalacticCore ? 'Pusat Galaksi (~2.5%)' : sfMode === 'sparse' ? 'Sepi' : sfMode === 'dense' ? 'Rame' : 'Sedang',
    isGalacticCore,
    coreDir: randomUnitVec(rng),
    coreColor: hslToHex(coreHue, rng.range(0.48, 0.82), rng.range(0.38, 0.6)),
    coreIntensity: isGalacticCore ? rng.range(0.78, 1.28) : rng.range(0.0, 0.3),
    clusterCount: isGalacticCore ? rng.int(4, 9) : rng.int(0, 5),
    bandStrength,
    bandTilt,
    dustStrength,
    voidStrength,
    distributionLabel: isGalacticCore
      ? 'Pusat Galaksi Padat'
      : bandStrength > 0.6
        ? 'Pita Galaksi'
        : voidStrength > 0.52
          ? 'Bergugus Tak Rata'
          : 'Tersebar',
  };

  // Rogue planets wander in interstellar space lit softly by cosmic starlight & nebulae;
  // Normal planets are usually single-star (~80%) for astronomical realism!
  const starColor = isRoguePlanet
    ? isGalacticCore
      ? starfield.coreColor
      : hslToHex(wrapHue(h0 + 185), 0.42, 0.72)
    : kelvinToHex(starKelvin);

  const companionCount = isRoguePlanet
    ? 0
    : isGalacticCore
      ? rng.weighted([
          { value: 0, weight: 0.48 },
          { value: 1, weight: 0.34 },
          { value: 2, weight: 0.14 },
          { value: 3, weight: 0.04 },
        ])
      : rng.weighted([
          { value: 0, weight: 0.8 },
          { value: 1, weight: 0.15 },
          { value: 2, weight: 0.04 },
          { value: 3, weight: 0.01 },
        ]);
  const companionStars: CompanionStarSpec[] = [];
  for (let i = 0; i < companionCount; i++) {
    const cRng = rng.fork(`comp-star-${i}`);
    const cDistAU = Number(
      cRng.weighted([
        { value: cRng.range(0.45, 1.2), weight: 0.34 },
        { value: cRng.range(1.3, 3.0), weight: 0.42 },
        { value: cRng.range(3.2, 7.8), weight: 0.24 },
      ]).toFixed(2),
    );
    const cKelvin = cRng.weighted([
      { value: cRng.range(2700, 4100), weight: 0.28 },
      { value: cRng.range(4600, 6800), weight: 0.34 },
      { value: cRng.range(7600, 13800), weight: 0.38 },
    ]);
    let cDir = randomUnitVec(cRng);
    let tries = 0;
    while (tries < 6 && cDir[0] * lx + cDir[1] * ly + cDir[2] * lz > 0.86) {
      cDir = randomUnitVec(cRng);
      tries++;
    }
    const cIntensity = clamp((0.72 / Math.pow(cDistAU, 0.35)) * cRng.range(0.65, 1.2), 0.26, 0.96);
    const cDiscSize = clamp(290 / Math.pow(cDistAU, 0.56), 110, 680);
    companionStars.push({
      id: `star-${i + 2}`,
      dir: cDir,
      starKelvin: Math.round(cKelvin),
      color: kelvinToHex(cKelvin),
      discSize: cDiscSize,
      angularScale: clamp(19 / Math.pow(cDistAU, 0.42), 5.5, 28),
      intensity: cIntensity,
      distanceAU: cDistAU,
      distanceLabel: cDistAU < 1.3 ? 'Dekat' : cDistAU > 3.1 ? 'Jauh' : 'Sedang',
    });
  }
  const totalStars = isRoguePlanet ? 0 : 1 + companionStars.length;
  const systemTypeLabel = isRoguePlanet
    ? 'Planet Pengembara'
    : totalStars === 1
      ? 'Bintang Tunggal'
      : totalStars === 2
        ? 'Bintang Biner (2)'
        : totalStars === 3
          ? 'Sistem Tiga Bintang'
          : `Multi-Bintang (${totalStars})`;

  // Real astrophysical orbital regime & Goldilocks habitable zone
  const isTidallyLocked =
    !isRoguePlanet &&
    ((starDistanceAU < 0.72 && rng.chance(0.58)) ||
      (starKelvin < 4100 && starDistanceAU < 1.15 && rng.chance(0.52)));
  if (isTidallyLocked) {
    rotationSpeed = 0;
  }

  const orbitalRegime: OrbitalRegime = isRoguePlanet
    ? 'rogue'
    : isTidallyLocked
      ? 'tidally-locked'
      : companionStars.length >= 1
        ? 'circumbinary'
        : rotationSpeed < 0 || axialTilt > 1.15
          ? 'retrograde'
          : 'standard';

  const orbitalRegimeLabel =
    orbitalRegime === 'rogue'
      ? 'Pengembara Bebas'
      : orbitalRegime === 'tidally-locked'
        ? 'Terkunci Pasang Surut'
        : orbitalRegime === 'circumbinary'
          ? 'Orbit Sirkumbiner'
          : orbitalRegime === 'retrograde'
            ? axialTilt > 1.15
              ? 'Kemiringan Ekstrem'
              : 'Rotasi Retrograd'
            : 'Orbit Kepler Normal';

  const stellarFlux = isRoguePlanet
    ? 0
    : (Math.pow(starKelvin / 5778, 2.4) * starDimFactor) /
      Math.max(0.12, Math.pow((starDistanceAU * KM_PER_AU) / KM_PER_AU, 2));
  const greenhouseBoost = hasAtmosphere ? atmosphereDensity * 0.48 : 0;
  const effectiveFlux = stellarFlux * (1 + greenhouseBoost);
  const habitableZoneLabel = isRoguePlanet
    ? 'Ruang Antarbintang'
    : effectiveFlux > 1.75
      ? 'Terlalu Panas (Dalam)'
      : effectiveFlux >= 0.48
        ? 'Zona Layak Huni'
        : 'Zona Beku (Luar)';

  // Realistic Astronomical Nebula Distribution:
  // - Inside a Nebula Core is VERY rare (~2.5%)
  // - Most systems (~60%) sit in crisp clear deep black starlit space with zero nebulae
  // - ~37.5% show faint distant nebulae far on the horizon
  const isNebulaCore = rng.chance(0.025);
  const hasDistantNebula = !isNebulaCore && rng.chance(0.38);
  const nebulaCount = isNebulaCore
    ? rng.int(2, 3)
    : hasDistantNebula
      ? rng.weighted([
          { value: 1, weight: 0.68 },
          { value: 2, weight: 0.26 },
          { value: 3, weight: 0.06 },
        ])
      : 0;
  const nebBase = wrapHue(h0 + rng.range(80, 240));
  const nebulae: NebulaCloudSpec[] = [];
  for (let i = 0; i < nebulaCount; i++) {
    const nRng = rng.fork(`neb-${i}`);
    const nHue = wrapHue(nRng.chance(0.42) ? nebBase + nRng.range(-85, 95) : nRng.range(0, 360));
    const shape = nRng.pick<NebulaShape>(['filament', 'ring', 'bipolar', 'diffuse', 'vortex', 'pillar', 'shockwave']);
    const isClose = isNebulaCore && (i === 0 || nRng.chance(0.5));
    const hueB = wrapHue(nHue + nRng.range(48, 138) * nRng.sign());
    const hueC = wrapHue(nHue + nRng.range(135, 230) * (nRng.chance(0.5) ? 1 : -1));
    nebulae.push({
      dir: randomUnitVec(nRng),
      shape,
      // Higher `size` exponent in pow(dt, size) -> tighter, genuinely distant cloud patch!
      size: isClose ? nRng.range(1.25, 2.55) : nRng.range(4.2, 9.2),
      stretch: nRng.range(0.6, 2.9),
      twist: nRng.range(0.65, 3.85) * nRng.sign(),
      brightness: isNebulaCore
        ? isClose
          ? nRng.range(0.56, 0.92)
          : nRng.range(0.28, 0.5)
        : nRng.range(0.16, 0.42),
      isClose,
      proximityLabel: isNebulaCore ? 'Pusat Nebula' : nRng.chance(0.25) ? 'Sedang' : 'Jauh',
      colorA: oklchToHex(isClose ? 0.56 : 0.42, nRng.range(0.13, 0.22), nHue),
      colorB: oklchToHex(isClose ? 0.5 : 0.37, nRng.range(0.13, 0.22), hueB),
      colorC: oklchToHex(isClose ? 0.46 : 0.34, nRng.range(0.11, 0.2), hueC),
    });
  }

  // Deep-Sky Cosmic Population with realistic astronomical rarity:
  // Nearby galaxies, black holes, pulsars & supernova remnants are GENUINELY rare!
  const distantCount = rng.weighted([
    { value: 0, weight: 0.34 },
    { value: 1, weight: 0.34 },
    { value: 2, weight: 0.2 },
    { value: 3, weight: 0.09 },
    { value: 4, weight: 0.03 },
  ]);
  const distantBodies: DistantBodySpec[] = [];
  for (let i = 0; i < distantCount; i++) {
    const dRng = rng.fork(`dist-${i}`);
    const objRoll = dRng.next();
    const isPlanet = objRoll < 0.1;
    const isBlackHole = !isPlanet && objRoll < 0.122; // ~2.2% chance per body (very rare!)
    const isExoticSky = !isPlanet && !isBlackHole && objRoll < 0.165; // ~4.3% exotic remnants/pulsars

    const proximityRoll = dRng.next();
    const isClose = !isPlanet && proximityRoll < (isBlackHole ? 0.18 : 0.065); // nearby galaxy/object is rare!
    const isMedium = !isPlanet && !isClose && proximityRoll < 0.32;

    // Continuous morphological genes
    const ellipticalMix = isPlanet || isBlackHole || isExoticSky ? 0 : dRng.chance(0.2) ? dRng.range(0.55, 1.0) : dRng.range(0.0, 0.22);
    const armCount = isPlanet || isBlackHole || isExoticSky ? 0 : ellipticalMix > 0.74 ? 0 : dRng.int(1, 7);
    const barStrength = isPlanet || isBlackHole || isExoticSky || armCount === 0 ? 0 : dRng.chance(0.38) ? dRng.range(0.25, 1.0) : 0;
    const ringWeight = isPlanet || isBlackHole || isExoticSky ? 0 : dRng.chance(0.34) ? dRng.range(0.28, 1.0) : 0;
    const chaosWeight = isPlanet || isBlackHole || isExoticSky ? 0 : dRng.chance(0.52) ? dRng.range(0.32, 1.0) : dRng.range(0.0, 0.28);
    const warpAmount = dRng.range(0.55, 2.95);
    const armSharpness = dRng.range(1.15, 3.8);
    const armBreakage = dRng.range(0.32, 0.96);
    const lobeAsymmetry = dRng.range(0.15, 0.88);
    const clumpiness = dRng.range(0.24, 1.0);

    const isInteractingPair = !isPlanet && !isBlackHole && !isExoticSky && dRng.chance(isClose ? 0.28 : 0.08);
    const hasCompanion = isInteractingPair || (isBlackHole && dRng.chance(0.35));
    const companionOffset: [number, number] = hasCompanion
      ? [dRng.range(0.28, 0.52) * dRng.sign(), dRng.range(-0.34, 0.34)]
      : [0, 0];
    const companionScale = hasCompanion ? dRng.range(0.4, 0.82) : 0;
    const bridgeStrength = isInteractingPair ? dRng.range(0.55, 1.0) : isBlackHole && hasCompanion ? dRng.range(0.65, 1.0) : 0;

    const coreOffset: [number, number] =
      chaosWeight > 0.45 || isInteractingPair
        ? [dRng.range(-0.18, 0.12), dRng.range(-0.14, 0.14)]
        : [0, 0];

    let kind: DistantBodyKind = 'galaxy';
    let galaxyLabel = '';
    if (isPlanet) {
      kind = 'planet';
      galaxyLabel = 'Planet Jauh';
    } else if (isBlackHole) {
      const bhKind = dRng.weighted<'blackhole-lensed' | 'blackhole-quasar' | 'blackhole-feeding' | 'blackhole-lens'>([
        { value: 'blackhole-lensed', weight: 0.34 },
        { value: 'blackhole-quasar', weight: 0.28 },
        { value: 'blackhole-feeding', weight: 0.22 },
        { value: 'blackhole-lens', weight: 0.16 },
      ]);
      kind = bhKind;
      galaxyLabel =
        bhKind === 'blackhole-lensed'
          ? 'Lubang Hitam Lensa Relativistik'
          : bhKind === 'blackhole-quasar'
            ? 'Quasar Jet Relativistik'
            : bhKind === 'blackhole-feeding'
              ? 'Lubang Hitam Akresi Bintang'
              : 'Singularitas Lensa Gravitasi';
    } else if (isExoticSky) {
      const exKind = dRng.weighted<'pulsar' | 'planetary-nebula' | 'supernova-remnant' | 'globular-cluster'>([
        { value: 'pulsar', weight: 0.28 },
        { value: 'planetary-nebula', weight: 0.28 },
        { value: 'supernova-remnant', weight: 0.24 },
        { value: 'globular-cluster', weight: 0.2 },
      ]);
      kind = exKind;
      galaxyLabel =
        exKind === 'pulsar'
          ? 'Pulsar / Magnetar'
          : exKind === 'planetary-nebula'
            ? 'Nebula Planetari'
            : exKind === 'supernova-remnant'
              ? 'Sisa Supernova'
              : 'Gugus Bola Bintang';
    } else if (isInteractingPair) {
      kind = 'interacting-pair';
      galaxyLabel = 'Pasangan Galaksi Bertumbukan';
    } else if (ellipticalMix > 0.72 && ringWeight < 0.3 && chaosWeight < 0.35) {
      kind = 'elliptical';
      galaxyLabel = 'Galaksi Eliptis Raksasa';
    } else if (chaosWeight > 0.68) {
      kind = 'abstract-galaxy';
      galaxyLabel = 'Galaksi Ireguler / Starburst';
    } else if (ringWeight > 0.6) {
      kind = 'ring-galaxy';
      galaxyLabel = 'Galaksi Cincin Pecah';
    } else if (barStrength > 0.4) {
      kind = 'barred-galaxy';
      galaxyLabel = `Spiral Berpalang (${armCount} lengan)`;
    } else {
      kind = 'galaxy';
      galaxyLabel = `Spiral Flokulen (${armCount} lengan)`;
    }

    const dHueA = isBlackHole
      ? dRng.weighted([{ value: dRng.range(24, 52), weight: 0.55 }, { value: dRng.range(190, 260), weight: 0.3 }, { value: dRng.range(310, 355), weight: 0.15 }])
      : kind === 'pulsar'
        ? dRng.range(185, 255)
        : dRng.range(0, 360);
    const dHueB = wrapHue(dHueA + (isBlackHole ? dRng.range(12, 48) * dRng.sign() : dRng.range(35, 195) * dRng.sign()));
    const dHueC = wrapHue(dHueB + (isBlackHole ? dRng.range(140, 210) : dRng.range(45, 165) * dRng.sign()));
    const dHueD = wrapHue(dHueA + dRng.range(90, 250));

    distantBodies.push({
      dir: randomUnitVec(dRng),
      distance: isClose ? dRng.range(76, 118) : isMedium ? dRng.range(122, 164) : dRng.range(166, 206),
      radius: isPlanet
        ? dRng.range(1.6, 4.4)
        : isBlackHole
          ? isClose
            ? dRng.range(15.0, 27.0)
            : isMedium
              ? dRng.range(9.0, 15.5)
              : dRng.range(5.5, 9.5)
          : isExoticSky
            ? isClose
              ? dRng.range(18.0, 34.0)
              : isMedium
                ? dRng.range(10.0, 18.0)
                : dRng.range(5.6, 10.5)
            : isClose
              ? dRng.range(28.0, 56.0)
              : isMedium
                ? dRng.range(14.0, 26.0)
                : dRng.range(6.0, 12.5),
      colorA: oklchToHex(isPlanet ? 0.58 : isBlackHole || kind === 'pulsar' ? 0.93 : 0.86, isBlackHole ? 0.16 : 0.15, dHueA),
      colorB: oklchToHex(isPlanet ? 0.38 : isBlackHole ? 0.74 : 0.68, isBlackHole ? 0.24 : 0.22, dHueB),
      colorC: oklchToHex(0.76, 0.24, dHueC),
      colorD: oklchToHex(0.64, 0.2, dHueD),
      hasGlow: !isPlanet || dRng.chance(0.55),
      isBlackHole,
      kind,
      galaxyLabel,
      armCount,
      winding: dRng.range(1.8, 6.4) * dRng.sign(),
      bulgeSize: dRng.range(0.1, 0.26),
      barStrength,
      ellipticalMix,
      ringWeight,
      ringRadius: dRng.range(0.36, 0.74),
      chaosWeight,
      warpAmount,
      armSharpness,
      armBreakage,
      lobeAsymmetry,
      clumpiness,
      coreOffset,
      hasCompanion,
      companionOffset,
      companionScale,
      bridgeStrength,
      jetAngle: dRng.range(-Math.PI, Math.PI),
      jetPower: kind === 'blackhole-quasar' || kind === 'pulsar' ? dRng.range(0.8, 1.4) : dRng.range(0.0, 0.35),
      lensStrength: isBlackHole ? dRng.range(1.0, 1.85) : 0,
      spinSpeed: isBlackHole
        ? dRng.range(0.065, 0.19) * dRng.sign()
        : kind === 'pulsar'
          ? dRng.range(0.65, 1.45) * dRng.sign()
          : dRng.range(0.0014, 0.0068) * dRng.sign(),
      dustStrength: dRng.range(0.32, 0.9),
      tiltX: dRng.range(-1.32, 1.32),
      tiltY: dRng.range(-Math.PI, Math.PI),
      tiltZ: dRng.range(-Math.PI, Math.PI),
      brightness: isClose ? dRng.range(0.72, 1.1) : dRng.range(0.46, 0.88),
      isClose,
      proximityLabel: isClose ? 'Dekat' : isMedium ? 'Sedang' : 'Jauh',
      seed: dRng.range(0, 999),
    });
  }

  const cosmicDustCount = isGalacticCore || isNebulaCore ? rng.int(220, 340) : rng.int(110, 240);
  const cosmicDustColor = oklchToHex(0.78, 0.16, wrapHue(nebBase + rng.range(-30, 45)));
  const vignetteStrength = rng.range(0.22, 0.44);

  const lighting: LightGenome = {
    azimuth,
    elevation,
    direction: [lx, ly, lz],
    starKelvin: Math.round(starKelvin),
    starDistanceAU,
    starDimFactor,
    distanceLabel,
    starColor,
    sunDiscSize,
    intensity: isRoguePlanet ? (isGalacticCore ? 0.78 : isNebulaCore ? 0.72 : 0.54) : rng.range(2.15, 2.85) * distLightScale,
    systemTypeLabel,
    companionStars,
    fillColor: hslToHex(wrapHue(h0 + 160), 0.35, isRoguePlanet ? 0.44 : 0.38),
    ambientColor: oklchToHex(
      isRoguePlanet ? 0.32 : isNebulaCore ? 0.28 : isGasGiant ? 0.22 : 0.18,
      isNebulaCore ? 0.14 : 0.08,
      nebBase,
    ),
    rimColor: hasAtmosphere ? atmosphereInnerColor : hslToHex(h1, 0.18, 0.42),
    nebulae,
    isNebulaCore,
    nebulaBaseA: oklchToHex(isNebulaCore ? 0.22 : 0.14, isNebulaCore ? 0.12 : 0.08, nebBase),
    nebulaBaseB: oklchToHex(isNebulaCore ? 0.19 : 0.12, isNebulaCore ? 0.12 : 0.07, wrapHue(nebBase + rng.range(50, 125))),
    vignetteStrength,
    cosmicDustCount,
    cosmicDustColor,
    distantBodies,
    starfield,
  };

  const surfaceLabel = (() => {
    if (isGasGiant) {
      if (tempK > 700) return 'Raksasa Gas Dinamis (Panas)';
      if (icyFactor > 0.45) return 'Raksasa Es Berbadai';
      return 'Raksasa Gas Berarus';
    }
    if (gasMix > 0.16) return 'Hibrida Gas-Batuan';
    if (isMinimalistWorld) return craterDensity > 0.25 ? 'Dataran Sederhana Berkawah' : 'Daratan Halus Sederhana';
    if (volcanism > 0.62) return oceanLevel > 0.45 ? 'Samudra Magma & Air' : 'Dunia Vulkanik';
    if (isPureOcean) return 'Samudra Global';
    if (icyFactor > 0.64) return 'Kriogenik Berpola';
    if (duneStrength > 0.5 && oceanLevel < 0.2) return 'Gurun Bukit Pasir';
    if (fractureStrength > 0.6) return 'Tektonik Retak';
    if (strataStrength > 0.65) return 'Kontinen & Pegunungan';
    return 'Bioma Campuran';
  })();

  // Emergent classification derived from continuous algorithmic properties
  const classification = isRoguePlanet ? `${surfaceLabel} Pengembara` : surfaceLabel;

  // Rings (realistic probability: rarer on rocky/simple worlds, variable from ultra-thin Neptune arcs to vast Saturnian halos!)
  const hasRings = rng.chance(isGasGiant ? 0.48 : isSimpleWorld ? 0.06 : 0.19);
  let rings: RingGenome | null = null;
  if (hasRings) {
    const profile = rng.weighted<RingProfile>([
      { value: 'Ark Tipis Neptunus', weight: 0.24 },
      { value: 'Pita Tipis', weight: 0.22 },
      { value: 'Berlapis Klasik', weight: 0.24 },
      { value: 'Cincin Ganda', weight: 0.16 },
      { value: 'Halo Raksasa', weight: 0.14 },
    ]);

    let innerMul = 1.3;
    let outerMul = 2.1;
    let thicknessRatio = 0.025;
    let opacity = 0.72;
    let shardCount = 140;
    let gapWidth = 0.045;
    let doubleGapPos = 0.5;
    let arcPatchiness = rng.range(0.08, 0.42);
    let ringIrregularity = rng.range(0.32, 0.92);

    switch (profile) {
      case 'Ark Tipis Neptunus':
        innerMul = rng.range(1.52, 2.25);
        outerMul = innerMul + rng.range(0.28, 0.95);
        thicknessRatio = rng.range(0.004, 0.012);
        opacity = rng.range(0.22, 0.48);
        shardCount = rng.int(24, 64);
        gapWidth = rng.range(0.05, 0.14);
        arcPatchiness = rng.range(0.55, 0.92);
        ringIrregularity = rng.range(0.75, 1.0);
        break;
      case 'Pita Tipis':
        innerMul = rng.range(1.42, 1.98);
        outerMul = innerMul + rng.range(0.12, 0.34);
        thicknessRatio = rng.range(0.006, 0.018);
        opacity = rng.range(0.42, 0.82);
        shardCount = rng.int(55, 110);
        gapWidth = rng.range(0.018, 0.042);
        arcPatchiness = rng.range(0.22, 0.65);
        break;
      case 'Berlapis Klasik':
        innerMul = rng.range(1.24, 1.52);
        outerMul = innerMul + rng.range(0.78, 1.65);
        thicknessRatio = rng.range(0.022, 0.052);
        opacity = rng.range(0.55, 0.9);
        shardCount = rng.int(120, 210);
        gapWidth = rng.range(0.032, 0.072);
        break;
      case 'Cincin Ganda':
        innerMul = rng.range(1.28, 1.48);
        outerMul = innerMul + rng.range(1.15, 2.1);
        thicknessRatio = rng.range(0.028, 0.068);
        opacity = rng.range(0.62, 0.92);
        shardCount = rng.int(140, 230);
        gapWidth = rng.range(0.08, 0.18);
        doubleGapPos = rng.range(0.32, 0.66);
        break;
      case 'Halo Raksasa':
        innerMul = rng.range(1.22, 1.42);
        outerMul = innerMul + rng.range(2.15, 3.65);
        thicknessRatio = rng.range(0.055, 0.13);
        opacity = rng.range(0.32, 0.64);
        shardCount = rng.int(170, 260);
        gapWidth = rng.range(0.04, 0.11);
        arcPatchiness = rng.range(0.18, 0.55);
        break;
    }

    // 4 independent concentric ring bands with DISTINCT position, width & opacity (never uniform!)
    const rawPos = [
      rng.range(0.06, 0.24),
      rng.range(0.28, 0.48),
      rng.range(0.52, 0.74),
      rng.range(0.76, 0.94),
    ].sort((a, b) => a - b) as [number, number, number, number];
    const bandWidths: [number, number, number, number] =
      profile === 'Ark Tipis Neptunus'
        ? [rng.range(0.014, 0.036), rng.range(0.008, 0.024), rng.range(0.012, 0.042), rng.range(0.009, 0.028)]
        : profile === 'Pita Tipis'
          ? [rng.range(0.025, 0.085), rng.range(0.04, 0.14), rng.range(0.018, 0.075), rng.range(0.03, 0.1)]
          : [rng.range(0.045, 0.19), rng.range(0.06, 0.22), rng.range(0.035, 0.16), rng.range(0.05, 0.18)];
    // Dramatic contrast: some bands faint/ghostly (0.08..0.28), others dense/bright (0.65..1.0), some absent (0.0)!
    const bandOpacities: [number, number, number, number] = [
      rng.chance(profile === 'Ark Tipis Neptunus' ? 0.3 : 0.12) ? 0.0 : rng.range(0.14, 1.0),
      rng.range(0.28, 1.0),
      rng.chance(profile === 'Ark Tipis Neptunus' ? 0.38 : 0.14) ? 0.0 : rng.range(0.1, 0.95),
      rng.chance(profile === 'Ark Tipis Neptunus' ? 0.45 : 0.22) ? rng.range(0.06, 0.34) : rng.range(0.22, 0.92),
    ];

    const safeBandFreq =
      profile === 'Ark Tipis Neptunus'
        ? rng.range(2.5, 5.5)
        : profile === 'Pita Tipis'
          ? rng.range(3.5, 8.0)
          : profile === 'Halo Raksasa'
            ? rng.range(8.5, 17.0)
            : rng.range(6.0, 15.0);

    rings = {
      profile,
      innerRadius: radius * innerMul,
      outerRadius: radius * outerMul,
      thicknessRatio,
      tiltX: rng.range(-0.24, 0.24),
      tiltZ: rng.range(-0.24, 0.24),
      opacity,
      bandFreq: safeBandFreq,
      bandSharpness: rng.range(0.32, 0.78),
      gapSeed: rng.range(1.0, 99.0),
      gapWidth,
      doubleGapPos,
      colorInner: hslToHex(wrapHue(h1 + rng.range(-18, 18)), rng.range(0.12, 0.44), rng.range(0.42, 0.72)),
      colorMid: hslToHex(wrapHue(h2 + rng.range(-24, 24)), rng.range(0.1, 0.4), rng.range(0.58, 0.84)),
      colorOuter: hslToHex(wrapHue(h3 + rng.range(-18, 18)), rng.range(0.12, 0.42), rng.range(0.34, 0.62)),
      shardCount,
      orbitSpeed: rng.range(0.005, 0.018) * (rotationSpeed >= 0 ? 1 : -1),
      bandPositions: rawPos,
      bandWidths,
      bandOpacities,
      arcPatchiness,
      ringIrregularity,
    };
  }

  // Moons (strongly biased toward realistic 0-2 moons like Venus/Earth/Mars; occasional rich systems!)
  const moonCount = isSimpleWorld
    ? rng.weighted([
        { value: 0, weight: 0.38 },
        { value: 1, weight: 0.42 },
        { value: 2, weight: 0.16 },
        { value: 3, weight: 0.04 },
      ])
    : rng.weighted([
        { value: 0, weight: 0.28 },
        { value: 1, weight: 0.28 },
        { value: 2, weight: 0.2 },
        { value: 3, weight: 0.13 },
        { value: 4, weight: 0.06 },
        { value: 5, weight: 0.03 },
        { value: 6, weight: 0.02 },
      ]);

  const moons: MoonGenome[] = [];
  let nextOrbitRadius = rings ? rings.outerRadius + rng.range(0.9, 1.95) : radius * rng.range(2.15, 3.15);
  const moonPareto = randomPareto.source(() => rng.next())(2.4);

  for (let i = 0; i < moonCount; i++) {
    const mRng = rng.fork(`moon-${i}`);
    // DECOUPLED moon radius: independent of host planet size!
    // Huge planet can host tiny captured moons (0.09..0.22); modest planet can have a grand Earth-Moon companion (0.28..0.46)!
    const pScale = clamp((moonPareto() - 1) * 0.14, 0, 0.28);
    const independentBase = mRng.weighted([
      { value: mRng.range(0.08, 0.16), weight: 0.36 }, // tiny captured rock/moon (like Phobos/Deimos!)
      { value: mRng.range(0.17, 0.3), weight: 0.4 },   // mid-sized moon
      { value: mRng.range(0.31, 0.5), weight: 0.24 },  // major satellite
    ]);
    const mRadius = clamp(independentBase + pScale * 0.35, 0.08, 0.54);
    if (i > 0) nextOrbitRadius += mRadius * 2.4 + mRng.range(1.15, 2.85);

    // Pure Algorithmic Continuous Moon Texture Genes (NO preset surface types!)
    const smoothnessFactor = mRng.weighted([
      { value: mRng.range(0.62, 0.92), weight: 0.36 }, // smooth simple cratered moon!
      { value: mRng.range(0.25, 0.58), weight: 0.42 },
      { value: mRng.range(0.05, 0.24), weight: 0.22 }, // rugged & fractured
    ]);
    const mareMix = mRng.range(0.0, 1.0);
    const mareThreshold = mRng.range(0.18, 0.64);
    const lineaeMix = smoothnessFactor > 0.68
      ? mRng.range(0.0, 0.24)
      : mRng.chance(0.58) ? mRng.range(0.18, 0.95) : mRng.range(0.0, 0.18);
    const rayMix = mRng.chance(0.55) ? mRng.range(0.22, 0.95) : mRng.range(0.0, 0.2);
    const duneMix = smoothnessFactor < 0.72 && mRng.chance(0.36) ? mRng.range(0.18, 0.88) : 0.0;
    const duneFreq = mRng.range(14.0, 48.0);
    const swirlWarp = mRng.range(0.16, 1.1) * (1.15 - smoothnessFactor * 0.45);
    const ridgeWeight = mRng.range(0.06, 0.9) * (1.0 - smoothnessFactor * 0.55);
    const craterDensity = mRng.range(0.22, 1.0);
    const craterDepth = mRng.range(0.22, 0.98);
    const craterComplexity = mRng.range(0.15, 1.0);
    const craterScaleMix = mRng.range(0.2, 1.0);
    const emissiveMode = mRng.next();

    const mHueA = mRng.range(0, 360);
    const mHueB = wrapHue(mHueA + mRng.range(18, 155) * mRng.sign());
    const mHueC = wrapHue(mHueB + mRng.range(24, 170) * mRng.sign());
    const mHueD = wrapHue(mHueA + mRng.range(55, 250));
    const mChroma = mRng.range(0.02, 0.2);
    const mLum = mRng.range(0.3, 0.76);
    const moonGrad = buildOklchGradient(
      [
        oklchToHex(clamp(mLum - 0.24, 0.14, 0.44), mChroma * 1.1, mHueA),
        oklchToHex(mLum, mChroma * 0.9, mHueB),
        oklchToHex(clamp(mLum + 0.24, 0.56, 0.94), mChroma * 0.65, mHueC),
      ],
      3,
    );
    const mRayAccent = oklchToHex(mRng.range(0.54, 0.9), clamp(mChroma * 1.25, 0.05, 0.24), mHueD);

    const hasVolcanicGlow = mRng.chance(0.16) || (isRoguePlanet && mRng.chance(0.24));
    const isShepherd = Boolean(rings && i === 0 && nextOrbitRadius - rings.outerRadius < 1.25);
    const isTidallyLocked = isShepherd || i < 2 || mRng.chance(0.7);
    // Realistic slower independent Keplerian speed with slight per-moon variance
    const mOrbitSpeed =
      clamp(0.145 / Math.pow(Math.max(1.2, nextOrbitRadius) / 2.6, 1.35), 0.014, 0.14) *
      mRng.range(0.84, 1.18) *
      (mRng.chance(0.12) ? -1 : 1);

    // Optional sub-moon rocks (moonlets) orbiting this moon — MOST moons have NONE (~76%)!
    const moonlets: MoonletGenome[] = [];
    const hasMoonlets = mRadius >= 0.16 && mRng.chance(0.24);
    if (hasMoonlets) {
      const mlCount = mRng.weighted([
        { value: 1, weight: 0.36 },
        { value: 2, weight: 0.32 },
        { value: 3, weight: 0.18 },
        { value: 4, weight: 0.1 },
        { value: 5, weight: 0.04 },
      ]);
      let nextMlOrbit = mRadius * mRng.range(2.2, 3.0);
      for (let k = 0; k < mlCount; k++) {
        const mlRng = mRng.fork(`moonlet-${k}`);
        if (k > 0) nextMlOrbit += mRadius * mlRng.range(0.75, 1.65);
        const mlSize = clamp(mlRng.range(0.018, 0.052) * Math.min(1.2, 0.65 + mRadius * 1.4), 0.016, mRadius * 0.24);
        const mlHue = wrapHue(mHueB + mlRng.range(-40, 40));
        moonlets.push({
          id: `moon-${i}-rock-${k}`,
          seed: Math.floor(mlRng.next() * 0xffffffff),
          radius: mlSize,
          orbitRadius: nextMlOrbit,
          eccentricity: mlRng.range(0.01, 0.22),
          inclination: mlRng.range(-0.78, 0.78),
          ascendingNode: mlRng.range(0, Math.PI * 2),
          phase: mlRng.range(0, Math.PI * 2),
          // Distinct independent Keplerian speed per moonlet!
          orbitSpeed: clamp(0.42 / Math.pow(nextMlOrbit / Math.max(0.25, mRadius * 2.2), 1.35), 0.12, 0.72) *
            mlRng.range(0.82, 1.2) *
            (mlRng.chance(0.25) ? -1 : 1),
          spinSpeed: mlRng.range(0.25, 1.45) * mlRng.sign(),
          color: hslToHex(mlHue, mlRng.range(0.05, 0.24), mlRng.range(0.32, 0.62)),
        });
      }
      // Make sure next moon orbit leaves room outside moonlet halo
      nextOrbitRadius = Math.max(nextOrbitRadius, nextOrbitRadius + nextMlOrbit * 0.45);
    }

    const surfaceTypeLabel =
      lineaeMix > 0.65 && mareMix < 0.4
        ? 'Retakan Tektonik'
        : duneMix > 0.6
          ? 'Bukit & Alur Angin'
          : rayMix > 0.62 && craterDensity > 0.55
            ? 'Kawah Kompleks & Sinar'
            : hasVolcanicGlow
              ? 'Rekahan Termal Aktif'
              : smoothnessFactor > 0.68
                ? 'Dataran Halus Berkawah'
                : mareMix > 0.6
                  ? 'Basin Basaltik'
                  : 'Tekstur Hibrida';

    moons.push({
      id: `moon-${i}`,
      name: buildProceduralName(mRng, true),
      seed: Math.floor(mRng.next() * 0xffffffff),
      surfaceTypeLabel,
      radius: mRadius,
      radiusKm: Math.round(clamp((mRadius / Math.max(1.0, radius)) * radiusKm, 45, 5400)),
      orbitRadius: nextOrbitRadius,
      orbitInclination: isShepherd ? (rings?.tiltX ?? 0) * 0.4 : mRng.range(-0.42, 0.42),
      ascendingNode: mRng.range(0, Math.PI * 2),
      eccentricity: isShepherd ? mRng.range(0.0, 0.03) : mRng.range(0.0, 0.16),
      initialPhase: mRng.range(0, Math.PI * 2),
      orbitSpeed: mOrbitSpeed,
      rotationSpeed: isTidallyLocked ? 0 : mRng.range(0.014, 0.085) * mRng.sign(),
      isTidallyLocked,
      isShepherd,
      axialTilt: isTidallyLocked ? 0.04 : mRng.range(0, 0.45),
      oblateness: mRng.range(0.0, 0.06),
      displacementAmp: mRng.range(0.018, 0.095) * (1.0 - smoothnessFactor * 0.42),
      craterDensity,
      craterDepth,
      craterComplexity,
      craterScaleMix,
      smoothnessFactor,
      noiseScale: mRng.range(1.3, 4.4),
      ridgeWeight,
      mareMix,
      mareThreshold,
      lineaeMix,
      rayMix,
      duneMix,
      duneFreq,
      swirlWarp,
      emissiveMode,
      noiseOffset: [mRng.range(-25, 25), mRng.range(-25, 25), mRng.range(-25, 25)],
      palette: [moonGrad[0], moonGrad[1], moonGrad[2], mRayAccent],
      roughness: mRng.range(0.32, 0.96),
      specularStrength: mRng.range(0.06, 0.72),
      hasGlow: mRng.chance(0.14),
      glowColor: oklchToHex(0.72, 0.15, wrapHue(mHueD + 20)),
      emissiveStrength: hasVolcanicGlow ? mRng.range(0.32, 0.88) : 0,
      emissiveColor: oklchToHex(0.72, 0.24, wrapHue(mRng.chance(0.6) ? mRng.range(18, 48) : mHueD)),
      moonlets,
    });
  }

  // Asteroid belt & stray space boulders (sparse or even absent on quiet/simple worlds!)
  const beltBase = rings
    ? rings.outerRadius + rng.range(1.4, 3.4)
    : nextOrbitRadius + rng.range(1.1, 2.7);
  const beltWidth = rng.range(1.7, 4.8);
  const astHue = wrapHue(h2 + rng.range(-35, 35));
  const hasRichBelt = rng.chance(isSimpleWorld ? 0.36 : 0.72);
  const asteroids: AsteroidBeltGenome = {
    rockCount: hasRichBelt ? rng.int(18, 66) : rng.chance(0.45) ? rng.int(4, 14) : 0,
    innerRadius: beltBase,
    outerRadius: beltBase + beltWidth,
    verticalSpread: rng.range(0.35, 1.95),
    tiltX: rng.range(-0.35, 0.35),
    tiltZ: rng.range(-0.35, 0.35),
    baseSpeed: rng.range(0.008, 0.028) * rng.sign(),
    archetypeCount: 5,
    palette: [
      hslToHex(astHue, rng.range(0.05, 0.22), rng.range(0.18, 0.3)),
      hslToHex(wrapHue(astHue + 16), rng.range(0.06, 0.24), rng.range(0.32, 0.48)),
      hslToHex(wrapHue(h0 + 180), rng.range(0.04, 0.18), rng.range(0.46, 0.62)),
    ],
    strayCount: hasRichBelt ? rng.int(3, 12) : rng.int(0, 4),
  };

  // Realistically scaled delicate Comets (rare, tiny icy nuclei & wispy trailing tails — NEVER moon-sized!)
  const meteorCount = !isRoguePlanet && rng.chance(isSimpleWorld ? 0.1 : 0.22)
    ? rng.weighted([
        { value: 1, weight: 0.68 },
        { value: 2, weight: 0.26 },
        { value: 3, weight: 0.06 },
      ])
    : 0;
  const meteors: MeteorGenome[] = [];
  const sublimationSpline = new Spline([0.0, 0.28, 0.65, 1.0], [1.28, 1.04, 0.72, 0.44]);
  for (let i = 0; i < meteorCount; i++) {
    const metRng = rng.fork(`comet-${i}`);
    const metLog = randomLogNormal.source(() => metRng.next())(0, 0.24);
    const ecc = metRng.range(0.28, 0.62);
    const tailGain = sublimationSpline.at(clamp(1.0 - ecc, 0.0, 1.0));
    const ionHue = metRng.weighted([
      { value: metRng.range(188, 224), weight: 0.62 },
      { value: metRng.range(145, 178), weight: 0.16 },
      { value: metRng.range(255, 300), weight: 0.12 },
      { value: metRng.range(24, 52), weight: 0.1 },
    ]);
    const dustHue = wrapHue(metRng.chance(0.7) ? metRng.range(28, 50) : ionHue + 26);
    meteors.push({
      id: `comet-${i}`,
      semiMajor: beltBase * metRng.range(0.78, 1.28) + metRng.range(0.8, 2.8),
      eccentricity: ecc,
      inclination: metRng.range(-0.68, 0.68),
      ascendingNode: metRng.range(0, Math.PI * 2),
      phase: metRng.range(0, Math.PI * 2),
      speed: metRng.range(0.042, 0.118) * metRng.sign(),
      // Tiny realistic comet nucleus — decoupled from planet/moon size!
      size: clamp(0.015 + metLog() * 0.014, 0.016, 0.042),
      ionTailLength: clamp((1.15 + metLog() * 0.65) * tailGain, 0.9, 2.55),
      dustTailLength: clamp((0.85 + metLog() * 0.5) * tailGain, 0.65, 1.95),
      ionOpacity: metRng.range(0.24, 0.5),
      dustOpacity: metRng.range(0.16, 0.36),
      tailCurve: metRng.range(0.35, 0.98),
      comaSize: metRng.range(0.06, 0.145),
      comaBrightness: clamp(metRng.range(0.34, 0.66) * tailGain, 0.28, 0.72),
      coreColor: hslToHex(ionHue, 0.28, 0.9),
      ionColor: hslToHex(ionHue, 0.85, 0.64),
      dustColor: hslToHex(dustHue, 0.58, 0.72),
      sparkleCount: metRng.int(10, 22),
      seed: Math.floor(metRng.next() * 0xffffffff),
    });
  }

  return {
    seed,
    numericSeed,
    name: buildProceduralName(rng, false),
    surfaceType,
    classification,
    harmony,
    uiTheme,
    isRoguePlanet,
    orbitalRegime,
    orbitalRegimeLabel,
    habitableZoneLabel,
    magnetosphereStrength,
    magnetosphereLabel,
    radius,
    radiusKm,
    positionOffset,
    oblateness,
    axialTilt,
    rotationSpeed,
    planetSpinAxis,
    cloudSpinAxis,
    cloudSpinAxis2,
    auroraSpinSpeed,
    ringWobbleSpeed,
    surfaceGravityG,
    massEarth,
    ageGyr,
    temperatureK: tempK,
    atmospherePressureAtm,
    isGasGiant,
    isPureOcean,
    surfaceLabel,
    gasMix,
    oceanLevel,
    volcanism,
    icyFactor,
    craterDensity,
    craterDepth,
    craterStyleMix,
    surfaceComplexity,
    tectonicScale,
    continentParams,
    ridgeWeight,
    strataStrength,
    duneStrength,
    fractureStrength,
    regionalBiomeMix,
    warpStrength,
    noiseScale,
    bandFrequency,
    bandTurbulence,
    polarCapLat,
    surfaceMotionFactor,
    surfaceFlowSpeed,
    storms,
    tectonicPlates,
    noiseOffset: [rng.range(-40, 40), rng.range(-40, 40), rng.range(-40, 40)],
    bumpStrength: isGasGiant
      ? rng.range(0.015, 0.04)
      : isMinimalistWorld
        ? rng.range(0.24, 0.56)
        : surfaceType === 'highland'
          ? rng.range(0.85, 1.32)
          : rng.range(0.48, 1.05),
    specularStrength: isGasGiant
      ? rng.range(0.06, 0.15)
      : isPureOcean
        ? rng.range(0.75, 1.0)
        : surfaceType === 'volcanic'
          ? rng.range(0.28, 0.52)
          : clamp(0.14 + oceanLevel * 0.72 + icyFactor * 0.42, 0.12, 0.95),
    roughnessBase: isGasGiant ? 0.8 : rng.range(0.45, 0.88),
    emissiveThreshold: surfaceType === 'volcanic' ? rng.range(0.32, 0.48) : 0.92,
    emissiveStrength: surfaceType === 'volcanic' ? rng.range(1.25, 2.2) : isGasGiant && rng.chance(0.24) ? 0.34 : 0,
    biomeRamp,
    regionalTintA,
    regionalTintB,
    regionalTintC,
    craterRimColor,
    emissiveColor,
    oceanTint,
    hasAtmosphere,
    atmosphereAlgo,
    atmosphereThicknessLabel,
    atmosphereModeIndex,
    atmosphereDensity,
    atmosphereScale,
    fresnelPower,
    atmoFlowSpeed,
    atmosphereInnerColor,
    atmosphereMidColor,
    atmosphereOuterColor,
    sunsetColor,
    atmosphereRipple,
    hasClouds,
    cloudStyle,
    cloudStyleLabel,
    cloudCoverage,
    cloudScale,
    cloudStretchXZ,
    cloudStretchY,
    cloudEdgeSoftness,
    cloudSpeed,
    cloudSwirl,
    cloudColor,
    cloudStormColor,
    cloudOpacity,
    hasSecondaryClouds,
    cloudSpeed2,
    hasLightning,
    lightningColor,
    lightningIntensity,
    aurora,
    rings,
    moons,
    asteroids,
    meteors,
    lighting,
  };
}
