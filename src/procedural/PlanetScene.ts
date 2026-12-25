import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/addons/postprocessing/RenderPass.js';
import { UnrealBloomPass } from 'three/addons/postprocessing/UnrealBloomPass.js';
import { OutputPass } from 'three/addons/postprocessing/OutputPass.js';
import { createNoise2D } from 'simplex-noise';
import { damp3 } from 'maath/easing';
import { kepler3 } from 'astronomia/kepler';
import type { PlanetGenome } from './planetAlgorithm';
import {
  buildAuroraMeshGeometry,
  buildCosmicDustGeometry,
  buildOrbitLineGeometry,
  buildProceduralMoonGeometry,
  buildProceduralRockGeometry,
  buildRockArchetypes,
  buildStarfieldGeometry,
} from './geometry';
import { SeededRNG } from './prng';
import { CosmicAudioEngine } from './audioEngine';
import {
  bakeMoonCubeMaps,
  bakePlanetCubeMaps,
  bakeSpaceSkyCubeMap,
  createAtmosphereHaloMaterial,
  createAuroraMaterial,
  createCometTrailMaterial,
  createFastCloudMaterial,
  createFastMoonMaterial,
  createFastPlanetMaterial,
  createGalaxyMaterial,
  createMoonAtmosphereMaterial,
  createRingMaterial,
  createRockPBRMaps,
  createSeamlessNoiseTexture,
  createSpaceBackdropMaterial,
  type BakedMoonTextures,
  type BakedPlanetTextures,
  type ProceduralRockMaps,
} from './shaders';

export interface SceneOptions {
  autoRotate: boolean;
  showOrbits: boolean;
  timeScale: number;
}

export type FocusTargetKind = 'planet' | 'moon' | 'moonlet' | 'rock';

export interface FocusTargetInfo {
  id: string;
  kind: FocusTargetKind;
  name: string;
  description: string;
  radius: number;
}

export interface ProjectedTarget {
  id: string;
  x: number;
  y: number;
  visible: boolean;
  dist: number;
}

interface MoonletRuntime {
  id: string;
  radius: number;
  body: THREE.Mesh;
  semiMajor: number;
  semiMinor: number;
  focalOffset: number;
  eccentricity: number;
  phase: number;
  speed: number;
  spinSpeed: number;
  spinAxis: THREE.Vector3;
}

interface TrackedRockRuntime {
  id: string;
  isStray: boolean;
  radius: number;
  batchMesh: THREE.InstancedMesh;
  localPos: THREE.Vector3;
}

interface MoonRuntime {
  id: string;
  pivot: THREE.Group;
  body: THREE.Mesh;
  moonletAnchor: THREE.Group;
  moonlets: MoonletRuntime[];
  mat: THREE.ShaderMaterial;
  radius: number;
  semiMajor: number;
  semiMinor: number;
  focalOffset: number;
  eccentricity: number;
  phase: number;
  speed: number;
  spinSpeed: number;
  isTidallyLocked: boolean;
  orbitLine: THREE.Line;
}

interface RockBatch {
  mesh: THREE.InstancedMesh;
  speed: number;
}

const COMET_TRAIL_SEGS = 28;

interface CometRuntime {
  group: THREE.Group;
  rock: THREE.Mesh;
  comaMat: THREE.SpriteMaterial;
  comaOuterMat: THREE.SpriteMaterial;
  comaBaseOpacity: number;
  comaOuterBaseOpacity: number;
  ionGeo: THREE.BufferGeometry;
  dustGeo: THREE.BufferGeometry;
  ionMat: THREE.ShaderMaterial;
  dustMat: THREE.ShaderMaterial;
  ionPts: THREE.Vector3[];
  dustPts: THREE.Vector3[];
  ionTailLength: number;
  dustTailLength: number;
  ionHalfWidth: number;
  dustHalfWidth: number;
  trailAccum: number;
  sparkGeo: THREE.BufferGeometry;
  sparkPts: THREE.Points;
  sparkMat: THREE.PointsMaterial;
  sparkBaseOpacity: number;
  pivot: THREE.Group;
  invPivotQuat: THREE.Quaternion;
  semiMajor: number;
  semiMinor: number;
  focalOffset: number;
  eccentricity: number;
  phase: number;
  speed: number;
  orbitLine: THREE.Line;
  spinAxis: THREE.Vector3;
  seed: number;
}

// Pre-allocated scratch helpers for zero GC in render loop
const _vec3 = new THREE.Vector3();
const _vec3B = new THREE.Vector3();
const _vec3C = new THREE.Vector3();
const _vec3D = new THREE.Vector3();
const _vec3E = new THREE.Vector3();
const _camLocal = new THREE.Vector3();
const _targetPos = new THREE.Vector3();
const _mat4 = new THREE.Matrix4();
const _mat4B = new THREE.Matrix4();
const _mat3 = new THREE.Matrix3();
const _quat = new THREE.Quaternion();
const _quatB = new THREE.Quaternion();
const _color = new THREE.Color();
const _starColorTmp = new THREE.Color();
const _up = new THREE.Vector3(0, 1, 0);
const _posZ = new THREE.Vector3(0, 0, 1);

function detectSoftwareWebGL(): boolean {
  try {
    const canvas = document.createElement('canvas');
    const gl = canvas.getContext('webgl2') || canvas.getContext('webgl');
    if (!gl) return true;
    const ext = gl.getExtension('WEBGL_debug_renderer_info');
    const param = ext ? ext.UNMASKED_RENDERER_WEBGL : gl.RENDERER;
    const gpu = String(gl.getParameter(param));
    gl.getExtension('WEBGL_lose_context')?.loseContext();
    return /SwiftShader|llvmpipe|softpipe|Software|Basic Render/i.test(gpu);
  } catch {
    return true;
  }
}

function createSharedGlowTexture(): THREE.CanvasTexture {
  const c = document.createElement('canvas');
  c.width = 64;
  c.height = 64;
  const ctx = c.getContext('2d');
  if (ctx) {
    const grad = ctx.createRadialGradient(32, 32, 0, 32, 32, 32);
    grad.addColorStop(0.0, 'rgba(255,255,255,1)');
    grad.addColorStop(0.24, 'rgba(255,255,255,0.88)');
    grad.addColorStop(0.58, 'rgba(255,255,255,0.18)');
    grad.addColorStop(1.0, 'rgba(255,255,255,0)');
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, 64, 64);
  }
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

export class PlanetScene {
  private container: HTMLElement;
  private renderer: THREE.WebGLRenderer;
  private scene: THREE.Scene;
  private camera: THREE.PerspectiveCamera;
  private controls: OrbitControls;
  private isSoftwareGl: boolean;
  private composer: EffectComposer | null = null;
  private bloomPass: UnrealBloomPass | null = null;
  private sharedGlowTex: THREE.CanvasTexture;
  private noiseTex: THREE.DataTexture;
  private rockMaps: ProceduralRockMaps | null = null;

  private systemRoot: THREE.Group;
  private planetTiltGroup: THREE.Group | null = null;
  private planetMesh: THREE.Mesh | null = null;
  private cloudMesh: THREE.Mesh | null = null;
  private cloudMesh2: THREE.Mesh | null = null;
  private auroraHolder: THREE.Group | null = null;
  private auroraSecHolder: THREE.Group | null = null;
  private ringGroup: THREE.Group | null = null;
  private ringShardsMesh: THREE.InstancedMesh | null = null;
  private bakedTextures: BakedPlanetTextures | null = null;
  private moonBakedTargets: BakedMoonTextures[] = [];
  private skyTarget: THREE.WebGLCubeRenderTarget | null = null;
  private galaxyMats: THREE.ShaderMaterial[] = [];

  private planetSpinAxis = new THREE.Vector3(0, 1, 0);
  private cloudSpinAxis = new THREE.Vector3(0, 1, 0);
  private cloudSpinAxis2 = new THREE.Vector3(0, 1, 0);

  private planetSurfaceMat: THREE.ShaderMaterial | null = null;
  private cloudMat: THREE.ShaderMaterial | null = null;
  private cloudMat2: THREE.ShaderMaterial | null = null;
  private atmoMat: THREE.ShaderMaterial | null = null;
  private auroraMat: THREE.ShaderMaterial | null = null;
  private auroraSecMat: THREE.ShaderMaterial | null = null;
  private ringMat: THREE.ShaderMaterial | null = null;

  private beltGroup: THREE.Group | null = null;
  private rockBatches: RockBatch[] = [];
  private trackedRocks: TrackedRockRuntime[] = [];
  private focusTargets: FocusTargetInfo[] = [];
  private moonRuntimes: MoonRuntime[] = [];
  private cometRuntimes: CometRuntime[] = [];
  private orbitLines: THREE.Line[] = [];
  private starPoints: THREE.Points | null = null;
  private starCoronaGroup: THREE.Group | null = null;
  private cosmicDustPoints: THREE.Points | null = null;
  private distantGroup: THREE.Group | null = null;
  private skyMesh: THREE.Mesh | null = null;
  private keyLight: THREE.DirectionalLight;
  private companionLight: THREE.DirectionalLight;
  private fillLight: THREE.HemisphereLight;
  private audio = new CosmicAudioEngine();

  private currentGenome: PlanetGenome | null = null;
  private lightDirWorld = new THREE.Vector3(1, 0.3, 0.6).normalize();
  private options: SceneOptions = {
    autoRotate: true,
    showOrbits: true,
    timeScale: 1,
  };

  private frameId = 0;
  private lastTime = 0;
  private simTime = 0;
  private disposed = false;
  private wanderNoise2D = createNoise2D();
  private wanderVec = new THREE.Vector4(0, 0, 0, 0.5);

  private cameraMode: 'orbit' | 'free' = 'orbit';
  private focusId: string = 'planet';
  private lastOrbitFocusId: string = 'planet';
  private transitionActive = false;
  private desiredCamPos = new THREE.Vector3(0, 3.2, 9.5);
  private desiredTarget = new THREE.Vector3(0, 0, 0);

  // Free-fly camera state (zero-jump transition from OrbitControls!)
  private freeYaw = 0;
  private freePitch = 0;
  private freeEuler = new THREE.Euler(0, 0, 0, 'YXZ');
  private freeVel = new THREE.Vector3();
  private freeFwd = new THREE.Vector3();
  private freeRight = new THREE.Vector3();
  private freeMove = new THREE.Vector3();
  private projVec = new THREE.Vector3();
  private pressedKeys = new Set<string>();
  private activePointers = new Map<number, { x: number; y: number }>();
  private lastPinchDist: number | null = null;
  private projectedScratch: ProjectedTarget[] = [];
  private onProjectedTargets: ((items: ProjectedTarget[]) => void) | null = null;
  private onCameraModeChange: ((mode: 'orbit' | 'free') => void) | null = null;

  private resizeObserver: ResizeObserver;
  private onContextLostBound: (e: Event) => void;
  private onContextRestoredBound: () => void;
  private onPointerUnlockBound: () => void;
  private onFreePointerDownBound: (e: PointerEvent) => void;
  private onFreePointerMoveBound: (e: PointerEvent) => void;
  private onFreePointerUpBound: (e: PointerEvent) => void;
  private onFreeWheelBound: (e: WheelEvent) => void;
  private onKeyDownBound: (e: KeyboardEvent) => void;
  private onKeyUpBound: (e: KeyboardEvent) => void;
  private onBlurBound: () => void;

  constructor(
    container: HTMLElement,
    private onContextStatus?: (lost: boolean) => void,
  ) {
    this.container = container;
    this.isSoftwareGl = detectSoftwareWebGL();
    this.sharedGlowTex = createSharedGlowTexture();
    this.noiseTex = createSeamlessNoiseTexture(256);

    this.renderer = new THREE.WebGLRenderer({
      antialias: !this.isSoftwareGl,
      powerPreference: 'high-performance',
      alpha: false,
    });
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.08;
    this.renderer.setPixelRatio(this.isSoftwareGl ? 1 : Math.min(window.devicePixelRatio || 1, 1.6));
    this.renderer.setClearColor(0x05070c, 1);

    const width = Math.max(container.clientWidth, 1);
    const height = Math.max(container.clientHeight, 1);
    this.renderer.setSize(width, height);
    this.renderer.domElement.style.display = 'block';
    this.renderer.domElement.style.width = '100%';
    this.renderer.domElement.style.height = '100%';
    container.appendChild(this.renderer.domElement);

    this.scene = new THREE.Scene();

    this.camera = new THREE.PerspectiveCamera(42, width / height, 0.05, 450);
    this.camera.position.set(0, 2.8, 10.5);

    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = !this.isSoftwareGl;
    this.controls.dampingFactor = 0.065;
    this.controls.enablePan = false;
    this.controls.minDistance = 1.35;
    this.controls.maxDistance = 56;
    this.controls.autoRotate = false;
    this.controls.addEventListener('start', () => {
      this.transitionActive = false;
    });

    this.keyLight = new THREE.DirectionalLight(0xfff5e6, 2.4);
    this.keyLight.position.set(20, 8, 12);
    this.scene.add(this.keyLight);

    this.companionLight = new THREE.DirectionalLight(0x99ccff, 0);
    this.companionLight.position.set(-20, 6, -10);
    this.scene.add(this.companionLight);

    this.fillLight = new THREE.HemisphereLight(0x5b76a8, 0x161224, 0.5);
    this.scene.add(this.fillLight);

    this.systemRoot = new THREE.Group();
    this.scene.add(this.systemRoot);

    if (!this.isSoftwareGl) {
      const composer = new EffectComposer(this.renderer);
      composer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.6));
      composer.setSize(width, height);
      composer.addPass(new RenderPass(this.scene, this.camera));
      const bloomPass = new UnrealBloomPass(new THREE.Vector2(width, height), 0.17, 0.42, 0.94);
      composer.addPass(bloomPass);
      composer.addPass(new OutputPass());
      this.composer = composer;
      this.bloomPass = bloomPass;
    }

    this.onContextLostBound = (e: Event) => {
      e.preventDefault();
      this.onContextStatus?.(true);
    };
    this.onContextRestoredBound = () => {
      this.onContextStatus?.(false);
    };
    this.onPointerUnlockBound = () => {
      this.audio.unlockFromGesture();
    };
    this.onFreePointerDownBound = (e: PointerEvent) => {
      if (this.cameraMode !== 'free') return;
      this.activePointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
      if (this.activePointers.size === 2) {
        const pts = Array.from(this.activePointers.values());
        this.lastPinchDist = Math.hypot(pts[1].x - pts[0].x, pts[1].y - pts[0].y);
      } else {
        this.lastPinchDist = null;
      }
      try {
        this.renderer.domElement.setPointerCapture(e.pointerId);
      } catch {
        // ignore synthetic capture failures
      }
    };
    this.onFreePointerMoveBound = (e: PointerEvent) => {
      if (this.cameraMode !== 'free') return;
      const prev = this.activePointers.get(e.pointerId);
      if (!prev) return;
      const dx = e.clientX - prev.x;
      const dy = e.clientY - prev.y;
      prev.x = e.clientX;
      prev.y = e.clientY;

      if (this.activePointers.size === 1) {
        const sens = 0.0042;
        this.freeYaw -= dx * sens;
        this.freePitch = THREE.MathUtils.clamp(this.freePitch - dy * sens, -1.52, 1.52);
      } else if (this.activePointers.size === 2) {
        const pts = Array.from(this.activePointers.values());
        const dist = Math.hypot(pts[1].x - pts[0].x, pts[1].y - pts[0].y);
        if (this.lastPinchDist !== null) {
          const delta = dist - this.lastPinchDist;
          this.camera.getWorldDirection(this.freeFwd);
          this.freeVel.addScaledVector(this.freeFwd, delta * 0.085);
        }
        this.lastPinchDist = dist;
      }
    };
    this.onFreePointerUpBound = (e: PointerEvent) => {
      this.activePointers.delete(e.pointerId);
      if (this.activePointers.size < 2) {
        this.lastPinchDist = null;
      }
    };
    this.onFreeWheelBound = (e: WheelEvent) => {
      if (this.cameraMode !== 'free') return;
      e.preventDefault();
      this.camera.getWorldDirection(this.freeFwd);
      const distFactor = Math.max(0.45, Math.min(4.2, this.camera.position.distanceTo(this.systemRoot.position) * 0.12));
      const boost = e.shiftKey ? 2.4 : 1.0;
      const step = -Math.sign(e.deltaY) * Math.min(Math.abs(e.deltaY), 160) * 0.018 * distFactor * boost;
      this.freeVel.addScaledVector(this.freeFwd, step);
    };
    this.onKeyDownBound = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      if (target?.tagName === 'INPUT' || target?.tagName === 'TEXTAREA') return;
      this.pressedKeys.add(e.code);
    };
    this.onKeyUpBound = (e: KeyboardEvent) => {
      this.pressedKeys.delete(e.code);
    };
    this.onBlurBound = () => {
      this.pressedKeys.clear();
      this.activePointers.clear();
      this.lastPinchDist = null;
    };

    const dom = this.renderer.domElement;
    dom.addEventListener('webglcontextlost', this.onContextLostBound);
    dom.addEventListener('webglcontextrestored', this.onContextRestoredBound);
    dom.addEventListener('pointerdown', this.onPointerUnlockBound, { passive: true });
    dom.addEventListener('pointerdown', this.onFreePointerDownBound);
    dom.addEventListener('pointermove', this.onFreePointerMoveBound);
    dom.addEventListener('pointerup', this.onFreePointerUpBound);
    dom.addEventListener('pointercancel', this.onFreePointerUpBound);
    dom.addEventListener('wheel', this.onFreeWheelBound, { passive: false });
    window.addEventListener('keydown', this.onKeyDownBound);
    window.addEventListener('keyup', this.onKeyUpBound);
    window.addEventListener('blur', this.onBlurBound);

    this.resizeObserver = new ResizeObserver(() => this.handleResize());
    this.resizeObserver.observe(this.container);

    this.lastTime = performance.now();
    this.startLoop();
  }

  unlockAudio(): void {
    this.audio.unlockFromGesture();
  }

  setAudioEnabled(enabled: boolean): void {
    this.audio.setEnabled(enabled);
  }

  isAudioEnabled(): boolean {
    return this.audio.isEnabled();
  }

  setAudioVolume(vol: number): void {
    this.audio.setVolume(vol);
  }

  getAudioVibeLabel(): string {
    return this.audio.getVibeLabel();
  }

  private handleResize(): void {
    if (this.disposed) return;
    const width = Math.max(this.container.clientWidth, 1);
    const height = Math.max(this.container.clientHeight, 1);
    this.camera.aspect = width / height;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(width, height);
    if (this.composer) {
      this.composer.setSize(width, height);
      this.bloomPass?.resolution.set(width, height);
    }
  }

  setOptions(opts: Partial<SceneOptions>): void {
    this.options = { ...this.options, ...opts };
    for (const line of this.orbitLines) {
      line.visible = this.options.showOrbits;
    }
  }

  getFocusTargets(): FocusTargetInfo[] {
    return this.focusTargets;
  }

  setOnProjectedTargets(cb: ((items: ProjectedTarget[]) => void) | null): void {
    this.onProjectedTargets = cb;
  }

  setOnCameraModeChange(cb: ((mode: 'orbit' | 'free') => void) | null): void {
    this.onCameraModeChange = cb;
  }

  getCameraMode(): 'orbit' | 'free' {
    return this.cameraMode;
  }

  setCameraMode(mode: 'orbit' | 'free'): void {
    if (this.cameraMode === mode) return;
    if (mode === 'free') {
      this.exitOrbitToFree();
    } else {
      this.focusOn(this.lastOrbitFocusId || 'planet');
    }
  }

  exitOrbitToFree(): void {
    this.cameraMode = 'free';
    this.transitionActive = false;
    this.controls.enabled = false;
    this.activePointers.clear();
    this.lastPinchDist = null;
    this.freeVel.set(0, 0, 0);
    // Sync yaw & pitch directly from the current camera orientation so there is ZERO jump!
    this.freeEuler.setFromQuaternion(this.camera.quaternion, 'YXZ');
    this.freePitch = THREE.MathUtils.clamp(this.freeEuler.x, -1.52, 1.52);
    this.freeYaw = this.freeEuler.y;
    this.onCameraModeChange?.('free');
  }

  private getObjectWorldPosAndRadius(targetId: string, outPos: THREE.Vector3): { found: boolean; radius: number } {
    if (targetId === 'planet' && this.currentGenome) {
      outPos.copy(this.systemRoot.position);
      return { found: true, radius: this.currentGenome.radius };
    }
    const moon = this.moonRuntimes.find((m) => m.id === targetId);
    if (moon) {
      moon.body.getWorldPosition(outPos);
      moon.body.geometry.computeBoundingSphere();
      return { found: true, radius: Math.max(moon.radius, moon.body.geometry.boundingSphere?.radius ?? 0.2) };
    }
    for (const m of this.moonRuntimes) {
      const ml = m.moonlets.find((item) => item.id === targetId);
      if (ml) {
        ml.body.getWorldPosition(outPos);
        return { found: true, radius: Math.max(0.03, ml.radius) };
      }
    }
    const rock = this.trackedRocks.find((r) => r.id === targetId);
    if (rock) {
      outPos.copy(rock.localPos).applyMatrix4(rock.batchMesh.matrixWorld);
      return { found: true, radius: Math.max(0.03, rock.radius) };
    }
    return { found: false, radius: 0.1 };
  }

  focusOn(targetId: string): void {
    if (!this.currentGenome) return;
    const g = this.currentGenome;
    const center = this.systemRoot.position;

    // Entering orbit on any target automatically exits Free Camera mode!
    if (this.cameraMode !== 'orbit') {
      this.cameraMode = 'orbit';
      this.controls.enabled = true;
      this.freeVel.set(0, 0, 0);
      this.activePointers.clear();
      this.lastPinchDist = null;
      this.onCameraModeChange?.('orbit');
    }

    this.focusId = targetId;
    if (targetId !== 'system') {
      this.lastOrbitFocusId = targetId;
    }

    if (targetId === 'system') {
      const furthest = g.moons.length
        ? g.moons[g.moons.length - 1].orbitRadius
        : g.rings
          ? g.rings.outerRadius
          : g.radius * 3.2;
      const dist = Math.max(g.radius * 4.8, furthest * 2.0);
      this.controls.minDistance = this.getPlanetMinSafeDistance(g);
      this.controls.maxDistance = Math.max(60, g.asteroids.outerRadius * 3.5);
      this.desiredTarget.copy(center);
      this.desiredCamPos.set(center.x + dist * 0.42, center.y + dist * 0.56, center.z + dist * 0.72);
      this.transitionActive = true;
      return;
    }

    if (targetId === 'planet') {
      this.controls.minDistance = this.getPlanetMinSafeDistance(g);
      this.controls.maxDistance = Math.max(56, g.asteroids.outerRadius * 3.2);
      this.framePlanet(g);
      return;
    }

    const res = this.getObjectWorldPosAndRadius(targetId, _targetPos);
    if (res.found) {
      const isTinyRock = this.moonRuntimes.every((m) => m.id !== targetId);
      const r = res.radius;
      this.controls.minDistance = isTinyRock ? Math.max(r * 2.6, 0.16) : Math.max(r * 1.85, r + 0.2);
      this.controls.maxDistance = Math.max(56, g.asteroids.outerRadius * 3.2);
      const offset = isTinyRock ? Math.max(r * 6.5, 0.52) : Math.max(r, 0.22) * 5.2;
      // Preserve a comfortable approach direction relative to the current camera side!
      _vec3.copy(this.camera.position).sub(_targetPos);
      if (_vec3.lengthSq() < 1e-4) _vec3.set(0.85, 0.42, 0.9);
      _vec3.normalize();
      this.desiredTarget.copy(_targetPos);
      this.desiredCamPos.copy(_targetPos).addScaledVector(_vec3, offset);
      this.transitionActive = true;
    }
  }

  private getPlanetMinSafeDistance(g: PlanetGenome): number {
    const shell = g.hasClouds ? (g.hasSecondaryClouds ? 1.032 : 1.022) : 1.005;
    return Math.max(g.radius * 1.24, g.radius * shell + 0.2);
  }

  private enforceCameraCollision(): void {
    const g = this.currentGenome;
    if (!g) return;

    // 1. Hard spherical clamp against host planet + cloud decks (never clip inside!)
    const planetMinDist = this.getPlanetMinSafeDistance(g);
    const pCenter = this.systemRoot.position;
    _vec3.copy(this.camera.position).sub(pCenter);
    const pDistSq = _vec3.lengthSq();
    if (pDistSq < planetMinDist * planetMinDist) {
      if (pDistSq < 1e-6) {
        _vec3.set(0, 0.3, 1).normalize();
      } else {
        _vec3.divideScalar(Math.sqrt(pDistSq));
      }
      this.camera.position.copy(pCenter).addScaledVector(_vec3, planetMinDist);
    }

    // 2. Hard spherical clamp against every moon so orbiting/zooming never pierces moons
    for (let i = 0; i < this.moonRuntimes.length; i++) {
      const m = this.moonRuntimes[i];
      m.body.getWorldPosition(_targetPos);
      const moonMinDist = Math.max(m.radius * 1.45, m.radius + 0.14);
      _vec3.copy(this.camera.position).sub(_targetPos);
      const mDistSq = _vec3.lengthSq();
      if (mDistSq < moonMinDist * moonMinDist) {
        if (mDistSq < 1e-6) {
          _vec3.set(0, 0.3, 1).normalize();
        } else {
          _vec3.divideScalar(Math.sqrt(mDistSq));
        }
        this.camera.position.copy(_targetPos).addScaledVector(_vec3, moonMinDist);
      }
    }
  }

  private framePlanet(g: PlanetGenome): void {
    const center = this.systemRoot.position;
    const visualSpan = g.rings ? Math.max(g.radius * 1.45, g.rings.outerRadius * 0.82) : g.radius * 1.45;
    const aspect = Math.max(0.55, this.camera.aspect);
    const fovFactor = aspect < 1 ? 1.32 : 1.0;
    const dist = Math.max(4.5, visualSpan * 3.0 * fovFactor);

    const lDir = this.lightDirWorld;
    const side = _vec3.set(-lDir.z, 0, lDir.x).normalize();
    this.desiredTarget.copy(center);
    this.desiredCamPos
      .copy(center)
      .addScaledVector(lDir, dist * 0.42)
      .addScaledVector(side, dist * 0.86)
      .addScaledVector(_up, dist * (g.rings ? 0.36 : 0.22));
    this.transitionActive = true;
  }

  loadGenome(genome: PlanetGenome): void {
    this.clearSystem();
    this.currentGenome = genome;
    this.focusId = 'planet';
    this.simTime = 0;
    const wanderRng = new SeededRNG(genome.numericSeed ^ 0x9e3779b9);
    this.wanderNoise2D = createNoise2D(() => wanderRng.next());
    this.wanderVec.set(0, 0, 0, 0.5);
    this.audio.loadGenome(genome);

    this.systemRoot.position.set(...genome.positionOffset);

    // Multi-star lighting rig (host star + brightest companion star!)
    this.lightDirWorld.set(...genome.lighting.direction).normalize();
    _starColorTmp.set(genome.lighting.starColor);
    this.keyLight.color.copy(_starColorTmp);
    this.keyLight.intensity = genome.lighting.intensity;
    this.keyLight.position.copy(this.lightDirWorld).multiplyScalar(32);

    const comps = genome.lighting.companionStars;
    if (comps.length > 0) {
      let brightest = comps[0];
      for (let i = 1; i < comps.length; i++) {
        if (comps[i].intensity > brightest.intensity) brightest = comps[i];
      }
      this.companionLight.color.set(brightest.color);
      this.companionLight.intensity = brightest.intensity * 1.45;
      this.companionLight.position.set(...brightest.dir).normalize().multiplyScalar(30);
    } else {
      this.companionLight.intensity = 0;
    }

    this.fillLight.color.set(genome.lighting.fillColor);
    this.fillLight.groundColor.set(genome.lighting.ambientColor);
    this.fillLight.intensity = genome.isRoguePlanet ? 0.85 : 0.5;

    const baked = bakePlanetCubeMaps(this.renderer, genome, this.isSoftwareGl);
    this.bakedTextures = baked;
    this.rockMaps = createRockPBRMaps(genome.numericSeed, this.isSoftwareGl ? 64 : 128);

    // Pre-baked ultra-smooth Deep-Space Sky Dome (1 textureCube tap at runtime!)
    const skyTarget = bakeSpaceSkyCubeMap(this.renderer, genome, this.isSoftwareGl);
    this.skyTarget = skyTarget;
    const skyGeo = new THREE.SphereGeometry(260, 32, 20);
    const skyMat = createSpaceBackdropMaterial(skyTarget);
    this.skyMesh = new THREE.Mesh(skyGeo, skyMat);
    this.skyMesh.renderOrder = -10;
    this.scene.add(this.skyMesh);

    // Subtle soft additive parallax corona flares for companion stars
    if (comps.length > 0) {
      const cGroup = new THREE.Group();
      for (const cs of comps) {
        const sPos = _vec3.set(...cs.dir).normalize().multiplyScalar(195);
        const sMat = new THREE.SpriteMaterial({
          map: this.sharedGlowTex,
          color: cs.color,
          transparent: true,
          opacity: THREE.MathUtils.clamp(cs.intensity * 0.68, 0.25, 0.78),
          blending: THREE.AdditiveBlending,
          depthWrite: false,
        });
        const spr = new THREE.Sprite(sMat);
        spr.position.copy(sPos);
        spr.scale.set(cs.angularScale * 1.35, cs.angularScale * 1.35, 1);
        spr.renderOrder = -6;
        cGroup.add(spr);
      }
      this.starCoronaGroup = cGroup;
      this.scene.add(cGroup);
    }

    // Uneven clustered algorithmic starfield (aligned with Galactic Band & Galactic Core!)
    const starGeo = buildStarfieldGeometry(genome.numericSeed, genome.lighting.starfield, this.isSoftwareGl ? 0.65 : 1);
    const starMat = new THREE.PointsMaterial({
      size: genome.lighting.starfield.isGalacticCore ? 1.18 : 1.05,
      map: this.sharedGlowTex,
      sizeAttenuation: true,
      vertexColors: true,
      transparent: true,
      opacity: 0.94,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });
    this.starPoints = new THREE.Points(starGeo, starMat);
    this.starPoints.renderOrder = -5;
    this.scene.add(this.starPoints);

    // Mid-Parallax Layer: Live animated Galaxies, Exotic Nebulae/Pulsars, & Spacetime-Lensing Black Holes!
    if (genome.lighting.distantBodies.length > 0) {
      const dGroup = new THREE.Group();
      for (const db of genome.lighting.distantBodies) {
        const pos = _vec3.set(...db.dir).normalize().multiplyScalar(db.distance);
        if (db.kind !== 'planet') {
          const planeGeo = new THREE.PlaneGeometry(db.radius * 2, db.radius * 2);
          const galMat = createGalaxyMaterial(db, this.noiseTex, skyTarget.texture);
          this.galaxyMats.push(galMat);
          const galMesh = new THREE.Mesh(planeGeo, galMat);
          galMesh.position.copy(pos);
          galMesh.renderOrder = db.isBlackHole ? -1 : -3;
          if (db.isBlackHole) {
            galMesh.lookAt(0, 0, 0);
            galMesh.rotateZ(db.tiltZ);
            galMesh.rotateX(db.tiltX * 0.35);
          } else {
            galMesh.rotation.set(db.tiltX, db.tiltY, db.tiltZ);
            // Soft 3D galactic bulge sprite so tilted/edge-on spirals preserve luminous core depth
            const isBulgeBody =
              db.kind === 'galaxy' ||
              db.kind === 'barred-galaxy' ||
              db.kind === 'elliptical' ||
              db.kind === 'ring-galaxy' ||
              db.kind === 'abstract-galaxy' ||
              db.kind === 'interacting-pair' ||
              db.kind === 'globular-cluster';
            if (isBulgeBody) {
              const bulgeMat = new THREE.SpriteMaterial({
                map: this.sharedGlowTex,
                color: db.colorA,
                transparent: true,
                opacity: THREE.MathUtils.clamp(db.brightness * 0.4, 0.16, 0.56),
                blending: THREE.AdditiveBlending,
                depthWrite: false,
              });
              const bulgeSpr = new THREE.Sprite(bulgeMat);
              bulgeSpr.position.copy(pos);
              const bulgeSpan = db.radius * (0.4 + db.bulgeSize * 0.85);
              bulgeSpr.scale.set(bulgeSpan, bulgeSpan, 1);
              bulgeSpr.renderOrder = -3;
              dGroup.add(bulgeSpr);
            }
          }
          dGroup.add(galMesh);
        } else {
          const pGeo = new THREE.SphereGeometry(db.radius, 28, 20);
          const pMat = new THREE.MeshStandardMaterial({
            color: _color.set(db.colorA).lerp(_starColorTmp, 0.18).getHex(),
            roughness: 0.82,
            metalness: 0.06,
            emissive: db.colorB,
            emissiveIntensity: 0.16,
          });
          const pMesh = new THREE.Mesh(pGeo, pMat);
          pMesh.position.copy(pos);
          dGroup.add(pMesh);
          if (db.hasGlow) {
            const gGeo = new THREE.SphereGeometry(db.radius * 1.24, 24, 18);
            const gMat = createMoonAtmosphereMaterial(db.colorA, genome);
            pMesh.add(new THREE.Mesh(gGeo, gMat));
          }
        }
      }
      this.distantGroup = dGroup;
      this.scene.add(dGroup);
    }

    // Near-Parallax Layer: Drifting cosmic dust motes (AdditiveBlending)
    const dustGeo = buildCosmicDustGeometry(
      genome.numericSeed,
      this.isSoftwareGl ? Math.floor(genome.lighting.cosmicDustCount * 0.6) : genome.lighting.cosmicDustCount,
      genome.asteroids.outerRadius,
    );
    const dustMat = new THREE.PointsMaterial({
      size: 0.22,
      map: this.sharedGlowTex,
      color: genome.lighting.cosmicDustColor,
      sizeAttenuation: true,
      vertexColors: true,
      transparent: true,
      opacity: 0.36,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });
    this.cosmicDustPoints = new THREE.Points(dustGeo, dustMat);
    this.scene.add(this.cosmicDustPoints);

    // Independent algorithmic spin axes
    this.planetSpinAxis.set(...genome.planetSpinAxis).normalize();
    this.cloudSpinAxis.set(...genome.cloudSpinAxis).normalize();
    this.cloudSpinAxis2.set(...genome.cloudSpinAxis2).normalize();

    // Axial-tilted planet group
    const tiltGroup = new THREE.Group();
    tiltGroup.rotation.z = genome.axialTilt;
    tiltGroup.rotation.x = genome.axialTilt * 0.25;
    this.planetTiltGroup = tiltGroup;
    this.systemRoot.add(tiltGroup);

    // Primary hero planet sphere (silky high-segment silhouette + baked cubemap + shared-texture LOD!)
    const segs = this.isSoftwareGl ? 64 : genome.radius > 2.4 ? 96 : 80;
    const planetGeo = new THREE.SphereGeometry(genome.radius, segs, Math.floor(segs * 0.75));
    planetGeo.scale(1, 1 - genome.oblateness, 1);
    const surfaceMat = createFastPlanetMaterial(genome, baked, this.noiseTex);
    this.planetSurfaceMat = surfaceMat;
    this.planetMesh = new THREE.Mesh(planetGeo, surfaceMat);
    this.planetMesh.renderOrder = 1;
    tiltGroup.add(this.planetMesh);

    // Primary moving cloud deck (silky feathered clouds & organic storm lightning!)
    if (genome.hasClouds && baked.cloudTarget) {
      const cSegs = this.isSoftwareGl ? 48 : 68;
      const cloudGeo = new THREE.SphereGeometry(genome.radius * 1.018, cSegs, Math.floor(cSegs * 0.75));
      cloudGeo.scale(1, 1 - genome.oblateness, 1);
      const cloudMat = createFastCloudMaterial(genome, baked.cloudTarget, this.noiseTex, false);
      this.cloudMat = cloudMat;
      this.cloudMesh = new THREE.Mesh(cloudGeo, cloudMat);
      this.cloudMesh.renderOrder = 2;
      tiltGroup.add(this.cloudMesh);
    }

    // Secondary high-altitude wispy parallax cloud deck
    if (genome.hasClouds && genome.hasSecondaryClouds && baked.cloudTarget2) {
      const cSegs2 = this.isSoftwareGl ? 40 : 56;
      const cloudGeo2 = new THREE.SphereGeometry(genome.radius * 1.028, cSegs2, Math.floor(cSegs2 * 0.75));
      cloudGeo2.scale(1, 1 - genome.oblateness, 1);
      const cloudMat2 = createFastCloudMaterial(genome, baked.cloudTarget2, this.noiseTex, true);
      this.cloudMat2 = cloudMat2;
      this.cloudMesh2 = new THREE.Mesh(cloudGeo2, cloudMat2);
      this.cloudMesh2.renderOrder = 3;
      tiltGroup.add(this.cloudMesh2);
    }

    // Fully unconstrained velvety dual-layer Auroras (ANY color, ANY 3D orientation/position!)
    if (genome.aurora && genome.hasAtmosphere) {
      const aur = genome.aurora;
      const aurMat = createAuroraMaterial(aur, this.noiseTex);
      this.auroraMat = aurMat;
      const aurHolder = new THREE.Group();
      aurHolder.rotation.set(aur.tiltX, aur.tiltY, aur.tiltZ);
      this.auroraHolder = aurHolder;
      tiltGroup.add(aurHolder);

      if (aur.hasNorth) {
        const northGeoA = buildAuroraMeshGeometry(genome.radius, genome.oblateness, aur, 1, 1.0, 0);
        const northGeoB = buildAuroraMeshGeometry(genome.radius, genome.oblateness, aur, 1, 1.026, 7.3);
        const nA = new THREE.Mesh(northGeoA, aurMat);
        const nB = new THREE.Mesh(northGeoB, aurMat);
        nA.renderOrder = 4;
        nB.renderOrder = 4;
        aurHolder.add(nA, nB);
      }
      if (aur.hasSouth) {
        const southGeoA = buildAuroraMeshGeometry(genome.radius, genome.oblateness, aur, -1, 1.0, 3.1);
        const sA = new THREE.Mesh(southGeoA, aurMat);
        sA.renderOrder = 4;
        aurHolder.add(sA);
      }

      if (aur.hasSecondaryRibbon) {
        const secMat = createAuroraMaterial(
          { ...aur, seed: aur.seed + 23.7, speed: aur.speed * 0.85, intensity: aur.intensity * 0.82 },
          this.noiseTex,
        );
        this.auroraSecMat = secMat;
        const secHolder = new THREE.Group();
        secHolder.rotation.set(aur.secTiltX, aur.secTiltY, aur.secTiltZ);
        this.auroraSecHolder = secHolder;
        tiltGroup.add(secHolder);
        const secGeo = buildAuroraMeshGeometry(genome.radius, genome.oblateness, aur, 1, 1.014, 19.4);
        const secMesh = new THREE.Mesh(secGeo, secMat);
        secMesh.renderOrder = 4;
        secHolder.add(secMesh);
      }
    }

    // Ultra-smooth multi-color atmospheric outer halo
    if (genome.hasAtmosphere && genome.atmosphereDensity > 0.05) {
      const aSegs = this.isSoftwareGl ? 48 : 68;
      const atmoGeo = new THREE.SphereGeometry(genome.radius * genome.atmosphereScale, aSegs, Math.floor(aSegs * 0.75));
      atmoGeo.scale(1, 1 - genome.oblateness, 1);
      const atmoMat = createAtmosphereHaloMaterial(genome);
      this.atmoMat = atmoMat;
      const atmoMesh = new THREE.Mesh(atmoGeo, atmoMat);
      atmoMesh.renderOrder = 5;
      tiltGroup.add(atmoMesh);
    }

    // Optional procedural rings with silky 144-segment curvature & solar-tinted shards
    if (genome.rings) {
      const r = genome.rings;
      const rGroup = new THREE.Group();
      rGroup.rotation.x = r.tiltX;
      rGroup.rotation.z = r.tiltZ;
      this.ringGroup = rGroup;
      tiltGroup.add(rGroup);

      const ringGeo = new THREE.RingGeometry(r.innerRadius, r.outerRadius, 144, 1);
      const ringMat = createRingMaterial(genome, this.noiseTex);
      this.ringMat = ringMat;
      const ringMesh = new THREE.Mesh(ringGeo, ringMat);
      ringMesh.rotation.x = -Math.PI * 0.5;
      ringMesh.renderOrder = 6;
      rGroup.add(ringMesh);

      rGroup.updateWorldMatrix(true, false);
      _vec3.set(0, 1, 0).applyQuaternion(rGroup.getWorldQuaternion(_quat)).normalize();
      surfaceMat.uniforms.uRingNormal.value.copy(_vec3);
      surfaceMat.uniforms.uRingCenter.value.copy(this.systemRoot.position);
      ringMat.uniforms.uPlanetCenter.value.copy(this.systemRoot.position);

      const shardRng = new SeededRNG(genome.numericSeed).fork('ring-shards');
      const shardGeo = buildProceduralRockGeometry(genome.numericSeed + 99, 2);
      const shardMat = new THREE.MeshStandardMaterial({
        color: 0xffffff,
        map: this.rockMaps.map,
        bumpMap: this.rockMaps.bumpMap,
        bumpScale: 0.024,
        roughnessMap: this.rockMaps.roughnessMap,
        roughness: 0.58,
        metalness: 0.08,
        flatShading: false,
      });
      const shards = new THREE.InstancedMesh(shardGeo, shardMat, r.shardCount);
      shards.frustumCulled = false;
      const cA = new THREE.Color(r.colorInner);
      const cB = new THREE.Color(r.colorMid);
      const cC = new THREE.Color(r.colorOuter);
      const ySpread = Math.max(0.012, (r.outerRadius - r.innerRadius) * r.thicknessRatio * 0.48);

      for (let i = 0; i < r.shardCount; i++) {
        // Place shards preferentially along the active ring bands instead of uniformly everywhere!
        const bIdx = shardRng.int(0, 3);
        const bCenter = r.bandOpacities[bIdx] > 0.05 ? r.bandPositions[bIdx] : shardRng.next();
        const bWidth = r.bandOpacities[bIdx] > 0.05 ? r.bandWidths[bIdx] * 1.4 : 0.14;
        const t = THREE.MathUtils.clamp(bCenter + shardRng.gaussian(0, bWidth * 0.65), 0.02, 0.98);
        const rad = r.innerRadius + t * (r.outerRadius - r.innerRadius);
        const theta = shardRng.range(0, Math.PI * 2);
        const y = shardRng.gaussian(0, ySpread);
        const s = shardRng.range(0.008, 0.026);
        _vec3.set(Math.cos(theta) * rad, y, Math.sin(theta) * rad);
        _quat.setFromEuler(
          new THREE.Euler(shardRng.range(0, 6.28), shardRng.range(0, 6.28), shardRng.range(0, 6.28)),
        );
        _vec3B.set(s * shardRng.range(0.7, 1.4), s * shardRng.range(0.6, 1.2), s);
        _mat4.compose(_vec3, _quat, _vec3B);
        shards.setMatrixAt(i, _mat4);
        _color.copy(t < 0.5 ? cA : cB).lerp(t < 0.5 ? cB : cC, (t % 0.5) * 2).lerp(_starColorTmp, 0.28);
        shards.setColorAt(i, _color);
      }
      shards.instanceMatrix.needsUpdate = true;
      if (shards.instanceColor) shards.instanceColor.needsUpdate = true;
      rGroup.add(shards);
      this.ringShardsMesh = shards;
    }

    // Procedural Moons (0 to 6) + optional orbiting rocky Moonlets with their own orbit lines!
    for (const m of genome.moons) {
      const pivot = new THREE.Group();
      pivot.rotation.y = m.ascendingNode;
      pivot.rotation.x = m.orbitInclination;
      this.systemRoot.add(pivot);

      const semiMajor = m.orbitRadius;
      const semiMinor = semiMajor * Math.sqrt(Math.max(0.05, 1 - m.eccentricity * m.eccentricity));
      const focalOffset = semiMajor * m.eccentricity;

      const orbitGeo = buildOrbitLineGeometry(semiMajor, m.eccentricity, 96);
      const orbitMat = new THREE.LineBasicMaterial({
        color: new THREE.Color(genome.hasAtmosphere ? genome.atmosphereInnerColor : genome.uiTheme.primary),
        transparent: true,
        opacity: 0.2,
      });
      const orbitLine = new THREE.Line(orbitGeo, orbitMat);
      orbitLine.visible = this.options.showOrbits;
      pivot.add(orbitLine);
      this.orbitLines.push(orbitLine);

      const moonGeo = buildProceduralMoonGeometry(m, this.isSoftwareGl ? 24 : 34);
      const moonBaked = bakeMoonCubeMaps(this.renderer, m, this.isSoftwareGl);
      this.moonBakedTargets.push(moonBaked);
      const moonMat = createFastMoonMaterial(m, genome, moonBaked, this.noiseTex);
      moonMat.uniforms.uParentCenter.value.copy(this.systemRoot.position);
      const moonMesh = new THREE.Mesh(moonGeo, moonMat);
      moonMesh.rotation.z = m.axialTilt;
      moonMesh.userData.moonId = m.id;
      pivot.add(moonMesh);

      if (m.hasGlow) {
        const gGeo = new THREE.SphereGeometry(m.radius * 1.24, 28, 20);
        const gMat = createMoonAtmosphereMaterial(m.glowColor, genome);
        moonMesh.add(new THREE.Mesh(gGeo, gMat));
      }

      // Optional sub-moon rocks (moonlets) orbiting the moon (tracks moon position without inheriting moon spin!)
      const moonletAnchor = new THREE.Group();
      pivot.add(moonletAnchor);
      const moonletsRuntime: MoonletRuntime[] = [];
      for (const ml of m.moonlets) {
        const mlPivot = new THREE.Group();
        mlPivot.rotation.y = ml.ascendingNode;
        mlPivot.rotation.x = ml.inclination;
        moonletAnchor.add(mlPivot);

        const mlSemiMajor = ml.orbitRadius;
        const mlSemiMinor = mlSemiMajor * Math.sqrt(Math.max(0.05, 1 - ml.eccentricity * ml.eccentricity));
        const mlFocalOffset = mlSemiMajor * ml.eccentricity;

        const mlOrbitGeo = buildOrbitLineGeometry(mlSemiMajor, ml.eccentricity, 56);
        const mlOrbitMat = new THREE.LineBasicMaterial({
          color: new THREE.Color(m.palette[2]),
          transparent: true,
          opacity: 0.22,
        });
        const mlOrbitLine = new THREE.Line(mlOrbitGeo, mlOrbitMat);
        mlOrbitLine.visible = this.options.showOrbits;
        mlPivot.add(mlOrbitLine);
        this.orbitLines.push(mlOrbitLine);

        const mlGeo = buildProceduralRockGeometry(ml.seed, 2);
        const mlRng = new SeededRNG(ml.seed);
        mlGeo.scale(
          ml.radius * mlRng.range(0.82, 1.35),
          ml.radius * mlRng.range(0.68, 1.15),
          ml.radius * mlRng.range(0.8, 1.28),
        );
        const mlMat = new THREE.MeshStandardMaterial({
          color: _color.set(ml.color).lerp(_starColorTmp, 0.24).getHex(),
          map: this.rockMaps.map,
          bumpMap: this.rockMaps.bumpMap,
          bumpScale: 0.03,
          roughnessMap: this.rockMaps.roughnessMap,
          roughness: 0.9,
          metalness: 0.06,
          flatShading: false,
        });
        const mlMesh = new THREE.Mesh(mlGeo, mlMat);
        mlPivot.add(mlMesh);

        moonletsRuntime.push({
          id: ml.id,
          radius: ml.radius,
          body: mlMesh,
          semiMajor: mlSemiMajor,
          semiMinor: mlSemiMinor,
          focalOffset: mlFocalOffset,
          eccentricity: ml.eccentricity,
          phase: ml.phase,
          speed: ml.orbitSpeed,
          spinSpeed: ml.spinSpeed,
          spinAxis: new THREE.Vector3(mlRng.range(-1, 1), mlRng.range(-1, 1), mlRng.range(-1, 1)).normalize(),
        });
      }

      this.moonRuntimes.push({
        id: m.id,
        pivot,
        body: moonMesh,
        moonletAnchor,
        moonlets: moonletsRuntime,
        mat: moonMat,
        radius: m.radius,
        semiMajor,
        semiMinor,
        focalOffset,
        eccentricity: m.eccentricity,
        phase: m.initialPhase,
        speed: m.orbitSpeed,
        spinSpeed: m.rotationSpeed,
        isTidallyLocked: m.isTidallyLocked,
        orbitLine,
      });
    }

    // Procedural Asteroid Belt & Stray Space Rocks (with organic azimuthal clumping & optional emptiness!)
    const totalRocks = genome.asteroids.rockCount + genome.asteroids.strayCount;
    if (totalRocks > 0) {
      const beltGroup = new THREE.Group();
      beltGroup.rotation.x = genome.asteroids.tiltX;
      beltGroup.rotation.z = genome.asteroids.tiltZ;
      this.beltGroup = beltGroup;
      this.systemRoot.add(beltGroup);

      const archetypes = buildRockArchetypes(genome.asteroids, genome.numericSeed);
      const astRng = new SeededRNG(genome.numericSeed).fork('asteroids-placement');
      const astColors = genome.asteroids.palette.map((hex) => new THREE.Color(hex));
      const clumpCenters = [astRng.range(0, 6.28), astRng.range(0, 6.28), astRng.range(0, 6.28)];

      interface StaticRock {
        angle: number;
        radius: number;
        yOffset: number;
        scale: THREE.Vector3;
        rot: THREE.Euler;
        isStray: boolean;
        baseScale: number;
      }
      const buckets: StaticRock[][] = archetypes.map(() => []);
      for (let i = 0; i < totalRocks; i++) {
        const isStray = i >= genome.asteroids.rockCount;
        const archIdx = astRng.int(0, archetypes.length - 1);
        const angle = !isStray && astRng.chance(0.55)
          ? clumpCenters[astRng.int(0, clumpCenters.length - 1)] + astRng.gaussian(0, 0.72)
          : astRng.range(0, Math.PI * 2);
        const radius = isStray
          ? astRng.range(genome.radius * 2.15, genome.asteroids.outerRadius * 1.18)
          : astRng.range(genome.asteroids.innerRadius, genome.asteroids.outerRadius);
        const yOffset = isStray
          ? astRng.range(-genome.asteroids.verticalSpread * 2.4, genome.asteroids.verticalSpread * 2.4)
          : astRng.gaussian(0, genome.asteroids.verticalSpread * 0.45);
        // Decoupled irregular rock scales
        const baseScale = isStray ? astRng.range(0.032, 0.14) : astRng.range(0.025, 0.125);
        buckets[archIdx].push({
          angle,
          radius,
          yOffset,
          scale: new THREE.Vector3(
            baseScale * astRng.range(0.68, 1.42),
            baseScale * astRng.range(0.58, 1.28),
            baseScale * astRng.range(0.68, 1.38),
          ),
          rot: new THREE.Euler(astRng.range(0, 6.28), astRng.range(0, 6.28), astRng.range(0, 6.28)),
          isStray,
          baseScale,
        });
      }

      const rockCandidates: Array<{
        isStray: boolean;
        radius: number;
        batchMesh: THREE.InstancedMesh;
        localPos: THREE.Vector3;
      }> = [];

      for (let b = 0; b < archetypes.length; b++) {
        const items = buckets[b];
        if (items.length === 0) {
          archetypes[b].dispose();
          continue;
        }
        const mat = new THREE.MeshStandardMaterial({
          color: 0xffffff,
          map: this.rockMaps.map,
          bumpMap: this.rockMaps.bumpMap,
          bumpScale: 0.042,
          roughnessMap: this.rockMaps.roughnessMap,
          roughness: 0.92,
          metalness: 0.08,
          flatShading: false,
        });
        const inst = new THREE.InstancedMesh(archetypes[b], mat, items.length);
        inst.frustumCulled = false;
        for (let i = 0; i < items.length; i++) {
          const it = items[i];
          const lx = Math.cos(it.angle) * it.radius;
          const lz = Math.sin(it.angle) * it.radius;
          _vec3.set(lx, it.yOffset, lz);
          _quat.setFromEuler(it.rot);
          _mat4.compose(_vec3, _quat, it.scale);
          inst.setMatrixAt(i, _mat4);
          _color.copy(astColors[i % astColors.length]).lerp(_starColorTmp, 0.24);
          _color.offsetHSL(0, 0, astRng.range(-0.08, 0.08));
          inst.setColorAt(i, _color);

          // Record notable large rocks so user can click their center icon & orbit them!
          if (it.baseScale >= 0.092) {
            rockCandidates.push({
              isStray: it.isStray,
              radius: it.baseScale * 1.15,
              batchMesh: inst,
              localPos: new THREE.Vector3(lx, it.yOffset, lz),
            });
          }
        }
        inst.instanceMatrix.needsUpdate = true;
        if (inst.instanceColor) inst.instanceColor.needsUpdate = true;
        beltGroup.add(inst);
        const batchSpeed = genome.asteroids.baseSpeed * astRng.range(0.55, 1.48) * (b % 4 === 3 ? -0.45 : 1);
        this.rockBatches.push({ mesh: inst, speed: batchSpeed });
      }

      // Keep up to 10 largest well-distributed rocks as clickable orbit targets
      rockCandidates.sort((a, b) => b.radius - a.radius);
      const maxTracked = 10;
      for (let i = 0; i < Math.min(maxTracked, rockCandidates.length); i++) {
        const rc = rockCandidates[i];
        this.trackedRocks.push({
          id: `rock-${i + 1}`,
          isStray: rc.isStray,
          radius: rc.radius,
          batchMesh: rc.batchMesh,
          localPos: rc.localPos,
        });
      }
    }

    // Realistically Scaled Comets with Fluid Rolling Curved Trails ("mercon asap / sparkler" bending with solar wind!)
    for (const met of genome.meteors) {
      const pivot = new THREE.Group();
      pivot.rotation.y = met.ascendingNode;
      pivot.rotation.x = met.inclination;
      this.systemRoot.add(pivot);
      pivot.updateWorldMatrix(true, false);
      const invPivotQuat = pivot.getWorldQuaternion(new THREE.Quaternion()).invert();

      const semiMajor = met.semiMajor;
      const semiMinor = semiMajor * Math.sqrt(Math.max(0.05, 1 - met.eccentricity * met.eccentricity));
      const focalOffset = semiMajor * met.eccentricity;

      const orbitGeo = buildOrbitLineGeometry(semiMajor, met.eccentricity, 96);
      const orbitMat = new THREE.LineBasicMaterial({
        color: new THREE.Color(met.ionColor),
        transparent: true,
        opacity: 0.13,
      });
      const orbitLine = new THREE.Line(orbitGeo, orbitMat);
      orbitLine.visible = this.options.showOrbits;
      pivot.add(orbitLine);
      this.orbitLines.push(orbitLine);

      const group = new THREE.Group();
      pivot.add(group);

      // Tiny rocky-icy comet nucleus lit naturally by starlight (no oversized glowing orb!)
      const rockGeo = buildProceduralRockGeometry(met.seed, 2);
      rockGeo.scale(met.size, met.size * 0.82, met.size * 1.15);
      const rockMat = new THREE.MeshStandardMaterial({
        color: _color.set(met.coreColor).lerp(_starColorTmp, 0.3).getHex(),
        map: this.rockMaps.map,
        bumpMap: this.rockMaps.bumpMap,
        bumpScale: 0.032,
        roughnessMap: this.rockMaps.roughnessMap,
        emissive: met.ionColor,
        emissiveIntensity: 0.22,
        roughness: 0.72,
        metalness: 0.12,
        flatShading: false,
      });
      const rockMesh = new THREE.Mesh(rockGeo, rockMat);
      group.add(rockMesh);

      // Delicate realistic Coma sprites (dramatically smaller & softer than moons!)
      const comaBaseOpacity = THREE.MathUtils.clamp(0.42 * met.comaBrightness, 0.18, 0.56);
      const comaMat = new THREE.SpriteMaterial({
        map: this.sharedGlowTex,
        color: _color.set(met.coreColor).lerp(_starColorTmp, 0.32).getHex(),
        transparent: true,
        opacity: comaBaseOpacity,
        blending: THREE.AdditiveBlending,
        depthWrite: false,
      });
      const comaSprite = new THREE.Sprite(comaMat);
      comaSprite.scale.set(met.comaSize, met.comaSize, 1);
      comaSprite.renderOrder = 7;
      group.add(comaSprite);

      const comaOuterBaseOpacity = THREE.MathUtils.clamp(0.2 * met.comaBrightness, 0.08, 0.32);
      const comaOuterMat = new THREE.SpriteMaterial({
        map: this.sharedGlowTex,
        color: _color.set(met.ionColor).lerp(_starColorTmp, 0.2).getHex(),
        transparent: true,
        opacity: comaOuterBaseOpacity,
        blending: THREE.AdditiveBlending,
        depthWrite: false,
      });
      const comaOuter = new THREE.Sprite(comaOuterMat);
      comaOuter.scale.set(met.comaSize * 1.65, met.comaSize * 1.65, 1);
      comaOuter.renderOrder = 6;
      group.add(comaOuter);

      // Dynamic billboarded rolling trail ribbons in pivot space (bend organically along orbital path & solar wind!)
      const createTrailRibbonGeo = () => {
        const vertCount = (COMET_TRAIL_SEGS + 1) * 2;
        const pos = new Float32Array(vertCount * 3);
        const uv = new Float32Array(vertCount * 2);
        const indices: number[] = [];
        for (let i = 0; i <= COMET_TRAIL_SEGS; i++) {
          const t = i / COMET_TRAIL_SEGS;
          uv[i * 4] = t;
          uv[i * 4 + 1] = 0;
          uv[i * 4 + 2] = t;
          uv[i * 4 + 3] = 1;
          if (i < COMET_TRAIL_SEGS) {
            const a = i * 2;
            indices.push(a, a + 1, a + 2, a + 2, a + 1, a + 3);
          }
        }
        const geo = new THREE.BufferGeometry();
        geo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
        geo.setAttribute('uv', new THREE.BufferAttribute(uv, 2));
        geo.setIndex(indices);
        return geo;
      };

      const ionGeo = createTrailRibbonGeo();
      const ionMat = createCometTrailMaterial(
        met.ionColor,
        genome.lighting.starColor,
        true,
        met.ionOpacity,
        met.comaBrightness,
        this.noiseTex,
      );
      const ionMesh = new THREE.Mesh(ionGeo, ionMat);
      ionMesh.frustumCulled = false;
      ionMesh.renderOrder = 6;
      pivot.add(ionMesh);

      const dustGeo = createTrailRibbonGeo();
      const dustMat = createCometTrailMaterial(
        met.dustColor,
        genome.lighting.starColor,
        false,
        met.dustOpacity,
        met.comaBrightness * 0.9,
        this.noiseTex,
      );
      const dustMesh = new THREE.Mesh(dustGeo, dustMat);
      dustMesh.frustumCulled = false;
      dustMesh.renderOrder = 5;
      pivot.add(dustMesh);

      // Subtle trailing icy dust specks riding the rolling dust trail points
      const sparkPositions = new Float32Array(COMET_TRAIL_SEGS * 3);
      const sparkGeo = new THREE.BufferGeometry();
      sparkGeo.setAttribute('position', new THREE.BufferAttribute(sparkPositions, 3));
      const sparkBaseOpacity = THREE.MathUtils.clamp(met.dustOpacity * 0.85, 0.14, 0.42);
      const sparkMat = new THREE.PointsMaterial({
        size: 0.055,
        map: this.sharedGlowTex,
        color: _color.set(met.dustColor).lerp(_starColorTmp, 0.45).getHex(),
        transparent: true,
        opacity: sparkBaseOpacity,
        blending: THREE.AdditiveBlending,
        depthWrite: false,
      });
      const sparkPts = new THREE.Points(sparkGeo, sparkMat);
      sparkPts.frustumCulled = false;
      sparkPts.renderOrder = 7;
      pivot.add(sparkPts);

      // Seed initial gracefully curved trail history immediately at load!
      const E0 = kepler3(met.eccentricity, met.phase);
      const signV0 = met.speed >= 0 ? 1 : -1;
      const antiSunLocal = new THREE.Vector3().copy(this.lightDirWorld).negate().applyQuaternion(invPivotQuat).normalize();
      const ionPts: THREE.Vector3[] = [];
      const dustPts: THREE.Vector3[] = [];
      for (let i = 0; i <= COMET_TRAIL_SEGS; i++) {
        const f = i / COMET_TRAIL_SEGS;
        const histPhase = met.phase - met.speed * f * 1.45;
        const Eh = kepler3(met.eccentricity, histPhase);
        const hx = Math.cos(Eh) * semiMajor - focalOffset;
        const hz = Math.sin(Eh) * semiMinor;
        // Blend orbital path history with progressive anti-solar wind push (more curve for dust, tighter for ion!)
        ionPts.push(
          new THREE.Vector3(
            hx + antiSunLocal.x * met.ionTailLength * f * 0.82,
            antiSunLocal.y * met.ionTailLength * f * 0.82,
            hz + antiSunLocal.z * met.ionTailLength * f * 0.82,
          ),
        );
        const backDrift = (met.tailCurve * 0.3 + 0.12) * f * f;
        dustPts.push(
          new THREE.Vector3(
            hx + antiSunLocal.x * met.dustTailLength * f * 0.56 + Math.sin(E0) * semiMajor * signV0 * backDrift * 0.04,
            antiSunLocal.y * met.dustTailLength * f * 0.56,
            hz + antiSunLocal.z * met.dustTailLength * f * 0.56 - Math.cos(E0) * semiMinor * signV0 * backDrift * 0.04,
          ),
        );
      }

      const spinAxis = new THREE.Vector3(
        Math.sin(met.seed * 0.1),
        Math.cos(met.seed * 0.2),
        Math.sin(met.seed * 0.3),
      ).normalize();

      this.cometRuntimes.push({
        group,
        rock: rockMesh,
        comaMat,
        comaOuterMat,
        comaBaseOpacity,
        comaOuterBaseOpacity,
        ionGeo,
        dustGeo,
        ionMat,
        dustMat,
        ionPts,
        dustPts,
        ionTailLength: met.ionTailLength,
        dustTailLength: met.dustTailLength,
        ionHalfWidth: met.size * 1.9 + 0.014,
        dustHalfWidth: met.size * 3.1 + 0.022,
        trailAccum: 0,
        sparkGeo,
        sparkPts,
        sparkMat,
        sparkBaseOpacity,
        pivot,
        invPivotQuat,
        semiMajor,
        semiMinor,
        focalOffset,
        eccentricity: met.eccentricity,
        phase: met.phase,
        speed: met.speed,
        orbitLine,
        spinAxis,
        seed: met.seed,
      });
    }

    this.rebuildFocusTargets(genome);
    this.cameraMode = 'orbit';
    this.controls.enabled = true;
    this.focusId = 'planet';
    this.lastOrbitFocusId = 'planet';
    this.freeVel.set(0, 0, 0);
    this.onCameraModeChange?.('orbit');

    this.updateDynamics(0);
    // Safe close-up inspection distance outside clouds & near-clip plane (zero surface penetration!)
    this.controls.minDistance = this.getPlanetMinSafeDistance(genome);
    this.controls.maxDistance = Math.max(56, genome.asteroids.outerRadius * 3.2);
    this.framePlanet(genome);
    if (this.isSoftwareGl) {
      this.controls.target.copy(this.desiredTarget);
      this.camera.position.copy(this.desiredCamPos);
      this.transitionActive = false;
    }
  }

  private rebuildFocusTargets(g: PlanetGenome): void {
    const rawType = g.classification.replace(/^Dunia\s+/i, '').toLowerCase();
    const diameterKm = (g.radiusKm * 2).toLocaleString('id-ID');
    const massText = g.massEarth.toLocaleString('id-ID', {
      maximumFractionDigits: g.massEarth >= 10 ? 0 : g.massEarth >= 1 ? 1 : 2,
    });
    const ageText = g.ageGyr.toLocaleString('id-ID', {
      minimumFractionDigits: 1,
      maximumFractionDigits: 1,
    });
    const list: FocusTargetInfo[] = [
      {
        id: 'planet',
        kind: 'planet',
        name: g.name,
        description: `Planet ${rawType} yang memiliki diameter ${diameterKm} km atau setara dengan ${massText} kali massa Bumi dengan umur sekitar ${ageText} miliar tahun.`,
        radius: g.radius,
      },
    ];

    for (const m of g.moons) {
      const mDiam = (m.radiusKm * 2).toLocaleString('id-ID');
      const extraRocks = m.moonlets.length > 0 ? ` dan memiliki ${m.moonlets.length} batuan orbit` : '';
      list.push({
        id: m.id,
        kind: 'moon',
        name: m.name,
        description: `Bulan ${m.surfaceTypeLabel.toLowerCase()} berdiameter ${mDiam} km yang mengorbit ${g.name}${extraRocks}.`,
        radius: m.radius,
      });

      m.moonlets.forEach((ml, idx) => {
        const approxKm = Math.max(1, Math.round((ml.radius / Math.max(0.05, m.radius)) * m.radiusKm * 2));
        list.push({
          id: ml.id,
          kind: 'moonlet',
          name: `${m.name} B${idx + 1}`,
          description: `Batuan alami berdiameter sekitar ${approxKm.toLocaleString('id-ID')} km yang mengorbit bulan ${m.name}.`,
          radius: ml.radius,
        });
      });
    }

    let strayIdx = 1;
    let beltIdx = 1;
    for (const r of this.trackedRocks) {
      const approxKm = Math.max(1, Math.round((r.radius / Math.max(0.2, g.radius)) * g.radiusKm * 2));
      const name = r.isStray ? `Batu Liar ${strayIdx++}` : `Batuan Sabuk ${beltIdx++}`;
      const desc = r.isStray
        ? `Batuan pengembara berdiameter sekitar ${approxKm.toLocaleString('id-ID')} km yang melayang di sekitar ${g.name}.`
        : `Batuan sabuk asteroid berdiameter sekitar ${approxKm.toLocaleString('id-ID')} km yang mengorbit ${g.name}.`;
      list.push({
        id: r.id,
        kind: 'rock',
        name,
        description: desc,
        radius: r.radius,
      });
    }

    this.focusTargets = list;
  }

  private updateDynamics(dt: number): void {
    const g = this.currentGenome;
    if (!g) return;
    const scaledDt = dt * this.options.timeScale;
    this.simTime += scaledDt;

    // Continuous non-periodic Simplex random-walk drift (never loops or zig-zags!)
    const wx = this.wanderNoise2D(this.simTime * 0.047, 1.3);
    const wy = this.wanderNoise2D(this.simTime * 0.041, 7.9);
    const wz = this.wanderNoise2D(this.simTime * 0.053, 17.4);
    const ww = 0.5 + 0.5 * this.wanderNoise2D(this.simTime * 0.069, 29.1);
    this.wanderVec.x += wx * scaledDt * 0.65;
    this.wanderVec.y += wy * scaledDt * 0.52;
    this.wanderVec.z += wz * scaledDt * 0.65;
    this.wanderVec.w = ww;

    // Independent algorithmic spin axes + subtle non-periodic magnetic aurora drift
    if (this.planetMesh) {
      this.planetMesh.rotateOnAxis(this.planetSpinAxis, g.rotationSpeed * scaledDt);
    }
    if (this.cloudMesh) {
      this.cloudMesh.rotateOnAxis(this.cloudSpinAxis, (g.rotationSpeed + g.cloudSpeed) * scaledDt);
    }
    if (this.cloudMesh2) {
      this.cloudMesh2.rotateOnAxis(this.cloudSpinAxis2, (g.rotationSpeed + g.cloudSpeed2) * scaledDt);
    }
    if (this.auroraHolder && g.aurora) {
      this.auroraHolder.rotation.y += (g.auroraSpinSpeed + wx * 0.018) * scaledDt;
      this.auroraHolder.rotation.x = g.aurora.tiltX + wy * 0.045;
    }
    if (this.auroraSecHolder && g.aurora) {
      this.auroraSecHolder.rotation.y -= (g.auroraSpinSpeed * 0.72 + wz * 0.016) * scaledDt;
      this.auroraSecHolder.rotation.z = g.aurora.secTiltZ + wx * 0.04;
    }
    if (this.planetSurfaceMat && this.planetMesh) {
      this.planetSurfaceMat.uniforms.uTime.value = this.simTime;
      this.planetSurfaceMat.uniforms.uWander.value.copy(this.wanderVec);

      const dist = this.camera.position.distanceTo(this.systemRoot.position);
      const minSafe = this.getPlanetMinSafeDistance(g);
      const detailStrength = THREE.MathUtils.clamp(
        (g.radius * 3.6 - dist) / Math.max(0.5, g.radius * 3.6 - minSafe),
        0,
        1,
      );
      this.planetSurfaceMat.uniforms.uDetailStrength.value = detailStrength;
      if (this.cloudMesh) {
        _quat.copy(this.cloudMesh.quaternion).invert().multiply(this.planetMesh.quaternion);
        _mat4B.makeRotationFromQuaternion(_quat);
        _mat3.setFromMatrix4(_mat4B);
        this.planetSurfaceMat.uniforms.uCloudRelMat.value.copy(_mat3);
      }
      if (detailStrength > 0.01) {
        this.planetMesh.getWorldQuaternion(_quatB).invert();
        _vec3
          .copy(this.camera.position)
          .sub(this.systemRoot.position)
          .applyQuaternion(_quatB)
          .normalize();
        this.planetSurfaceMat.uniforms.uFocusDir.value.copy(_vec3);
      }
    }
    if (this.cloudMat) {
      this.cloudMat.uniforms.uTime.value = this.simTime;
      this.cloudMat.uniforms.uWander.value.copy(this.wanderVec);
    }
    if (this.cloudMat2) {
      this.cloudMat2.uniforms.uTime.value = this.simTime;
      this.cloudMat2.uniforms.uWander.value.copy(this.wanderVec);
    }
    if (this.atmoMat) {
      this.atmoMat.uniforms.uTime.value = this.simTime;
      this.atmoMat.uniforms.uWander.value.copy(this.wanderVec);
    }
    if (this.auroraMat) {
      this.auroraMat.uniforms.uTime.value = this.simTime;
      this.auroraMat.uniforms.uWander.value.copy(this.wanderVec);
    }
    if (this.auroraSecMat) {
      this.auroraSecMat.uniforms.uTime.value = this.simTime;
      this.auroraSecMat.uniforms.uWander.value.copy(this.wanderVec);
    }
    if (this.ringShardsMesh && g.rings) {
      this.ringShardsMesh.rotation.y += g.rings.orbitSpeed * scaledDt;
    }
    if (this.ringGroup && g.rings) {
      this.ringGroup.rotation.y += g.ringWobbleSpeed * scaledDt * 0.25;
    }

    for (const m of this.moonRuntimes) {
      m.phase += m.speed * scaledDt;
      const E = kepler3(m.eccentricity, m.phase);
      const mx = Math.cos(E) * m.semiMajor - m.focalOffset;
      const mz = Math.sin(E) * m.semiMinor;
      m.body.position.set(mx, 0, mz);
      m.moonletAnchor.position.set(mx, 0, mz);
      if (m.isTidallyLocked) {
        m.body.rotation.y = -E;
      } else {
        m.body.rotation.y += m.spinSpeed * scaledDt;
      }

      // Animate optional sub-moon rocks (moonlets) at their own independent Keplerian speeds!
      for (const ml of m.moonlets) {
        ml.phase += ml.speed * scaledDt;
        const Em = kepler3(ml.eccentricity, ml.phase);
        ml.body.position.set(
          Math.cos(Em) * ml.semiMajor - ml.focalOffset,
          0,
          Math.sin(Em) * ml.semiMinor,
        );
        ml.body.rotateOnAxis(ml.spinAxis, ml.spinSpeed * scaledDt);
      }

      if (this.focusId === m.id) {
        m.body.getWorldPosition(_targetPos);
        const moonDist = this.camera.position.distanceTo(_targetPos);
        const mDetail = THREE.MathUtils.clamp((m.radius * 6.5 - moonDist) / (m.radius * 4.5), 0, 1);
        m.mat.uniforms.uDetailStrength.value = mDetail;
        if (mDetail > 0.01) {
          m.body.getWorldQuaternion(_quat).invert();
          _vec3.copy(this.camera.position).sub(_targetPos).applyQuaternion(_quat).normalize();
          m.mat.uniforms.uFocusDir.value.copy(_vec3);
        }
      } else if (m.mat.uniforms.uDetailStrength.value !== 0) {
        m.mat.uniforms.uDetailStrength.value = 0;
      }
    }

    // Pure GPU batch rotation (zero CPU matrix rebuilds per frame!)
    for (const batch of this.rockBatches) {
      batch.mesh.rotation.y += batch.speed * scaledDt;
    }

    // Helper: update billboarded ribbon vertices directly into BufferAttribute (zero allocations!)
    const writeBillboardRibbon = (
      geo: THREE.BufferGeometry,
      pts: THREE.Vector3[],
      halfWidth: number,
      camPosLocal: THREE.Vector3,
    ) => {
      const posAttr = geo.getAttribute('position') as THREE.BufferAttribute;
      const arr = posAttr.array as Float32Array;
      for (let i = 0; i <= COMET_TRAIL_SEGS; i++) {
        const cur = pts[i];
        const prev = i > 0 ? pts[i - 1] : cur;
        const next = i < COMET_TRAIL_SEGS ? pts[i + 1] : cur;
        _vec3C.subVectors(next, prev);
        if (_vec3C.lengthSq() < 1e-8) _vec3C.set(0, 0, 1);
        else _vec3C.normalize();
        _vec3D.subVectors(camPosLocal, cur).normalize();
        _vec3E.crossVectors(_vec3C, _vec3D);
        if (_vec3E.lengthSq() < 1e-8) _vec3E.set(0, 1, 0);
        else _vec3E.normalize();
        const t = i / COMET_TRAIL_SEGS;
        const w = halfWidth * (0.28 + t * 2.15) * (1.0 - t * 0.22);
        const idx = i * 6;
        arr[idx] = cur.x - _vec3E.x * w;
        arr[idx + 1] = cur.y - _vec3E.y * w;
        arr[idx + 2] = cur.z - _vec3E.z * w;
        arr[idx + 3] = cur.x + _vec3E.x * w;
        arr[idx + 4] = cur.y + _vec3E.y * w;
        arr[idx + 5] = cur.z + _vec3E.z * w;
      }
      posAttr.needsUpdate = true;
    };

    for (const met of this.cometRuntimes) {
      met.phase += met.speed * scaledDt;
      const E = kepler3(met.eccentricity, met.phase);
      const px = Math.cos(E) * met.semiMajor - met.focalOffset;
      const pz = Math.sin(E) * met.semiMinor;
      met.group.position.set(px, 0, pz);

      // Live anti-solar wind vector in comet pivot local space + gentle solar-wind gust flutter
      _vec3B.copy(this.lightDirWorld).negate().applyQuaternion(met.invPivotQuat).normalize();
      const gust = this.wanderNoise2D(this.simTime * 0.34 + met.phase * 0.3, met.eccentricity * 9.0) * 0.055;
      _vec3B.x += gust;
      _vec3B.y += gust * 0.65;
      _vec3B.normalize();

      // Dynamic rolling sparkler/smoke history update:
      // Head always locked to comet nucleus; older points shift back along history & drift gently outward by solar wind!
      met.ionPts[0].set(px, 0, pz);
      met.dustPts[0].set(px, 0, pz);
      if (scaledDt > 0) {
        const ionWind = (0.36 + met.ionTailLength * 0.22) * scaledDt;
        const dustWind = (0.14 + met.dustTailLength * 0.09) * scaledDt;
        for (let i = 1; i <= COMET_TRAIL_SEGS; i++) {
          const f = i / COMET_TRAIL_SEGS;
          const gustI = this.wanderNoise2D(this.simTime * 0.55 - f * 2.2, met.seed * 0.001 + i * 0.13) * 0.03 * f;
          met.ionPts[i].addScaledVector(_vec3B, ionWind * (0.45 + 0.9 * f));
          met.ionPts[i].y += gustI * scaledDt * 1.4;
          met.dustPts[i].addScaledVector(_vec3B, dustWind * (0.32 + 0.72 * f));
          met.dustPts[i].y += gustI * scaledDt * 0.85;
        }
        met.trailAccum += scaledDt;
        if (met.trailAccum >= 0.055) {
          met.trailAccum = 0;
          for (let i = COMET_TRAIL_SEGS; i >= 1; i--) {
            met.ionPts[i].copy(met.ionPts[i - 1]);
            met.dustPts[i].copy(met.dustPts[i - 1]);
          }
        }
        // Keep total trail smoothly clamped so pauses/tab switches never stretch infinitely
        const maxIonSeg = (met.ionTailLength / COMET_TRAIL_SEGS) * 1.15;
        const maxDustSeg = (met.dustTailLength / COMET_TRAIL_SEGS) * 1.15;
        for (let i = 1; i <= COMET_TRAIL_SEGS; i++) {
          _vec3.subVectors(met.ionPts[i], met.ionPts[i - 1]);
          const dI = _vec3.length();
          if (dI > maxIonSeg) met.ionPts[i].copy(met.ionPts[i - 1]).addScaledVector(_vec3, maxIonSeg / dI);
          _vec3.subVectors(met.dustPts[i], met.dustPts[i - 1]);
          const dD = _vec3.length();
          if (dD > maxDustSeg) met.dustPts[i].copy(met.dustPts[i - 1]).addScaledVector(_vec3, maxDustSeg / dD);
        }
      }

      // Compute camera in comet pivot local space for view-aligned soft ribbons
      _camLocal.copy(this.camera.position).sub(this.systemRoot.position).applyQuaternion(met.invPivotQuat);
      writeBillboardRibbon(met.ionGeo, met.ionPts, met.ionHalfWidth, _camLocal);
      writeBillboardRibbon(met.dustGeo, met.dustPts, met.dustHalfWidth, _camLocal);

      // Update trailing icy dust specks riding the rolling dust curve
      const spAttr = met.sparkGeo.getAttribute('position') as THREE.BufferAttribute;
      const spArr = spAttr.array as Float32Array;
      for (let i = 0; i < COMET_TRAIL_SEGS; i++) {
        const pt = met.dustPts[i + 1];
        spArr[i * 3] = pt.x;
        spArr[i * 3 + 1] = pt.y;
        spArr[i * 3 + 2] = pt.z;
      }
      spAttr.needsUpdate = true;

      // Dynamic solar heating & camera distance attenuation for coma/sparkles
      const rEll = Math.hypot(px, pz);
      const rMin = met.semiMajor * (1 - met.eccentricity);
      const rSpan = Math.max(0.25, 2 * met.semiMajor * met.eccentricity);
      const solarHeat = THREE.MathUtils.clamp(0.76 + 0.52 * (1 - (rEll - rMin) / rSpan), 0.72, 1.32);

      met.group.getWorldPosition(_targetPos);
      const metCamDist = this.camera.position.distanceTo(_targetPos);
      const metDistFade = 1.0 - THREE.MathUtils.smoothstep(metCamDist, 14, 58) * 0.62;
      met.comaMat.opacity = met.comaBaseOpacity * solarHeat * metDistFade;
      met.comaOuterMat.opacity = met.comaOuterBaseOpacity * solarHeat * metDistFade;
      met.sparkMat.opacity = met.sparkBaseOpacity * solarHeat * metDistFade;

      met.rock.rotateOnAxis(met.spinAxis, scaledDt * 0.65);
      met.ionMat.uniforms.uTime.value = this.simTime;
      met.ionMat.uniforms.uSolarHeat.value = solarHeat;
      met.dustMat.uniforms.uTime.value = this.simTime;
      met.dustMat.uniforms.uSolarHeat.value = solarHeat;
    }

    if (this.cameraMode === 'orbit') {
      if (this.options.autoRotate && !this.transitionActive && this.focusId === 'planet') {
        const angle = 0.045 * scaledDt;
        _vec3C.copy(this.camera.position).sub(this.controls.target);
        _vec3C.applyAxisAngle(_up, angle);
        this.camera.position.copy(this.controls.target).add(_vec3C);
      }

      if (this.transitionActive) {
        if (this.focusId !== 'planet' && this.focusId !== 'system') {
          const res = this.getObjectWorldPosAndRadius(this.focusId, _targetPos);
          if (res.found) {
            _vec3.copy(_targetPos).sub(this.desiredTarget);
            this.desiredTarget.copy(_targetPos);
            this.desiredCamPos.add(_vec3);
          }
        }
        damp3(this.camera.position, this.desiredCamPos, 0.24, dt);
        damp3(this.controls.target, this.desiredTarget, 0.24, dt);
        if (this.camera.position.distanceTo(this.desiredCamPos) < 0.04) {
          this.transitionActive = false;
        }
      } else if (this.focusId !== 'planet' && this.focusId !== 'system') {
        const res = this.getObjectWorldPosAndRadius(this.focusId, _targetPos);
        if (res.found) {
          _vec3.copy(_targetPos).sub(this.controls.target);
          this.controls.target.addScaledVector(_vec3, Math.min(1, dt * 8));
          this.camera.position.addScaledVector(_vec3, Math.min(1, dt * 8));
        }
      }
    }

    // Parallax scrolling layers: deep sky barely shifts, companion flares & galaxies drift softly, near dust flows faster!
    if (this.skyMesh) {
      this.skyMesh.position.copy(this.camera.position).multiplyScalar(0.92);
    }
    if (this.starCoronaGroup) {
      this.starCoronaGroup.position.copy(this.camera.position).multiplyScalar(0.88);
    }
    if (this.starPoints) {
      this.starPoints.position.copy(this.camera.position).multiplyScalar(0.75);
      this.starPoints.rotation.y += 0.0002 * scaledDt;
    }
    if (this.distantGroup) {
      this.distantGroup.position.copy(this.camera.position).multiplyScalar(0.55);
      this.distantGroup.rotation.y += 0.00022 * scaledDt;
    }
    for (const galMat of this.galaxyMats) {
      galMat.uniforms.uTime.value = this.simTime;
      galMat.uniforms.uWander.value.copy(this.wanderVec);
    }
    const camDist = this.camera.position.distanceTo(this.systemRoot.position);
    if (this.cosmicDustPoints) {
      // Organic non-repeating 3-axis cosmic dust drift driven by Simplex wander + distance attenuation
      this.cosmicDustPoints.rotation.y += (0.006 + wx * 0.01) * scaledDt;
      this.cosmicDustPoints.rotation.x += (0.002 + wy * 0.008) * scaledDt;
      this.cosmicDustPoints.rotation.z += wz * 0.006 * scaledDt;
      const dMat = this.cosmicDustPoints.material as THREE.PointsMaterial;
      dMat.opacity = 0.28 * (1.0 - THREE.MathUtils.smoothstep(camDist, 16, 68) * 0.6);
    }

    const zoomProximity = THREE.MathUtils.clamp(
      1 - (camDist - g.radius * 1.2) / Math.max(8, this.controls.maxDistance * 0.45),
      0,
      1,
    );
    this.audio.updateSpatial(zoomProximity, this.options.timeScale);
  }

  captureSnapshot(): string | null {
    try {
      if (this.composer && !this.isSoftwareGl) {
        this.composer.render();
      } else {
        this.renderer.render(this.scene, this.camera);
      }
      return this.renderer.domElement.toDataURL('image/png');
    } catch {
      return null;
    }
  }

  private afterDraw(cb: () => void): void {
    const gl = this.renderer.getContext() as WebGL2RenderingContext;
    if (!gl || typeof gl.fenceSync !== 'function') {
      this.frameId = window.setTimeout(cb, 80);
      return;
    }
    const sync = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0);
    gl.flush();
    const poll = () => {
      if (this.disposed) {
        if (sync) gl.deleteSync(sync);
        return;
      }
      const state = sync ? gl.getSyncParameter(sync, gl.SYNC_STATUS) : gl.SIGNALED;
      if (state === gl.UNSIGNALED) {
        this.frameId = window.setTimeout(poll, 6);
      } else {
        if (sync) gl.deleteSync(sync);
        this.frameId = window.setTimeout(cb, 80);
      }
    };
    this.frameId = window.setTimeout(poll, 6);
  }

  private updateFreeCamera(dt: number): void {
    this.freeEuler.set(this.freePitch, this.freeYaw, 0, 'YXZ');
    this.camera.quaternion.setFromEuler(this.freeEuler);

    this.camera.getWorldDirection(this.freeFwd);
    this.freeRight.crossVectors(this.freeFwd, _up);
    if (this.freeRight.lengthSq() < 1e-6) this.freeRight.set(1, 0, 0);
    else this.freeRight.normalize();

    this.freeMove.set(0, 0, 0);
    if (this.pressedKeys.has('KeyW') || this.pressedKeys.has('ArrowUp')) this.freeMove.add(this.freeFwd);
    if (this.pressedKeys.has('KeyS') || this.pressedKeys.has('ArrowDown')) this.freeMove.sub(this.freeFwd);
    if (this.pressedKeys.has('KeyD') || this.pressedKeys.has('ArrowRight')) this.freeMove.add(this.freeRight);
    if (this.pressedKeys.has('KeyA') || this.pressedKeys.has('ArrowLeft')) this.freeMove.sub(this.freeRight);
    if (this.pressedKeys.has('Space') || this.pressedKeys.has('KeyE')) this.freeMove.y += 1;
    if (this.pressedKeys.has('KeyC') || this.pressedKeys.has('KeyQ') || this.pressedKeys.has('ControlLeft')) {
      this.freeMove.y -= 1;
    }

    const boost = this.pressedKeys.has('ShiftLeft') || this.pressedKeys.has('ShiftRight') ? 2.6 : 1.0;
    const distFromCenter = this.camera.position.distanceTo(this.systemRoot.position);
    const adaptiveSpeed = THREE.MathUtils.clamp(distFromCenter * 0.45, 1.4, 24.0) * boost;

    if (this.freeMove.lengthSq() > 0) {
      this.freeMove.normalize().multiplyScalar(adaptiveSpeed * dt * 5.2);
      this.freeVel.add(this.freeMove);
    }

    this.camera.position.addScaledVector(this.freeVel, dt);
    const damp = Math.exp(-dt * 4.8);
    this.freeVel.multiplyScalar(damp);
    if (this.freeVel.lengthSq() < 1e-6) this.freeVel.set(0, 0, 0);

    // Prevent getting lost way outside sky dome bounds while still allowing huge free exploration
    const maxFreeDist = 185;
    _vec3.copy(this.camera.position).sub(this.systemRoot.position);
    const dSq = _vec3.lengthSq();
    if (dSq > maxFreeDist * maxFreeDist) {
      _vec3.multiplyScalar(maxFreeDist / Math.sqrt(dSq));
      this.camera.position.copy(this.systemRoot.position).add(_vec3);
      this.freeVel.multiplyScalar(0.5);
    }
  }

  private emitProjectedTargets(): void {
    const cb = this.onProjectedTargets;
    if (!cb || this.focusTargets.length === 0) return;

    const width = Math.max(this.container.clientWidth, 1);
    const height = Math.max(this.container.clientHeight, 1);
    const halfW = width * 0.5;
    const halfH = height * 0.5;
    const pad = 28;

    const out = this.projectedScratch;
    if (out.length !== this.focusTargets.length) {
      out.length = 0;
      for (const ft of this.focusTargets) {
        out.push({ id: ft.id, x: 0, y: 0, visible: false, dist: 0 });
      }
    }

    for (let i = 0; i < this.focusTargets.length; i++) {
      const ft = this.focusTargets[i];
      const slot = out[i];
      const res = this.getObjectWorldPosAndRadius(ft.id, this.projVec);
      if (!res.found) {
        slot.visible = false;
        continue;
      }
      const dist = this.camera.position.distanceTo(this.projVec);
      this.projVec.project(this.camera);
      const sx = this.projVec.x * halfW + halfW;
      const sy = -this.projVec.y * halfH + halfH;
      const inFront = this.projVec.z >= -1 && this.projVec.z <= 1;
      const inBounds = sx >= -pad && sx <= width + pad && sy >= -pad && sy <= height + pad;
      slot.id = ft.id;
      slot.x = sx;
      slot.y = sy;
      slot.dist = dist;
      slot.visible = inFront && inBounds;
    }

    cb(out);
  }

  private startLoop(): void {
    const tick = () => {
      if (this.disposed) return;
      const now = performance.now();
      const dt = Math.min((now - this.lastTime) / 1000, 0.05);
      this.lastTime = now;

      this.updateDynamics(dt);
      if (this.cameraMode === 'free') {
        this.updateFreeCamera(dt);
      } else {
        this.controls.update();
      }
      this.enforceCameraCollision();
      if (this.composer && !this.isSoftwareGl) {
        this.composer.render();
      } else {
        this.renderer.render(this.scene, this.camera);
      }
      this.emitProjectedTargets();

      if (this.isSoftwareGl) {
        this.afterDraw(tick);
      } else {
        this.frameId = requestAnimationFrame(tick);
      }
    };
    this.frameId = requestAnimationFrame(tick);
  }

  private disposeObject(obj: THREE.Object3D): void {
    obj.traverse((child) => {
      const mesh = child as THREE.Mesh;
      if (mesh.geometry) {
        mesh.geometry.dispose();
      }
      const mat = mesh.material as THREE.Material | THREE.Material[] | undefined;
      if (Array.isArray(mat)) {
        mat.forEach((m) => m.dispose());
      } else if (mat) {
        mat.dispose();
      }
    });
  }

  private clearSystem(): void {
    this.disposeObject(this.systemRoot);
    while (this.systemRoot.children.length > 0) {
      this.systemRoot.remove(this.systemRoot.children[0]);
    }
    if (this.bakedTextures) {
      this.bakedTextures.dispose();
      this.bakedTextures = null;
    }
    if (this.rockMaps) {
      this.rockMaps.dispose();
      this.rockMaps = null;
    }
    for (const mb of this.moonBakedTargets) {
      mb.dispose();
    }
    this.moonBakedTargets = [];
    if (this.skyTarget) {
      this.skyTarget.dispose();
      this.skyTarget = null;
    }
    this.galaxyMats = [];
    if (this.skyMesh) {
      this.disposeObject(this.skyMesh);
      this.scene.remove(this.skyMesh);
      this.skyMesh = null;
    }
    if (this.starCoronaGroup) {
      this.disposeObject(this.starCoronaGroup);
      this.scene.remove(this.starCoronaGroup);
      this.starCoronaGroup = null;
    }
    if (this.starPoints) {
      this.disposeObject(this.starPoints);
      this.scene.remove(this.starPoints);
      this.starPoints = null;
    }
    if (this.distantGroup) {
      this.disposeObject(this.distantGroup);
      this.scene.remove(this.distantGroup);
      this.distantGroup = null;
    }
    if (this.cosmicDustPoints) {
      this.disposeObject(this.cosmicDustPoints);
      this.scene.remove(this.cosmicDustPoints);
      this.cosmicDustPoints = null;
    }
    this.planetTiltGroup = null;
    this.planetMesh = null;
    this.cloudMesh = null;
    this.cloudMesh2 = null;
    this.auroraHolder = null;
    this.auroraSecHolder = null;
    this.ringGroup = null;
    this.ringShardsMesh = null;
    this.planetSurfaceMat = null;
    this.cloudMat = null;
    this.cloudMat2 = null;
    this.atmoMat = null;
    this.auroraMat = null;
    this.auroraSecMat = null;
    this.ringMat = null;
    this.beltGroup = null;
    this.rockBatches = [];
    this.trackedRocks = [];
    this.focusTargets = [];
    this.moonRuntimes = [];
    this.cometRuntimes = [];
    this.orbitLines = [];
  }

  dispose(): void {
    this.disposed = true;
    cancelAnimationFrame(this.frameId);
    window.clearTimeout(this.frameId);
    this.resizeObserver.disconnect();
    const dom = this.renderer.domElement;
    dom.removeEventListener('webglcontextlost', this.onContextLostBound);
    dom.removeEventListener('webglcontextrestored', this.onContextRestoredBound);
    dom.removeEventListener('pointerdown', this.onPointerUnlockBound);
    dom.removeEventListener('pointerdown', this.onFreePointerDownBound);
    dom.removeEventListener('pointermove', this.onFreePointerMoveBound);
    dom.removeEventListener('pointerup', this.onFreePointerUpBound);
    dom.removeEventListener('pointercancel', this.onFreePointerUpBound);
    dom.removeEventListener('wheel', this.onFreeWheelBound);
    window.removeEventListener('keydown', this.onKeyDownBound);
    window.removeEventListener('keyup', this.onKeyUpBound);
    window.removeEventListener('blur', this.onBlurBound);
    this.audio.dispose();
    this.clearSystem();
    this.composer?.dispose();
    this.composer = null;
    this.bloomPass = null;
    this.sharedGlowTex.dispose();
    this.noiseTex.dispose();
    this.controls.dispose();
    this.renderer.dispose();
    if (dom.parentElement === this.container) {
      this.container.removeChild(dom);
    }
  }
}
