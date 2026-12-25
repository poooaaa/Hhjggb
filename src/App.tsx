import React, { useCallback, useEffect, useRef, useState } from 'react';
import { Globe, Hexagon, Moon, Move3d, Orbit, RefreshCw } from 'lucide-react';
import { generatePlanetGenome, type PlanetGenome } from './procedural/planetAlgorithm';
import { generateRandomSeedCode } from './procedural/prng';
import { PlanetScene, type FocusTargetInfo, type ProjectedTarget } from './procedural/PlanetScene';

export default function App() {
  const mountRef = useRef<HTMLDivElement | null>(null);
  const sceneRef = useRef<PlanetScene | null>(null);
  const markerRefs = useRef<Map<string, HTMLButtonElement>>(new Map());
  const activeFocusRef = useRef<string>('planet');
  const cameraModeRef = useRef<'orbit' | 'free'>('orbit');
  const targetsByIdRef = useRef<Map<string, FocusTargetInfo>>(new Map());

  const [genome, setGenome] = useState<PlanetGenome>(() => generatePlanetGenome(generateRandomSeedCode()));
  const [targets, setTargets] = useState<FocusTargetInfo[]>([]);
  const [activeFocusId, setActiveFocusId] = useState<string>('planet');
  const [cameraMode, setCameraMode] = useState<'orbit' | 'free'>('orbit');
  const [contextLost, setContextLost] = useState<boolean>(false);
  const [showOrbits, setShowOrbits] = useState<boolean>(true);
  const [isSpinningIcon, setIsSpinningIcon] = useState<boolean>(false);

  useEffect(() => {
    activeFocusRef.current = activeFocusId;
  }, [activeFocusId]);

  useEffect(() => {
    cameraModeRef.current = cameraMode;
  }, [cameraMode]);

  useEffect(() => {
    const map = new Map<string, FocusTargetInfo>();
    for (const t of targets) {
      map.set(t.id, t);
    }
    targetsByIdRef.current = map;
  }, [targets]);

  const applyProjected = useCallback((items: ProjectedTarget[]) => {
    const mode = cameraModeRef.current;
    const focused = activeFocusRef.current;

    for (let i = 0; i < items.length; i++) {
      const it = items[i];
      const el = markerRefs.current.get(it.id);
      if (!el) continue;

      const info = targetsByIdRef.current.get(it.id);
      const isFocusedOrbit = mode === 'orbit' && it.id === focused;

      if (!it.visible || isFocusedOrbit) {
        el.style.opacity = '0';
        el.style.pointerEvents = 'none';
        continue;
      }

      // Gently scale & fade tiny distant rocks so the view stays clean and readable
      let alpha = 0.92;
      let scale = 1.0;
      if (info?.kind === 'rock' || info?.kind === 'moonlet') {
        const fade = Math.max(0.28, Math.min(0.88, 1.0 - (it.dist - 4) / 36));
        alpha = fade;
        scale = Math.max(0.76, Math.min(1.06, 1.08 - (it.dist - 2) / 50));
      } else if (info?.kind === 'moon') {
        alpha = Math.max(0.55, Math.min(0.95, 1.05 - (it.dist - 6) / 60));
        scale = Math.max(0.85, Math.min(1.06, 1.04 - (it.dist - 4) / 70));
      }

      el.style.transform = `translate3d(${it.x.toFixed(1)}px, ${it.y.toFixed(1)}px, 0) translate(-50%, -50%) scale(${scale.toFixed(2)})`;
      el.style.opacity = alpha.toFixed(2);
      el.style.pointerEvents = 'auto';
    }
  }, []);

  useEffect(() => {
    const el = mountRef.current;
    if (!el) return;

    const ps = new PlanetScene(el, (lost) => setContextLost(lost));
    sceneRef.current = ps;
    ps.setOnCameraModeChange((mode) => setCameraMode(mode));
    ps.setOnProjectedTargets(applyProjected);
    ps.loadGenome(genome);
    setTargets(ps.getFocusTargets());
    setActiveFocusId('planet');

    return () => {
      ps.setOnProjectedTargets(null);
      ps.setOnCameraModeChange(null);
      ps.dispose();
      sceneRef.current = null;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [applyProjected]);

  useEffect(() => {
    sceneRef.current?.setOptions({ autoRotate: true, showOrbits, timeScale: 1 });
  }, [showOrbits]);

  useEffect(() => {
    const unlock = () => {
      sceneRef.current?.unlockAudio();
    };
    window.addEventListener('pointerdown', unlock, { passive: true });
    window.addEventListener('keydown', unlock, { passive: true });
    return () => {
      window.removeEventListener('pointerdown', unlock);
      window.removeEventListener('keydown', unlock);
    };
  }, []);

  const handleGenerate = useCallback(() => {
    const nextGenome = generatePlanetGenome(generateRandomSeedCode());
    setGenome(nextGenome);
    setActiveFocusId('planet');
    setCameraMode('orbit');
    setIsSpinningIcon(true);
    const ps = sceneRef.current;
    if (ps) {
      ps.loadGenome(nextGenome);
      setTargets(ps.getFocusTargets());
    }
    window.setTimeout(() => setIsSpinningIcon(false), 320);
  }, []);

  const handleFocusTarget = useCallback((id: string) => {
    sceneRef.current?.unlockAudio();
    setActiveFocusId(id);
    setCameraMode('orbit');
    sceneRef.current?.focusOn(id);
  }, []);

  const handleToggleCameraMode = useCallback(() => {
    sceneRef.current?.unlockAudio();
    const ps = sceneRef.current;
    if (!ps) return;
    if (ps.getCameraMode() === 'orbit') {
      ps.exitOrbitToFree();
    } else {
      ps.setCameraMode('orbit');
    }
  }, []);

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      if (target?.tagName === 'INPUT' || target?.tagName === 'TEXTAREA') return;

      if (e.key === 'f' || e.key === 'F') {
        handleToggleCameraMode();
      } else if (e.key === 'r' || e.key === 'R') {
        handleGenerate();
      } else if (e.key === 'o' || e.key === 'O') {
        setShowOrbits((prev) => !prev);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [handleGenerate, handleToggleCameraMode]);

  const activeTarget = targets.find((t) => t.id === activeFocusId) ?? targets[0] ?? null;

  const fallbackDesc = (() => {
    const rawType = genome.classification.replace(/^Dunia\s+/i, '').toLowerCase();
    const diameterKm = (genome.radiusKm * 2).toLocaleString('id-ID');
    const massText = genome.massEarth.toLocaleString('id-ID', {
      maximumFractionDigits: genome.massEarth >= 10 ? 0 : genome.massEarth >= 1 ? 1 : 2,
    });
    const ageText = genome.ageGyr.toLocaleString('id-ID', {
      minimumFractionDigits: 1,
      maximumFractionDigits: 1,
    });
    return `Planet ${rawType} yang memiliki diameter ${diameterKm} km atau setara dengan ${massText} kali massa Bumi dengan umur sekitar ${ageText} miliar tahun.`;
  })();

  const headerTitle = cameraMode === 'free' ? 'Kamera Bebas' : activeTarget?.name ?? genome.name;
  const headerDescription =
    cameraMode === 'free'
      ? 'Klik ikon di tengah planet, bulan, atau batuan untuk mengorbit. Geser untuk melihat sekitar, scroll atau gunakan WASD untuk terbang bebas.'
      : activeTarget?.description ?? fallbackDesc;

  return (
    <div className="relative w-full h-full overflow-hidden bg-[#050406] select-none">
      {/* Full-bleed WebGL canvas */}
      <div
        ref={mountRef}
        className={`absolute inset-0 w-full h-full ${
          cameraMode === 'free' ? 'cursor-crosshair' : 'cursor-grab active:cursor-grabbing'
        }`}
        aria-label="Kanvas 3D planet prosedural"
      />

      {/* Subtle edge vignette */}
      <div
        aria-hidden="true"
        className="pointer-events-none absolute inset-0 z-10"
        style={{
          background: `radial-gradient(ellipse at center, rgba(8,4,6,0) 58%, rgba(4,2,3,${genome.lighting.vignetteStrength.toFixed(2)}) 100%)`,
        }}
      />

      {/* Projected center icons on planet, moons, moonlets & tracked asteroid rocks */}
      <div className="pointer-events-none fixed inset-0 z-20 overflow-hidden" aria-label="Ikon objek luar angkasa">
        {targets.map((t) => {
          const isPlanet = t.kind === 'planet';
          const isMoon = t.kind === 'moon';
          return (
            <button
              key={t.id}
              ref={(node) => {
                if (node) {
                  markerRefs.current.set(t.id, node);
                } else {
                  markerRefs.current.delete(t.id);
                }
              }}
              type="button"
              onClick={() => handleFocusTarget(t.id)}
              className="group absolute top-0 left-0 flex items-center justify-center rounded-full transition-colors duration-150 cursor-pointer focus-visible:outline focus-visible:outline-1"
              style={{
                width: isPlanet ? 34 : isMoon ? 26 : 20,
                height: isPlanet ? 34 : isMoon ? 26 : 20,
                backgroundColor: isPlanet
                  ? 'rgba(20, 14, 17, 0.56)'
                  : isMoon
                    ? 'rgba(20, 18, 22, 0.5)'
                    : 'rgba(22, 20, 22, 0.42)',
                border: isPlanet
                  ? '1px solid rgba(232, 154, 169, 0.72)'
                  : isMoon
                    ? '1px solid rgba(240, 236, 238, 0.46)'
                    : '1px solid rgba(220, 212, 216, 0.3)',
                color: isPlanet ? '#f2b2bf' : isMoon ? '#f0ecee' : '#d8d0d3',
                opacity: 0,
                pointerEvents: 'none',
                outlineColor: 'var(--ui-accent)',
                willChange: 'transform, opacity',
              }}
              title={t.name}
              aria-label={`Orbit ${t.name}`}
            >
              {isPlanet ? (
                <Globe className="w-4 h-4" />
              ) : isMoon ? (
                <Moon className="w-3.5 h-3.5" />
              ) : (
                <Hexagon className="w-2.5 h-2.5" />
              )}
              <span
                className="pointer-events-none absolute top-full mt-1.5 whitespace-nowrap rounded px-1.5 py-0.5 text-[11px] font-medium opacity-0 transition-opacity duration-150 group-hover:opacity-100"
                style={{
                  backgroundColor: 'rgba(15, 13, 15, 0.78)',
                  color: 'var(--ui-text)',
                  textShadow: '0 1px 4px rgba(0,0,0,0.6)',
                }}
              >
                {t.name}
              </span>
            </button>
          );
        })}
      </div>

      {/* Top-Left: Active Object Name + Description directly underneath */}
      <div className="pointer-events-none fixed top-5 left-6 z-30 max-w-[min(460px,62vw)] space-y-1.5">
        <h1
          className="font-display text-xl sm:text-2xl font-semibold tracking-tight leading-tight"
          style={{ color: 'var(--ui-text)', textShadow: '0 1px 12px rgba(0,0,0,0.8)' }}
        >
          {headerTitle}
        </h1>
        <p
          className="text-[13px] sm:text-sm leading-relaxed"
          style={{ color: 'rgba(240, 236, 238, 0.84)', textShadow: '0 1px 10px rgba(0,0,0,0.88)' }}
        >
          {headerDescription}
        </p>
      </div>

      {/* Top-Right: Minimal Camera Mode Toggle + New Planet trigger (NO settings menu!) */}
      <div className="fixed top-5 right-5 z-30 flex items-center gap-2">
        <button
          type="button"
          onClick={handleToggleCameraMode}
          className="flex h-9 items-center gap-1.5 rounded-full px-3.5 text-xs font-medium whitespace-nowrap cursor-pointer transition-colors duration-150 hover:brightness-120 focus-visible:outline focus-visible:outline-1"
          style={{
            backgroundColor:
              cameraMode === 'free' ? 'rgba(232, 154, 169, 0.22)' : 'rgba(19, 17, 19, 0.68)',
            border:
              cameraMode === 'free'
                ? '1px solid rgba(232, 154, 169, 0.55)'
                : '1px solid rgba(255, 255, 255, 0.14)',
            color: cameraMode === 'free' ? '#f4c0cb' : 'var(--ui-text)',
            outlineColor: 'var(--ui-accent)',
          }}
          title={cameraMode === 'free' ? 'Kembali ke mode orbit (F)' : 'Keluar orbit ke kamera bebas (F)'}
          aria-pressed={cameraMode === 'free'}
        >
          {cameraMode === 'free' ? (
            <>
              <Orbit className="w-3.5 h-3.5 shrink-0" />
              <span>Mode Orbit</span>
            </>
          ) : (
            <>
              <Move3d className="w-3.5 h-3.5 shrink-0" />
              <span>Kamera Bebas</span>
            </>
          )}
        </button>

        <button
          type="button"
          onClick={handleGenerate}
          className="flex h-9 w-9 shrink-0 items-center justify-center rounded-full cursor-pointer transition-colors duration-150 hover:brightness-125 focus-visible:outline focus-visible:outline-1"
          style={{
            backgroundColor: 'rgba(19, 17, 19, 0.68)',
            border: '1px solid rgba(255, 255, 255, 0.14)',
            color: 'var(--ui-text)',
            outlineColor: 'var(--ui-accent)',
          }}
          title="Planet baru (R)"
          aria-label="Buat planet baru"
        >
          <RefreshCw
            className={`w-3.5 h-3.5 transition-transform duration-300 ${isSpinningIcon ? 'rotate-180' : ''}`}
          />
        </button>
      </div>

      {/* WebGL context recovery fallback */}
      {contextLost && (
        <div className="absolute inset-0 z-50 flex items-center justify-center bg-[#131113]/95 px-6 text-center">
          <div className="max-w-xs space-y-2">
            <h2 className="font-display text-base font-semibold" style={{ color: 'var(--ui-text)' }}>
              Koneksi WebGL terputus
            </h2>
            <p className="text-xs leading-relaxed" style={{ color: 'var(--ui-muted)' }}>
              Peramban sementara melepas konteks grafis 3D. Muat ulang halaman jika tampilan belum kembali.
            </p>
          </div>
        </div>
      )}
    </div>
  );
}
