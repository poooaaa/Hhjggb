import type { PlanetGenome } from './planetAlgorithm';
import { clamp, SeededRNG } from './prng';

function midiToHz(midi: number): number {
  return 440 * Math.pow(2, (midi - 69) / 12);
}

const SCALES: Record<string, number[]> = {
  lydian: [0, 2, 4, 6, 7, 9, 11],
  dorian: [0, 2, 3, 5, 7, 9, 10],
  phrygian: [0, 1, 3, 5, 7, 8, 10],
  hirajoshi: [0, 2, 3, 7, 8],
  wholeTone: [0, 2, 4, 6, 8, 10],
  harmonicMinor: [0, 2, 3, 5, 7, 8, 11],
  suspended: [0, 2, 5, 7, 10],
};

function pickScale(g: PlanetGenome, rng: SeededRNG): { name: string; label: string; intervals: number[] } {
  if (g.isRoguePlanet) return { name: 'suspended', label: 'Ruang Hampa', intervals: SCALES.suspended };
  if (g.surfaceType === 'volcanic') return { name: 'phrygian', label: 'Vulkanik', intervals: SCALES.phrygian };
  if (g.surfaceType === 'ice' || !g.hasAtmosphere) {
    return { name: 'hirajoshi', label: 'Kristal Es', intervals: SCALES.hirajoshi };
  }
  if (g.isGasGiant) return { name: 'wholeTone', label: 'Raksasa Gas', intervals: SCALES.wholeTone };
  if (g.isPureOcean) return { name: 'lydian', label: 'Samudra', intervals: SCALES.lydian };
  const pool: Array<{ name: string; label: string; intervals: number[] }> = [
    { name: 'lydian', label: 'Ambient Kosmos', intervals: SCALES.lydian },
    { name: 'dorian', label: 'Ambient Kosmos', intervals: SCALES.dorian },
    { name: 'harmonicMinor', label: 'Observatorium', intervals: SCALES.harmonicMinor },
    { name: 'suspended', label: 'Observatorium', intervals: SCALES.suspended },
  ];
  return rng.pick(pool);
}

/**
 * Original 4-layer procedural ambient space soundscape (100% Web Audio API):
 *  1. Ruang Hampa (filtered deep-space pink noise bed)
 *  2. Mesin Observatorium (low harmonic sawtooth + triangle engine hum)
 *  3. Ambient Planet (atmospheric wind + 4-voice breathing drone pad)
 *  4. Stochastic Markov Scheduler (thunder/magma, comet Doppler, melodic shimmer/bells)
 */
export class CosmicAudioEngine {
  private ctx: AudioContext | null = null;
  private compressor: DynamicsCompressorNode | null = null;
  private masterGain: GainNode | null = null;
  private layerRoot: GainNode | null = null;
  private vacuumGain: GainNode | null = null;
  private engineFilter: BiquadFilterNode | null = null;
  private engineGain: GainNode | null = null;
  private planetWindFilter: BiquadFilterNode | null = null;
  private planetWindGain: GainNode | null = null;
  private noiseBuffer: AudioBuffer | null = null;
  private activeNodes: AudioScheduledSourceNode[] = [];

  private eventTimer = 0;
  private genome: PlanetGenome | null = null;
  private rng = new SeededRNG(1337);
  private scaleIntervals: number[] = SCALES.dorian;
  private vibeLabel = 'Ambient Kosmos';
  private rootMidi = 48;
  private markovStep = 0;

  private enabled = true;
  private unlocked = false;
  private volume = 0.72;
  private disposed = false;
  private zoomProximity = 0.45;
  private simTimeScale = 1.0;
  private lastMasterTarget = -1;

  getVibeLabel(): string {
    return this.vibeLabel;
  }

  private ensureContext(): boolean {
    if (this.disposed || typeof window === 'undefined') return false;
    const AudioCtx =
      window.AudioContext ||
      (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
    if (!AudioCtx) return false;

    if (!this.ctx) {
      this.ctx = new AudioCtx();
      this.compressor = this.ctx.createDynamicsCompressor();
      this.compressor.threshold.value = -16;
      this.compressor.knee.value = 18;
      this.compressor.ratio.value = 4;
      this.compressor.attack.value = 0.02;
      this.compressor.release.value = 0.28;

      this.masterGain = this.ctx.createGain();
      this.masterGain.gain.value = 0;
      this.compressor.connect(this.masterGain);
      this.masterGain.connect(this.ctx.destination);

      this.noiseBuffer = this.createPinkNoiseBuffer(this.ctx, 6);

      this.ctx.addEventListener('statechange', () => {
        if (this.disposed || !this.ctx) return;
        if (this.ctx.state === 'running' && this.enabled && this.unlocked) {
          this.syncMasterGain();
        }
      });
    }
    return true;
  }

  private createPinkNoiseBuffer(ctx: AudioContext, seconds: number): AudioBuffer {
    const length = Math.floor(ctx.sampleRate * seconds);
    const buffer = ctx.createBuffer(2, length, ctx.sampleRate);
    for (let ch = 0; ch < 2; ch++) {
      const data = buffer.getChannelData(ch);
      let b0 = 0;
      let b1 = 0;
      let b2 = 0;
      let b3 = 0;
      let b4 = 0;
      let b5 = 0;
      let b6 = 0;
      for (let i = 0; i < length; i++) {
        const white = Math.random() * 2 - 1;
        b0 = 0.99886 * b0 + white * 0.0555179;
        b1 = 0.99332 * b1 + white * 0.0750759;
        b2 = 0.969 * b2 + white * 0.153852;
        b3 = 0.8665 * b3 + white * 0.3104856;
        b4 = 0.55 * b4 + white * 0.5329522;
        b5 = -0.7616 * b5 - white * 0.016898;
        data[i] = clamp((b0 + b1 + b2 + b3 + b4 + b5 + b6 + white * 0.5362) * 0.11, -0.92, 0.92);
        b6 = white * 0.115926;
      }
      // 0.2s seamless crossfade loop
      const fade = Math.floor(ctx.sampleRate * 0.2);
      for (let i = 0; i < fade; i++) {
        const t = i / fade;
        data[length - fade + i] = data[length - fade + i] * (1 - t) + data[i] * t;
      }
    }
    return buffer;
  }

  unlockFromGesture(): void {
    if (this.disposed || !this.enabled) return;
    if (!this.ensureContext() || !this.ctx) return;

    const activate = () => {
      if (this.disposed || !this.ctx || !this.enabled) return;
      this.unlocked = true;
      if (!this.layerRoot && this.genome) {
        this.rebuildLayers();
      }
      this.syncMasterGain();
    };

    if (this.ctx.state !== 'running') {
      this.ctx.resume().then(activate).catch(() => {});
    } else {
      activate();
    }
  }

  setEnabled(enabled: boolean): void {
    this.enabled = enabled;
    if (enabled) {
      this.unlockFromGesture();
    } else {
      this.syncMasterGain();
    }
  }

  isEnabled(): boolean {
    return this.enabled;
  }

  setVolume(vol: number): void {
    this.volume = clamp(vol, 0, 1);
    this.syncMasterGain();
  }

  private syncMasterGain(): void {
    if (!this.ctx || !this.masterGain) return;
    const target = this.enabled && this.unlocked ? this.volume * 0.72 : 0;
    if (Math.abs(target - this.lastMasterTarget) < 0.004) return;
    this.lastMasterTarget = target;
    const now = this.ctx.currentTime;
    this.masterGain.gain.cancelScheduledValues(now);
    this.masterGain.gain.setTargetAtTime(target, now, 0.22);
  }

  loadGenome(genome: PlanetGenome): void {
    this.genome = genome;
    this.rng = new SeededRNG(genome.numericSeed).fork('cosmic-audio-v1');
    const chosen = pickScale(genome, this.rng);
    this.scaleIntervals = chosen.intervals;
    this.vibeLabel = `${chosen.label} · ${genome.surfaceLabel}`;
    this.rootMidi = genome.isGasGiant ? this.rng.int(41, 47) : genome.surfaceType === 'ice' ? this.rng.int(50, 56) : this.rng.int(45, 52);
    this.markovStep = 0;

    if (this.unlocked && this.enabled && this.ctx && this.ctx.state === 'running') {
      this.rebuildLayers();
    }
  }

  updateSpatial(zoomProximity: number, timeScale: number): void {
    this.zoomProximity = clamp(zoomProximity, 0, 1);
    this.simTimeScale = clamp(timeScale, 0.2, 3.0);
    if (!this.ctx || !this.unlocked || !this.enabled || !this.genome) return;

    const now = this.ctx.currentTime;
    const z = this.zoomProximity;
    const ts = this.simTimeScale;

    if (this.engineFilter && this.engineGain) {
      this.engineFilter.frequency.setTargetAtTime(88 + z * 145 + (ts - 1) * 18, now, 0.25);
      this.engineGain.gain.setTargetAtTime(0.045 + z * 0.075, now, 0.25);
    }

    if (this.planetWindGain && this.planetWindFilter) {
      const baseWind = this.genome.hasAtmosphere
        ? 0.04 + this.genome.atmosphereDensity * 0.08
        : 0.018;
      this.planetWindGain.gain.setTargetAtTime(baseWind * (0.6 + z * 0.8), now, 0.3);
      const baseFreq = this.genome.isGasGiant ? 260 : this.genome.surfaceType === 'volcanic' ? 220 : 320;
      this.planetWindFilter.frequency.setTargetAtTime(baseFreq + z * 340, now, 0.3);
    }

    if (this.vacuumGain) {
      this.vacuumGain.gain.setTargetAtTime(0.12 + (1 - z) * 0.09, now, 0.35);
    }
  }

  private clearActiveNodes(): void {
    if (this.eventTimer) {
      window.clearTimeout(this.eventTimer);
      this.eventTimer = 0;
    }

    for (const node of this.activeNodes) {
      try {
        node.stop();
        node.disconnect();
      } catch {
        // already stopped
      }
    }
    this.activeNodes = [];

    if (this.layerRoot) {
      const old = this.layerRoot;
      this.layerRoot = null;
      if (this.ctx) {
        try {
          const now = this.ctx.currentTime;
          old.gain.cancelScheduledValues(now);
          old.gain.setTargetAtTime(0.0001, now, 0.14);
        } catch {
          // ignore
        }
        window.setTimeout(() => {
          try {
            old.disconnect();
          } catch {
            // ignore
          }
        }, 650);
      } else {
        try {
          old.disconnect();
        } catch {
          // ignore
        }
      }
    }

    this.vacuumGain = null;
    this.engineFilter = null;
    this.engineGain = null;
    this.planetWindFilter = null;
    this.planetWindGain = null;
  }

  private rebuildLayers(): void {
    if (!this.ctx || !this.compressor || !this.noiseBuffer || !this.genome) return;
    this.clearActiveNodes();

    const ctx = this.ctx;
    const g = this.genome;
    const now = ctx.currentTime;

    const root = ctx.createGain();
    root.gain.setValueAtTime(0.0001, now);
    root.gain.linearRampToValueAtTime(1.0, now + 1.1);
    root.connect(this.compressor);
    this.layerRoot = root;

    // 1. Ruang Hampa: filtered deep-space pink noise bed
    const vacSrc = ctx.createBufferSource();
    vacSrc.buffer = this.noiseBuffer;
    vacSrc.loop = true;

    const vacFilter = ctx.createBiquadFilter();
    vacFilter.type = 'lowpass';
    vacFilter.frequency.value = g.isRoguePlanet
      ? 54
      : clamp(65 + (g.lighting.starKelvin / 12000) * 85, 55, 165);
    vacFilter.Q.value = 1.4;

    const vacGain = ctx.createGain();
    vacGain.gain.value = g.isRoguePlanet ? 0.21 : 0.16;

    const vacLfo = ctx.createOscillator();
    vacLfo.frequency.value = this.rng.range(0.031, 0.073);
    const vacLfoDepth = ctx.createGain();
    vacLfoDepth.gain.value = 34;
    vacLfo.connect(vacLfoDepth).connect(vacFilter.frequency);

    vacSrc.connect(vacFilter).connect(vacGain).connect(root);
    vacSrc.start(now);
    vacLfo.start(now);
    this.vacuumGain = vacGain;
    this.activeNodes.push(vacSrc, vacLfo);

    // 2. Mesin Observatorium: subtle low harmonic engine hum
    const engFund = clamp(midiToHz(this.rootMidi - 12), 42, 78);
    const engOsc1 = ctx.createOscillator();
    engOsc1.type = 'sawtooth';
    engOsc1.frequency.value = engFund;

    const engOsc2 = ctx.createOscillator();
    engOsc2.type = 'triangle';
    engOsc2.frequency.value = engFund * 1.498;

    const engFilter = ctx.createBiquadFilter();
    engFilter.type = 'lowpass';
    engFilter.frequency.value = 120;
    engFilter.Q.value = 2.6;

    const engGain = ctx.createGain();
    engGain.gain.value = 0.075;

    const engLfo = ctx.createOscillator();
    engLfo.frequency.value = this.rng.range(0.11, 0.27);
    const engLfoDepth = ctx.createGain();
    engLfoDepth.gain.value = 0.015;
    engLfo.connect(engLfoDepth).connect(engGain.gain);

    engOsc1.connect(engFilter);
    engOsc2.connect(engFilter);
    engFilter.connect(engGain).connect(root);
    engOsc1.start(now);
    engOsc2.start(now);
    engLfo.start(now);
    this.engineFilter = engFilter;
    this.engineGain = engGain;
    this.activeNodes.push(engOsc1, engOsc2, engLfo);

    // 3. Ambient Planet: atmospheric wind + 4-voice evolving drone pad
    const windSrc = ctx.createBufferSource();
    windSrc.buffer = this.noiseBuffer;
    windSrc.loop = true;

    const windFilter = ctx.createBiquadFilter();
    windFilter.type = g.isGasGiant || g.surfaceType === 'volcanic' ? 'bandpass' : 'lowpass';
    windFilter.frequency.value = 320;
    windFilter.Q.value = g.hasAtmosphere ? clamp(1.2 + g.atmosphereDensity * 2.8, 1.0, 4.5) : 0.8;

    const windGain = ctx.createGain();
    windGain.gain.value = g.hasAtmosphere ? 0.08 : 0.025;

    const windFilterLfo = ctx.createOscillator();
    windFilterLfo.frequency.value = this.rng.range(0.053, 0.147);
    const windFilterDepth = ctx.createGain();
    windFilterDepth.gain.value = 140;
    windFilterLfo.connect(windFilterDepth).connect(windFilter.frequency);

    const windPan = ctx.createStereoPanner();
    const windPanLfo = ctx.createOscillator();
    windPanLfo.frequency.value = this.rng.range(0.029, 0.067);
    const windPanDepth = ctx.createGain();
    windPanDepth.gain.value = 0.38;
    windPanLfo.connect(windPanDepth).connect(windPan.pan);

    windSrc.connect(windFilter).connect(windGain).connect(windPan).connect(root);
    windSrc.start(now);
    windFilterLfo.start(now);
    windPanLfo.start(now);
    this.planetWindFilter = windFilter;
    this.planetWindGain = windGain;
    this.activeNodes.push(windSrc, windFilterLfo, windPanLfo);

    // 4-voice breathing drone pad
    const droneFilter = ctx.createBiquadFilter();
    droneFilter.type = 'lowpass';
    droneFilter.frequency.value = g.isRoguePlanet
      ? 420
      : g.isGasGiant
        ? 480
        : g.surfaceType === 'ice'
          ? 760
          : 610;
    droneFilter.Q.value = 0.9;

    const droneGain = ctx.createGain();
    droneGain.gain.value = g.lighting.starfield.isGalacticCore ? 0.13 : 0.11;
    droneFilter.connect(droneGain).connect(root);

    const degrees = g.lighting.starfield.isGalacticCore
      ? [0, 2, 4, 6]
      : [0, 2, 4, g.lighting.companionStars.length > 0 ? 5 : 1];

    degrees.forEach((deg, idx) => {
      const interval = this.scaleIntervals[deg % this.scaleIntervals.length];
      const octaveShift = idx === 3 ? 12 : 0;
      const osc = ctx.createOscillator();
      osc.type = idx % 2 === 0 ? 'sine' : 'triangle';
      osc.frequency.value = midiToHz(this.rootMidi + interval + octaveShift);
      osc.detune.value = this.rng.range(-9, 9);

      const vGain = ctx.createGain();
      const baseVol = idx === 0 ? 0.36 : 0.2;
      vGain.gain.value = baseVol;

      const breathLfo = ctx.createOscillator();
      breathLfo.frequency.value = 0.041 * (idx + 1.37) + this.rng.range(0.005, 0.025);
      const breathDepth = ctx.createGain();
      breathDepth.gain.value = 0.1;
      breathLfo.connect(breathDepth).connect(vGain.gain);

      const pan = ctx.createStereoPanner();
      pan.pan.value = (idx - 1.5) * 0.28;

      osc.connect(vGain).connect(pan).connect(droneFilter);
      osc.start(now);
      breathLfo.start(now);
      this.activeNodes.push(osc, breathLfo);
    });

    this.syncMasterGain();
    this.updateSpatial(this.zoomProximity, this.simTimeScale);

    // 4. Stochastic Markov Scheduler
    this.scheduleNextEvent();
  }

  private scheduleNextEvent(): void {
    if (this.disposed || !this.ctx || !this.unlocked || !this.enabled || !this.genome || !this.layerRoot) {
      return;
    }
    const delayMs = this.rng.range(1150, 3900) / clamp(this.simTimeScale, 0.5, 2.0);
    this.eventTimer = window.setTimeout(() => {
      if (this.disposed || !this.ctx || !this.unlocked || !this.enabled || !this.genome || !this.layerRoot) {
        return;
      }
      if (this.ctx.state === 'running') {
        try {
          this.triggerRandomEvent();
        } catch {
          // keep ambient loop alive
        }
      }
      this.scheduleNextEvent();
    }, delayMs);
  }

  private triggerRandomEvent(): void {
    if (!this.ctx || !this.layerRoot || !this.genome) return;
    const g = this.genome;
    const roll = this.rng.next();

    if (roll < 0.2 && (g.hasLightning || g.volcanism > 0.45)) {
      this.playRumbleEvent();
    } else if (roll >= 0.2 && roll < 0.34 && (g.meteors.length > 0 || g.isGasGiant)) {
      this.playCometWhistle();
    } else {
      this.playMelodicHarmonic();
    }
  }

  private playRumbleEvent(): void {
    if (!this.ctx || !this.layerRoot || !this.noiseBuffer || !this.genome) return;
    const ctx = this.ctx;
    const now = ctx.currentTime;
    const dur = 3.4;

    const src = ctx.createBufferSource();
    src.buffer = this.noiseBuffer;
    src.loop = true;

    const filter = ctx.createBiquadFilter();
    filter.type = 'lowpass';
    const startFreq = this.genome.hasLightning ? 220 : 140;
    filter.frequency.setValueAtTime(startFreq, now);
    filter.frequency.exponentialRampToValueAtTime(48, now + dur);
    filter.Q.value = 1.6;

    const gain = ctx.createGain();
    gain.gain.setValueAtTime(0.0001, now);
    gain.gain.linearRampToValueAtTime(0.11 * (0.65 + 0.35 * this.zoomProximity), now + 0.16);
    gain.gain.exponentialRampToValueAtTime(0.0001, now + dur);

    const pan = ctx.createStereoPanner();
    pan.pan.value = this.rng.range(-0.6, 0.6);

    src.connect(filter).connect(gain).connect(pan).connect(this.layerRoot);
    src.start(now, this.rng.range(0, 2.5));
    src.stop(now + dur + 0.08);
  }

  private playCometWhistle(): void {
    if (!this.ctx || !this.layerRoot) return;
    const ctx = this.ctx;
    const now = ctx.currentTime;
    const dur = this.rng.range(2.6, 5.2);
    const startFreq = this.rng.range(260, 740);
    const endFreq = startFreq * this.rng.range(0.45, 0.75);

    const osc = ctx.createOscillator();
    osc.type = 'sine';
    osc.frequency.setValueAtTime(startFreq, now);
    osc.frequency.exponentialRampToValueAtTime(endFreq, now + dur);

    const gain = ctx.createGain();
    gain.gain.setValueAtTime(0.0001, now);
    gain.gain.linearRampToValueAtTime(0.022 * (0.6 + 0.4 * this.zoomProximity), now + dur * 0.32);
    gain.gain.exponentialRampToValueAtTime(0.0001, now + dur);

    const pan = ctx.createStereoPanner();
    const startPan = this.rng.chance(0.5) ? -0.75 : 0.75;
    pan.pan.setValueAtTime(startPan, now);
    pan.pan.linearRampToValueAtTime(-startPan, now + dur);

    osc.connect(gain).connect(pan).connect(this.layerRoot);
    osc.start(now);
    osc.stop(now + dur + 0.08);
  }

  private playMelodicHarmonic(): void {
    if (!this.ctx || !this.layerRoot || !this.genome) return;
    const ctx = this.ctx;
    const g = this.genome;
    const now = ctx.currentTime;

    const deltas = [-2, -1, 1, 2, 3, -1, 1];
    this.markovStep = clamp(this.markovStep + this.rng.pick(deltas), 0, this.scaleIntervals.length * 2 - 1);
    const deg = this.markovStep % this.scaleIntervals.length;
    const oct = Math.floor(this.markovStep / this.scaleIntervals.length) + 1;
    const midi = clamp(this.rootMidi + this.scaleIntervals[deg] + oct * 12, 54, 92);
    const dur = this.rng.range(2.4, 6.2);

    const osc = ctx.createOscillator();
    osc.type = g.surfaceType === 'ice' || g.aurora ? 'sine' : 'triangle';
    osc.frequency.setValueAtTime(midiToHz(midi), now);
    const detuneStart = this.rng.range(-12, 12);
    const detuneEnd = this.rng.range(-18, 18);
    osc.detune.setValueAtTime(detuneStart, now);
    osc.detune.linearRampToValueAtTime(detuneEnd, now + dur);

    const filter = ctx.createBiquadFilter();
    filter.type = 'lowpass';
    filter.frequency.value = g.surfaceType === 'ice' || g.aurora ? 2400 : 1200;

    const peak = (g.aurora ? 0.048 : 0.036) * (0.6 + 0.4 * this.zoomProximity);
    const gain = ctx.createGain();
    gain.gain.setValueAtTime(0.0001, now);
    gain.gain.linearRampToValueAtTime(peak, now + Math.min(1.0, dur * 0.25));
    gain.gain.exponentialRampToValueAtTime(0.0001, now + dur);

    const pan = ctx.createStereoPanner();
    pan.pan.value = this.rng.range(-0.65, 0.65);

    osc.connect(filter).connect(gain).connect(pan).connect(this.layerRoot);
    osc.start(now);
    osc.stop(now + dur + 0.08);
  }

  dispose(): void {
    this.disposed = true;
    this.clearActiveNodes();
    if (this.ctx) {
      this.ctx.close().catch(() => {});
      this.ctx = null;
    }
    this.noiseBuffer = null;
    this.compressor = null;
    this.masterGain = null;
  }
}
