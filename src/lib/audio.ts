export type Mood = "ambient" | "electronic" | "cinematic" | "lofi";

/** Silence before the first note, giving the video a moment to start. */
const LEAD_SECONDS = 0.25;

export const MOODS: { value: Mood; label: string; hint: string }[] = [
  { value: "ambient", label: "Calm ambient", hint: "Slow pads, long chords" },
  { value: "electronic", label: "Upbeat electronic", hint: "Kick, bass, arpeggio" },
  { value: "cinematic", label: "Cinematic", hint: "Drone, swells, impacts" },
  { value: "lofi", label: "Lo-fi", hint: "Soft drums, vinyl crackle" },
];

export type MusicTrack = {
  track: MediaStreamTrack;
  /** Wall-clock time (performance.now) when the first note sounds. */
  startWallMs: number;
  stop: () => void;
};

function midiToFreq(midi: number) {
  return 440 * Math.pow(2, (midi - 69) / 12);
}

type ToneOptions = {
  type: OscillatorType;
  freq: number;
  start: number;
  duration: number;
  gain: number;
  attack?: number;
  release?: number;
  filter?: number;
  detune?: number;
};

function playTone(ctx: AudioContext, out: AudioNode, options: ToneOptions) {
  const { type, freq, start, duration, gain } = options;
  if (!Number.isFinite(freq) || !Number.isFinite(start) || !Number.isFinite(duration)) {
    return;
  }
  const attack = Math.min(options.attack ?? 0.01, duration * 0.5);
  const release = Math.min(options.release ?? 0.25, duration * 0.9);

  const osc = ctx.createOscillator();
  osc.type = type;
  osc.frequency.value = freq;
  if (options.detune) osc.detune.value = options.detune;

  const amp = ctx.createGain();
  const filter = ctx.createBiquadFilter();
  filter.type = "lowpass";
  filter.frequency.value = options.filter ?? 8000;

  const peak = Math.max(gain, 0.0002);
  const holdStart = Math.min(
    start + Math.max(duration - release, attack + 0.01),
    start + duration,
  );

  amp.gain.setValueAtTime(0.0001, start);
  amp.gain.exponentialRampToValueAtTime(peak, start + attack);
  amp.gain.setValueAtTime(peak, holdStart);
  amp.gain.exponentialRampToValueAtTime(0.0001, start + duration);

  osc.connect(filter).connect(amp).connect(out);
  osc.start(start);
  osc.stop(start + duration + 0.05);
}

function playNoise(
  ctx: AudioContext,
  out: AudioNode,
  options: { start: number; duration: number; gain: number; filter: number; type?: BiquadFilterType },
) {
  const frames = Math.max(1, Math.floor(ctx.sampleRate * options.duration));
  const buffer = ctx.createBuffer(1, frames, ctx.sampleRate);
  const data = buffer.getChannelData(0);
  for (let i = 0; i < frames; i++) {
    data[i] = (Math.random() * 2 - 1) * (1 - i / frames);
  }
  const src = ctx.createBufferSource();
  src.buffer = buffer;

  const filter = ctx.createBiquadFilter();
  filter.type = options.type ?? "bandpass";
  filter.frequency.value = options.filter;

  const amp = ctx.createGain();
  amp.gain.value = options.gain;

  src.connect(filter).connect(amp).connect(out);
  src.start(options.start);
}

function playKick(ctx: AudioContext, out: AudioNode, start: number, gain = 0.9) {
  const osc = ctx.createOscillator();
  osc.type = "sine";
  osc.frequency.setValueAtTime(140, start);
  osc.frequency.exponentialRampToValueAtTime(42, start + 0.14);

  const amp = ctx.createGain();
  amp.gain.setValueAtTime(gain, start);
  amp.gain.exponentialRampToValueAtTime(0.0001, start + 0.3);

  osc.connect(amp).connect(out);
  osc.start(start);
  osc.stop(start + 0.35);
}

const CHORDS = {
  ambient: [
    [48, 55, 60, 64],
    [44, 51, 56, 60],
    [46, 53, 58, 62],
    [41, 48, 53, 57],
  ],
  electronic: [
    [45, 52, 57, 60],
    [41, 48, 53, 57],
    [43, 50, 55, 59],
    [40, 47, 52, 56],
  ],
  cinematic: [
    [36, 43, 48],
    [34, 41, 46],
    [38, 45, 50],
    [33, 40, 45],
  ],
  lofi: [
    [48, 55, 60, 63],
    [46, 53, 58, 62],
    [44, 51, 56, 60],
    [43, 50, 55, 59],
  ],
};

export async function createMusic({
  mood,
  durationSec,
  scenes,
  sceneDurationSec,
  leadSeconds = LEAD_SECONDS,
}: {
  mood: Mood;
  durationSec: number;
  scenes: number;
  sceneDurationSec: number;
  leadSeconds?: number;
}): Promise<MusicTrack> {
  const ctx = new AudioContext();
  await ctx.resume();
  const destination = ctx.createMediaStreamDestination();
  const compressor = ctx.createDynamicsCompressor();
  compressor.threshold.value = -14;
  compressor.ratio.value = 8;
  compressor.connect(destination);

  const master = ctx.createGain();
  master.gain.value = 0.85;
  master.connect(compressor);

  const wallNow = performance.now();
  const startAt = ctx.currentTime + leadSeconds;
  const chords = CHORDS[mood];

  if (mood === "ambient") {
    for (let i = 0; i < scenes; i++) {
      const chord = chords[i % chords.length];
      const t = startAt + i * sceneDurationSec;
      chord.forEach((note, n) => {
        playTone(ctx, master, {
          type: "triangle",
          freq: midiToFreq(note),
          start: t,
          duration: sceneDurationSec * 1.05,
          gain: 0.16,
          attack: 1.2,
          release: 1.6,
          filter: 2200,
          detune: n % 2 === 0 ? -6 : 6,
        });
      });
    }
  }

  if (mood === "electronic") {
    const bpm = 118;
    const beat = 60 / bpm;
    const totalBeats = Math.ceil(durationSec / beat);
    for (let b = 0; b < totalBeats; b++) {
      const t = startAt + b * beat;
      const chord = chords[Math.floor(b / 8) % chords.length];
      playKick(ctx, master, t, 0.85);
      if (b % 2 === 1) {
        playNoise(ctx, master, { start: t, duration: 0.06, gain: 0.09, filter: 8000 });
      }
      const bassNote = chord[0] - 12;
      playTone(ctx, master, {
        type: "sawtooth",
        freq: midiToFreq(bassNote),
        start: t,
        duration: beat * 0.9,
        gain: 0.22,
        filter: 700,
      });
      const arpNote = chord[1 + (b % Math.max(chord.length - 1, 1))];
      const arp = arpNote + (b % 8 >= 4 ? 12 : 0);
      playTone(ctx, master, {
        type: "square",
        freq: midiToFreq(arp),
        start: t + beat / 2,
        duration: beat * 0.4,
        gain: 0.08,
        filter: 3200,
      });
    }
  }

  if (mood === "cinematic") {
    playTone(ctx, master, {
      type: "sawtooth",
      freq: midiToFreq(36),
      start: startAt,
      duration: durationSec,
      gain: 0.14,
      attack: 2,
      release: 2,
      filter: 500,
    });
    for (let i = 0; i < scenes; i++) {
      const chord = chords[i % chords.length];
      const t = startAt + i * sceneDurationSec;
      chord.forEach((note) => {
        playTone(ctx, master, {
          type: "sine",
          freq: midiToFreq(note + 12),
          start: t,
          duration: sceneDurationSec * 1.1,
          gain: 0.12,
          attack: 1.6,
          release: 1.8,
          filter: 2600,
        });
      });
      playNoise(ctx, master, {
        start: t,
        duration: 1.1,
        gain: 0.22,
        filter: 260,
        type: "lowpass",
      });
      playKick(ctx, master, t, 0.6);
    }
  }

  if (mood === "lofi") {
    const bpm = 82;
    const beat = 60 / bpm;
    const totalBeats = Math.ceil(durationSec / beat);
    for (let b = 0; b < totalBeats; b++) {
      const t = startAt + b * beat;
      const chord = chords[Math.floor(b / 4) % chords.length];
      if (b % 4 === 0 || b % 8 === 6) playKick(ctx, master, t, 0.5);
      if (b % 4 === 2) {
        playNoise(ctx, master, { start: t, duration: 0.14, gain: 0.1, filter: 2200 });
      }
      if (b % 2 === 0) {
        chord.slice(0, 3).forEach((note) => {
          playTone(ctx, master, {
            type: "triangle",
            freq: midiToFreq(note),
            start: t,
            duration: beat * 1.6,
            gain: 0.11,
            attack: 0.04,
            release: 0.6,
            filter: 1600,
            detune: -4,
          });
        });
      }
    }
    const crackleEnd = startAt + durationSec;
    playNoise(ctx, master, {
      start: startAt,
      duration: Math.min(durationSec, 3),
      gain: 0.02,
      filter: 6000,
    });
    for (let t = startAt + 3; t < crackleEnd; t += 3) {
      playNoise(ctx, master, { start: t, duration: 2.9, gain: 0.015, filter: 6000 });
    }
  }

  return {
    track: destination.stream.getAudioTracks()[0],
    startWallMs: wallNow + leadSeconds * 1000,
    stop: () => {
      try {
        void ctx.close();
      } catch {
        // context already closed
      }
    },
  };
}
