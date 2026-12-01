'use strict';

const fs = require('fs');
const path = require('path');
const { performance } = require('perf_hooks');

const SEED = 12345;
const TRIALS = 2800;
const EPOCHS = 30;
const LEARNING_RATE = 0.05;
const TOLERANCE = 1e-5;
const ALARM_SHARE = 0.05;

const INPUTS = 64;
const HIDDEN = 32;
const OUTPUTS = 10;

function makeRandom(seed) {
  let state = seed;
  return function () {
    state |= 0;
    state = (state + 0x6D2B79F5) | 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const random = makeRandom(SEED);

function randomInt(n) {
  return Math.floor(random() * n);
}

function randomNormal() {
  let u = 0;
  while (u === 0) u = random();
  const v = random();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

function loadData(fileName) {
  const text = fs.readFileSync(fileName, "utf8");
  const lines = text.trim().split(/\r?\n/);

  const images = [];
  const labels = [];

  for (const line of lines) {
    const numbers = line.split(',').map(Number);
      if (numbers.length < 65) continue;

    const pixels = new Float32Array(INPUTS);
    for (let i=0; i<INPUTS; i++) {
      pixels[i] = numbers[i] / 16;
    }

    images.push(pixels);
    labels.push(numbers[64]);
  }

  return { images, labels };
}

const dataFolder = path.join(__dirname, 'data');
const allTrain = loadData(path.join(dataFolder, 'optdigits.tra'));
const test = loadData(path.join(dataFolder, 'optdigits.tes'));

const CALIB_SIZE = 500;
const train = {
  images: allTrain.images.slice(0, -CALIB_SIZE),
  labels: allTrain.labels.slice(0, -CALIB_SIZE),
};
const calib = {
  images: allTrain.images.slice(-CALIB_SIZE),
  labels: allTrain.labels.slice(-CALIB_SIZE),
};

console.log(`train=${train.images.length} calibration=${calib.images.length} test=${test.images.length}`);

const w1 = new Float32Array(INPUTS * HIDDEN);
const b1 = new Float32Array(HIDDEN);
const w2 = new Float32Array(HIDDEN * OUTPUTS);
const b2 = new Float32Array(OUTPUTS);

for (let i = 0; i < w1.length; i++) w1[i] = randomNormal() * Math.sqrt(2 / INPUTS);
for (let i = 0; i < w2.length; i++) w2[i] = randomNormal() * Math.sqrt(2 / HIDDEN);

function layer1(pixels) {
  const z = new Float32Array(HIDDEN);
  for (let j = 0; j < HIDDEN; j++) {
    let sum = 0;
    for (let i = 0; i < INPUTS; i++) {
      sum += pixels[i] * w1[i * HIDDEN + j];
    }
    z[j] = sum;
  }
  return z;
}

function finish(z) {
  const hidden = new Float64Array(HIDDEN);
  for (let j = 0; j < HIDDEN; j++) {
    hidden[j] = Math.max(0, z[j] + b1[j]);
  }

  const scores = new Float64Array(OUTPUTS);
  let ok = true;
  for (let k = 0; k < OUTPUTS; k++) {
    let sum = b2[k];
    for (let j = 0; j < HIDDEN; j++) {
      sum += hidden[j] * w2[j * OUTPUTS + k];
    }
    scores[k] = sum;
    if (!Number.isFinite(sum)) ok = false;
  }

  if (!ok) {
    return { digit: -1, confidence: NaN, broken: true };
  }

  let best = -Infinity;
  let digit = 0;
  for (let k = 0; k < OUTPUTS; k++) {
    if(scores[k] > best){
      best = scores[k];
      digit = k;
    }
  }

  let total = 0;
  for (let k = 0; k < OUTPUTS; k++) total += Math.exp(scores[k] - best);
  const confidence = 1 / total;

  return { digit: digit, confidence: confidence, broken: false };
}

function predict(pixels) {
  return finish(layer1(pixels));
}

function trainStep(pixels, label) {
  const z = layer1(pixels);

  const hidden = new Float64Array(HIDDEN);
  for (let j = 0; j < HIDDEN; j++) hidden[j] = Math.max(0, z[j] + b1[j]);

  const scores = new Float64Array(OUTPUTS);
  let max = -Infinity;
  for (let k = 0; k < OUTPUTS; k++) {
    let sum = b2[k];
    for (let j = 0; j < HIDDEN; j++) sum += hidden[j] * w2[j * OUTPUTS + k];
    scores[k] = sum;
    if (sum > max) max = sum;
  }

  const probs = new Float64Array(OUTPUTS);
  let total = 0;
  for (let k = 0; k < OUTPUTS; k++) {
    probs[k] = Math.exp(scores[k] - max);
    total += probs[k];
  }
  for (let k = 0; k < OUTPUTS; k++) probs[k] /= total;

  const outErr = new Float64Array(OUTPUTS);
  for (let k = 0; k < OUTPUTS; k++) {
    outErr[k] = probs[k] - (k === label ? 1 : 0);
  }

  const hidErr = new Float64Array(HIDDEN);
  for (let j = 0; j < HIDDEN; j++) {
    let sum = 0;
    for (let k = 0; k < OUTPUTS; k++) sum += w2[j * OUTPUTS + k] * outErr[k];
     hidErr[j] = hidden[j] > 0 ? sum : 0;
  }

  for(let j = 0; j < HIDDEN; j++) {
    for (let k = 0; k < OUTPUTS; k++) {
      w2[j * OUTPUTS + k] -= LEARNING_RATE * hidden[j] * outErr[k];
    }
  }
  for(let k = 0; k < OUTPUTS; k++) b2[k] -= LEARNING_RATE * outErr[k];

  for(let i = 0; i < INPUTS; i++) {
    for (let j = 0; j < HIDDEN; j++) {
      w1[i * HIDDEN + j] -= LEARNING_RATE * pixels[i] * hidErr[j];
    }
  }
  for (let j = 0; j < HIDDEN; j++) b1[j] -= LEARNING_RATE * hidErr[j];
}

const order = [];
for (let i = 0; i < train.images.length; i++) order.push(i);

for (let epoch = 0; epoch < EPOCHS; epoch++) {
  for (let i = order.length - 1; i > 0; i--) {
    const j = randomInt(i + 1);
    [order[i], order[j]] = [order[j], order[i]];
  }
  for(const i of order) {
    trainStep(train.images[i],   train.labels[i]);
  }
}

let correct = 0;
for (let i = 0; i < test.images.length; i++) {
  if (predict(test.images[i]).digit === test.labels[i]) correct++;
}
const accuracy = correct  / test.images.length ;
console.log(`clean test accuracy = ${(accuracy * 100).toFixed(2)}%`);


const calibConf = calib.images
  .map((pixels) => predict(pixels).confidence)
  .sort((a, b) => a - b);
const threshold = calibConf[Math.floor(ALARM_SHARE * calibConf.length)];
console.log(`confidence threshold tau = ${threshold.toFixed(4)}`);

function  confAlarm(result) {
  return  result.broken || result.confidence < threshold;
}

const  signs =   new Float64Array(HIDDEN);
for (let j = 0; j < HIDDEN; j++) signs[j] = random() < 0.5 ? -1 : 1;

const  wSigns = new Float64Array(INPUTS);
for (let i = 0; i < INPUTS; i++) {
  let sum = 0;
  for (let j = 0; j < HIDDEN; j++) sum += w1[i * HIDDEN + j] * signs[j];
  wSigns[i] = sum;
}

function  freiAlarm (pixels, z) {
  let left = 0;
  let right = 0;
  let scale = 0;

  for (let j = 0; j < HIDDEN; j++) {
    left += z[j] * signs[j];
    scale += Math.abs(z[j]);
  }
  for (let i = 0; i < INPUTS; i++) {
    const part = pixels[i] * wSigns[i];
    right += part;
    scale += Math.abs(part);
  }

  const allowed = TOLERANCE * scale + 1e-6;
  const same = Math.abs(left - right) <= allowed;
  return !same;
}

const nTest = test.images.length;
const cleanZ = test.images.map(layer1);
const cleanPred = cleanZ.map(finish);
let cleanConf = 0;
let cleanFrei = 0;
for (let s = 0; s < nTest; s++) {
  if (confAlarm(cleanPred[s])) cleanConf++;
  if (freiAlarm(test.images[s], cleanZ[s])) cleanFrei++;
}

console.log(
  `clean false alarms: confidence ${(100 * cleanConf / nTest).toFixed(2)}%, ` +
  `freivalds ${(100 * cleanFrei / nTest).toFixed(2)}%`
);

const GROUPS = {
  sign:          { first: 31, last: 31 },
  exponent:      { first: 23, last: 30 },
  mantissa_high: { first: 13, last: 22 },
  mantissa_low:  { first: 0,  last: 12 }, 

};

const asFloat = new Float32Array(1);
const asBits = new Uint32Array(asFloat.buffer);

function flipBit(values, position, bit) {
  const copy = Float32Array.from(values);
  asFloat[0] = copy[position];
  asBits[0] = (asBits[0] ^ (1 << bit)) >>> 0;
  copy[position] = asFloat[0];
  return copy;
}

const rows = ['group,bit,sample,element,harmful,nonfinite,conf_alarm,freivalds_alarm'];
const stats = {};

for (const group of Object.keys(GROUPS)) {
  const { first, last } = GROUPS[group];

  const s = {
    trials: 0,
    harmful: 0,
    broken: 0,
    confCaught: 0,
    freiCaught: 0,
    harmless: 0,
    confOnHarmless: 0,
    freiOnHarmless: 0,
  };

  for (let t = 0; t < TRIALS; t++)   {
    const sample = randomInt(nTest);
    const position = randomInt(HIDDEN);
    const bit = first + randomInt(last - first + 1);

    const badZ = flipBit(cleanZ[sample], position, bit);
    const result = finish(badZ);

    const harmful = result.broken || result.digit !== cleanPred[sample].digit;
    const conf = confAlarm(result);
    const frei = freiAlarm(test.images[sample], badZ);


    s.trials++;
    if (result.broken) s.broken++;

    if (harmful) {
      s.harmful++;
      if (conf) s.confCaught++;
      if (frei) s.freiCaught++;
    } else {
      s.harmless++;
      if (conf) s.confOnHarmless++;
      if (frei) s.freiOnHarmless++;
      }

    rows.push([
      group, bit, sample, position,
      Number(harmful), Number(result.broken), Number(conf), Number(frei),
    ].join(','));
  }

  stats[group] = s;
}

function timeRun(mode) {
  const REPEATS = 20;
  let alarms = 0;
  const start = performance.now();

  for (let r = 0; r < REPEATS; r++) {
    for (let s = 0; s < nTest; s++) {
      const pixels = test.images[s];
      const z = layer1(pixels);
      const result = finish(z);
      if (mode === 'confidence' && confAlarm(result)) alarms++;
      if (mode === 'freivalds' && freiAlarm(pixels, z)) alarms++;
    }
  }

  return { ms: performance.now() - start, alarms };
}

function median(values) {
  const sorted = [...values].sort((a, b) => a - b);
  return sorted[Math.floor(sorted.length / 2)];
}

timeRun('none');

const times = { none: [], confidence: [], freivalds: [] };
for (let i = 0; i < 7; i++) {
  times.none.push(timeRun('none').ms);
  times.confidence.push(timeRun('confidence').ms);
  times.freivalds.push(timeRun('freivalds').ms);
}

const baseTime = median(times.none);
const confExtra = 100 * (median(times.confidence) - baseTime) / baseTime;
const freiExtra = 100 * (median(times.freivalds) - baseTime) / baseTime;

function wilson(hits, total) {
  if (total === 0) return [NaN, NaN];
  const z = 1.96;
  const p = hits / total;
  const d = 1 + (z * z) / total;
  const center = (p + (z * z) / (2 * total)) / d;
  const half = (z * Math.sqrt((p * (1 - p)) / total + (z * z) / (4 * total * total))) / d;
  return [center - half, center + half];

}

function percent(part, total) {
  if (total === 0) return 'NA';
  return (100 * part / total).toFixed(1);


}

function  range(part, total) {
  if (total === 0) return 'NA';

  const   [low, high] = wilson(part, total);
  return  `${(100 * low).toFixed(1)}-${(100 * high).toFixed(1)}`;

}

const  summary =  [
  'group,n,harmful_rate_%,nonfinite,conf_caught_%,conf_CI95,freivalds_caught_%,freivalds_CI95,' +
  'conf_false_alarm_on_harmless_%,freivalds_false_alarm_on_harmless_%',
];

console.log('\ngroup          n  harmful%  conf_caught%  freiv_caught%  (harmful count)');

for (const group of Object.keys(stats)) {
  const s = stats[group];

  summary.push([
    group,
    s.trials,
    percent(s.harmful, s.trials),
    s.broken,
    percent(s.confCaught, s.harmful),
    range(s.confCaught, s.harmful),
    percent(s.freiCaught, s.harmful),
    range(s.freiCaught, s.harmful),
    percent(s.confOnHarmless, s.harmless),
    percent(s.freiOnHarmless, s.harmless),
  ].join(','));

  console.log (
    group.padEnd(14) + ' ' +
    String(s.trials).padStart(4) + '  ' +
    percent(s.harmful, s.trials).padStart(7) + '  ' +
    percent(s.confCaught, s.harmful).padStart(11) + '  ' +
    percent(s.freiCaught, s.harmful).padStart(12) + '   ' +
    `(${s.harmful})`

  );

}


console.log  (
  `\ntime overhead vs plain forward: confidence ${confExtra.toFixed(1)}%, ` +
  `freivalds ${freiExtra.toFixed(1)}%`
);

const  meta =   [

  `seed,${SEED}`,
  `trials_per_group,${TRIALS}`,
  `epochs,${EPOCHS}`,
  `lr,${LEARNING_RATE}`,
  `test_accuracy,${accuracy.toFixed(4)}`,
  `conf_threshold_tau,${threshold.toFixed(6)}`,
  `freivalds_rel_tol,${TOLERANCE}`,
  `clean_false_alarm_conf_%,${(100 * cleanConf / nTest).toFixed(2)}`,
  `clean_false_alarm_freivalds_%,${(100 * cleanFrei / nTest).toFixed(2)}`,
  `overhead_conf_%,${confExtra.toFixed(2)}`,
  `overhead_freivalds_%,${freiExtra.toFixed(2)}`,
  `node,${process.version}`,
];

const  resultsFolder = path.join(__dirname, 'results');

fs.mkdirSync(resultsFolder, { recursive: true });
fs.writeFileSync(path.join(resultsFolder, 'trials.csv'), rows.join('\n') + '\n');

fs.writeFileSync(path.join(resultsFolder, 'summary.csv'), summary.join('\n') + '\n');
fs.writeFileSync(path.join(resultsFolder, 'meta.csv'), meta.join('\n') + '\n');

console.log('\nSaved: results/trials.csv, results/summary.csv, results/meta.csv');