const video = document.getElementById("video");
const overlay = document.getElementById("overlay");
const statusEl = document.getElementById("status");
const progressEl = document.getElementById("progress");
const ageEl = document.getElementById("age");
const spreadEl = document.getElementById("spread");
const shapeEl = document.getElementById("shape");
const ratioEl = document.getElementById("ratio");
const eyesEl = document.getElementById("eyes");
const landmarksEl = document.getElementById("landmarks");
const detectionEl = document.getElementById("detection");
const scanLine = document.getElementById("scanLine");
const startBtn = document.getElementById("startBtn");
const switchBtn = document.getElementById("switchBtn");
const brightnessBtn = document.getElementById("brightnessBtn");
const scanBtn = document.getElementById("scanBtn");

const FRAMES_TO_SAMPLE = 10;
const SAMPLE_DELAY_MS = 180;

let modelsLoaded = false;
let cameraStream = null;
let usingFrontCamera = true;
let brightnessTimer = null;
let autoBrightness = false;
let scanning = false;

async function loadModels() {
  statusEl.textContent = "Loading AI models...";
  const modelUrl = "https://cdn.jsdelivr.net/npm/@vladmandic/face-api/model/";
  await faceapi.nets.tinyFaceDetector.loadFromUri(modelUrl);
  await faceapi.nets.faceLandmark68Net.loadFromUri(modelUrl);
  await faceapi.nets.ageGenderNet.loadFromUri(modelUrl);
  modelsLoaded = true;
  startBtn.disabled = false;
  statusEl.textContent = "Models ready. Start the camera.";
}

async function openCamera() {
  if (cameraStream) {
    cameraStream.getTracks().forEach(track => track.stop());
    cameraStream = null;
  }

  try {
    statusEl.textContent = usingFrontCamera ? "Opening front camera..." : "Opening back camera...";
    const constraints = {
      audio: false,
      video: usingFrontCamera
        ? { facingMode: "user" }
        : { facingMode: { ideal: "environment" } }
    };
    cameraStream = await navigator.mediaDevices.getUserMedia(constraints);
    video.srcObject = cameraStream;

    await new Promise(resolve => {
      if (video.readyState >= 1) resolve();
      else video.onloadedmetadata = resolve;
    });
    await video.play();

    overlay.width = video.videoWidth;
    overlay.height = video.videoHeight;
    video.style.transform = usingFrontCamera ? "scaleX(-1)" : "none";
    switchBtn.textContent = usingFrontCamera ? "↻ Back camera" : "↻ Front camera";
    scanBtn.disabled = false;
    brightnessBtn.disabled = false;
    statusEl.textContent = "Camera ready. Keep your face steady and scan.";
  } catch (error) {
    statusEl.textContent = "Camera error: " + error.message;
  }
}

async function startCamera() {
  startBtn.disabled = true;
  try {
    await openCamera();
    switchBtn.disabled = false;
  } finally {
    startBtn.disabled = false;
  }
}

async function switchCamera() {
  if (!cameraStream || scanning) return;
  switchBtn.disabled = true;
  usingFrontCamera = !usingFrontCamera;
  try {
    await openCamera();
  } finally {
    switchBtn.disabled = false;
  }
}

function setAutoBrightness(enabled) {
  autoBrightness = enabled;
  brightnessBtn.textContent = enabled ? "☀️ Auto brightness: ON" : "☀️ Auto brightness: OFF";
  if (brightnessTimer) clearInterval(brightnessTimer);
  brightnessTimer = null;

  if (!enabled) {
    video.style.filter = "brightness(1)";
    return;
  }

  const sample = document.createElement("canvas");
  const sampleCtx = sample.getContext("2d", { willReadFrequently: true });
  sample.width = 32;
  sample.height = 24;

  brightnessTimer = setInterval(() => {
    if (video.readyState < 2) return;
    sampleCtx.drawImage(video, 0, 0, sample.width, sample.height);
    const pixels = sampleCtx.getImageData(0, 0, sample.width, sample.height).data;
    let total = 0;
    for (let i = 0; i < pixels.length; i += 4) {
      total += pixels[i] * 0.299 + pixels[i + 1] * 0.587 + pixels[i + 2] * 0.114;
    }
    const average = total / (pixels.length / 4);
    const value = Math.max(0.85, Math.min(1.65, 145 / Math.max(average, 35)));
    video.style.filter = `brightness(${value.toFixed(2)})`;
  }, 700);
}

const distance = (p, a, b) => Math.hypot(p[a].x - p[b].x, p[a].y - p[b].y);

function analyzeFace(landmarks) {
  const p = landmarks.positions;
  const jaw = distance(p, 0, 16);
  const height = distance(p, 8, 27);
  const cheeks = distance(p, 1, 15);
  const eyeGap = distance(p, 36, 45);

  if (!jaw || !height) return { shape: "Unable to estimate", ratio: "—", eyes: "—" };

  const hw = height / jaw;
  const cheekJaw = cheeks / jaw;
  let shape = "Oval / broad-like";
  if (hw > 1.45) shape = "Oblong / oval-like";
  else if (hw > 1.25 && cheekJaw > 1.05) shape = "Oval-like";
  else if (hw < 1.12) shape = "Round / broad-like";

  return {
    shape,
    ratio: hw.toFixed(2),
    eyes: (eyeGap / jaw).toFixed(2) + " (relative ratio)"
  };
}

function median(values) {
  const sorted = [...values].sort((a, b) => a - b);
  const middle = Math.floor(sorted.length / 2);
  return sorted.length % 2
    ? sorted[middle]
    : (sorted[middle - 1] + sorted[middle]) / 2;
}

function percentile(values, fraction) {
  const sorted = [...values].sort((a, b) => a - b);
  const index = (sorted.length - 1) * fraction;
  const lower = Math.floor(index);
  const upper = Math.ceil(index);
  if (lower === upper) return sorted[lower];
  return sorted[lower] + (sorted[upper] - sorted[lower]) * (index - lower);
}

const wait = ms => new Promise(resolve => setTimeout(resolve, ms));

async function scanFace() {
  if (!modelsLoaded || video.readyState < 2 || scanning) {
    statusEl.textContent = "Start the camera first.";
    return;
  }

  scanning = true;
  scanBtn.disabled = true;
  switchBtn.disabled = true;
  scanLine.style.display = "block";
  statusEl.textContent = "Taking 10 face samples. Keep still...";
  progressEl.textContent = "Preparing scan...";
  [ageEl, spreadEl, shapeEl, ratioEl, eyesEl, landmarksEl].forEach(el => el.textContent = "—");
  detectionEl.textContent = "Scanning";

  const ageSamples = [];
  const shapeSamples = [];
  const ratioSamples = [];
  const eyeSamples = [];
  let lastFace = null;
  let facesSeen = 0;

  try {
    for (let i = 0; i < FRAMES_TO_SAMPLE; i++) {
      progressEl.textContent = `Analyzing frame ${i + 1} of ${FRAMES_TO_SAMPLE}...`;

      const results = await faceapi
        .detectAllFaces(video, new faceapi.TinyFaceDetectorOptions({
          inputSize: 320,
          scoreThreshold: 0.5
        }))
        .withFaceLandmarks()
        .withAgeAndGender();

      if (results.length) {
        facesSeen += 1;
        const face = results.sort((a, b) =>
          (b.detection.box.width * b.detection.box.height) -
          (a.detection.box.width * a.detection.box.height)
        )[0];

        ageSamples.push(face.age);
        const analysis = analyzeFace(face.landmarks);
        shapeSamples.push(analysis.shape);
        if (analysis.ratio !== "—") ratioSamples.push(Number(analysis.ratio));
        if (analysis.eyes !== "—") eyeSamples.push(Number.parseFloat(analysis.eyes));
        lastFace = face;
      }
      if (i < FRAMES_TO_SAMPLE - 1) await wait(SAMPLE_DELAY_MS);
    }

    const ctx = overlay.getContext("2d");
    ctx.clearRect(0, 0, overlay.width, overlay.height);

    if (!ageSamples.length || !lastFace) {
      detectionEl.textContent = "No face found";
      statusEl.textContent = "No face detected. Improve lighting and face the camera.";
      progressEl.textContent = "No usable frames were captured.";
      return;
    }

    // Median reduces the effect of one unusually high or low frame estimate.
    const middleAge = median(ageSamples);
    const lowAge = percentile(ageSamples, 0.2);
    const highAge = percentile(ageSamples, 0.8);
    const spread = Math.max(0, highAge - lowAge);

    ageEl.textContent = `about ${Math.round(middleAge)} years (AI estimate)`;
    spreadEl.textContent = `about ${Math.round(lowAge)}–${Math.round(highAge)} years across samples`;

    const counts = {};
    for (const label of shapeSamples) counts[label] = (counts[label] || 0) + 1;
    const commonShape = Object.entries(counts).sort((a, b) => b[1] - a[1])[0];
    shapeEl.textContent = commonShape ? commonShape[0] : "Unable to estimate";

    ratioEl.textContent = ratioSamples.length
      ? median(ratioSamples).toFixed(2) : "—";
    eyesEl.textContent = eyeSamples.length
      ? median(eyeSamples).toFixed(2) + " (relative ratio)" : "—";
    landmarksEl.textContent = "68 points per successful frame";

    const box = lastFace.detection.box;
    ctx.strokeStyle = "#00e5ff";
    ctx.lineWidth = Math.max(2, overlay.width / 240);
    ctx.strokeRect(box.x, box.y, box.width, box.height);
    ctx.fillStyle = "#ffe66d";
    lastFace.landmarks.positions.forEach(point => {
      ctx.beginPath();
      ctx.arc(point.x, point.y, Math.max(2, overlay.width / 320), 0, Math.PI * 2);
      ctx.fill();
    });

    detectionEl.textContent = `${facesSeen} of ${FRAMES_TO_SAMPLE} frames had a detected face`;
    progressEl.textContent = `Combined ${ageSamples.length} valid age estimates using the median.`;
    statusEl.textContent = spread > 12
      ? "Scan complete, but estimates varied a lot. Treat the result cautiously."
      : "Scan complete. This is still only a rough AI guess.";
  } catch (error) {
    statusEl.textContent = "Scan failed: " + error.message;
    progressEl.textContent = "";
  } finally {
    scanLine.style.display = "none";
    scanBtn.disabled = false;
    switchBtn.disabled = false;
    scanning = false;
  }
}

document.getElementById("saveHeightBtn").addEventListener("click", () => {
  const value = Number(document.getElementById("heightInput").value);
  const output = document.getElementById("heightResult");
  if (!Number.isFinite(value) || value < 50 || value > 250) {
    output.textContent = "Enter a measured height between 50 and 250 cm.";
    return;
  }
  output.textContent = value + " cm (user-entered)";
});

startBtn.addEventListener("click", startCamera);
switchBtn.addEventListener("click", switchCamera);
scanBtn.addEventListener("click", scanFace);
brightnessBtn.addEventListener("click", () => setAutoBrightness(!autoBrightness));

loadModels().catch(error => {
  statusEl.textContent = "Could not load AI models. Check internet and refresh.";
  console.error(error);
});

window.addEventListener("beforeunload", () => {
  if (cameraStream) cameraStream.getTracks().forEach(track => track.stop());
  if (brightnessTimer) clearInterval(brightnessTimer);
});
