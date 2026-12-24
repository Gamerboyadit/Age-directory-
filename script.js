const video = document.getElementById("video");
const overlay = document.getElementById("overlay");
const statusEl = document.getElementById("status");
const ageEl = document.getElementById("age");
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

let modelsLoaded = false;
let cameraStream = null;
let usingFrontCamera = true;
let autoBrightness = false;
let brightnessTimer = null;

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
    statusEl.textContent = usingFrontCamera
      ? "Opening front camera..." : "Opening back camera...";

    cameraStream = await navigator.mediaDevices.getUserMedia({
      audio: false,
      video: {
        facingMode: usingFrontCamera ? "user" : { exact: "environment" }
      }
    });

    video.srcObject = cameraStream;
    await new Promise(resolve => {
      if (video.readyState >= 1) resolve();
      else video.onloadedmetadata = resolve;
    });
    await video.play();

    overlay.width = video.videoWidth;
    overlay.height = video.videoHeight;

    // Mirror only the front-camera preview.
    video.style.transform = usingFrontCamera ? "scaleX(-1)" : "none";
    switchBtn.textContent = usingFrontCamera ? "↻ Back camera" : "↻ Front camera";
    scanBtn.disabled = false;
    brightnessBtn.disabled = false;
    statusEl.textContent = "Camera ready. Center the face and scan.";
  } catch (error) {
    // Some devices do not expose an exact environment camera constraint.
    if (!usingFrontCamera) {
      statusEl.textContent =
        "Back camera unavailable on this browser/device. Try switching again.";
    } else {
      statusEl.textContent = "Could not start camera: " + error.message;
    }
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
  if (!cameraStream) return;
  usingFrontCamera = !usingFrontCamera;
  switchBtn.disabled = true;
  try {
    await openCamera();
  } finally {
    switchBtn.disabled = false;
  }
}

function setAutoBrightness(enabled) {
  autoBrightness = enabled;
  brightnessBtn.textContent = enabled
    ? "☀️ Auto brightness: ON"
    : "☀️ Auto brightness: OFF";

  if (brightnessTimer) {
    clearInterval(brightnessTimer);
    brightnessTimer = null;
  }

  if (!enabled) {
    video.style.filter = "brightness(1)";
    return;
  }

  // This adjusts preview brightness in software; it does not change
  // the phone's hardware screen brightness or camera exposure.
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
      total += (pixels[i] * 0.299 + pixels[i + 1] * 0.587 + pixels[i + 2] * 0.114);
    }
    const average = total / (pixels.length / 4);
    const brightness = Math.max(0.85, Math.min(1.65, 145 / Math.max(average, 35)));
    video.style.filter = `brightness(${brightness.toFixed(2)})`;
  }, 700);
}

function distance(points, a, b) {
  return Math.hypot(
    points[a].x - points[b].x,
    points[a].y - points[b].y
  );
}

function analyzeFace(landmarks) {
  const p = landmarks.positions;
  const jawWidth = distance(p, 0, 16);
  const faceHeight = distance(p, 8, 27);
  const cheekWidth = distance(p, 1, 15);
  const eyeDistance = distance(p, 36, 45);

  if (!jawWidth || !faceHeight) {
    return { shape: "Unable to estimate", ratio: "—", eyes: "—" };
  }

  const ratio = faceHeight / jawWidth;
  const cheekJaw = cheekWidth / jawWidth;

  let shape;
  if (ratio > 1.45) shape = "Oblong / oval-like";
  else if (ratio > 1.25 && cheekJaw > 1.05) shape = "Oval-like";
  else if (ratio < 1.12) shape = "Round / broad-like";
  else shape = "Oval / broad-like";

  return {
    shape,
    ratio: ratio.toFixed(2),
    eyes: (eyeDistance / jawWidth).toFixed(2) + " (relative ratio)"
  };
}

async function scanFace() {
  if (!modelsLoaded || video.readyState < 2) {
    statusEl.textContent = "Start the camera first.";
    return;
  }

  scanBtn.disabled = true;
  scanLine.style.display = "block";
  statusEl.textContent = "Scanning face landmarks...";
  [ageEl, shapeEl, ratioEl, eyesEl, landmarksEl].forEach(el => el.textContent = "—");
  detectionEl.textContent = "Scanning";

  try {
    const results = await faceapi
      .detectAllFaces(video, new faceapi.TinyFaceDetectorOptions())
      .withFaceLandmarks()
      .withAgeAndGender();

    const ctx = overlay.getContext("2d");
    ctx.clearRect(0, 0, overlay.width, overlay.height);

    if (!results.length) {
      detectionEl.textContent = "No face found";
      statusEl.textContent = "No face detected. Try better lighting and face the camera.";
      return;
    }

    const face = results.sort((a, b) =>
      (b.detection.box.width * b.detection.box.height) -
      (a.detection.box.width * a.detection.box.height)
    )[0];

    const box = face.detection.box;
    ctx.strokeStyle = "#00e5ff";
    ctx.lineWidth = Math.max(2, overlay.width / 240);
    ctx.strokeRect(box.x, box.y, box.width, box.height);

    // Draw all 68 detected facial landmark points.
    ctx.fillStyle = "#ffe66d";
    face.landmarks.positions.forEach(point => {
      ctx.beginPath();
      ctx.arc(point.x, point.y, Math.max(2, overlay.width / 320), 0, Math.PI * 2);
      ctx.fill();
    });

    const analysis = analyzeFace(face.landmarks);
    ageEl.textContent = Math.round(face.age) + " years (AI estimate)";
    shapeEl.textContent = analysis.shape;
    ratioEl.textContent = analysis.ratio;
    eyesEl.textContent = analysis.eyes;
    landmarksEl.textContent = face.landmarks.positions.length + " / 68";
    detectionEl.textContent = results.length > 1
      ? results.length + " faces detected; largest analyzed"
      : "Face detected";
    statusEl.textContent = "Face scan complete.";
  } catch (error) {
    statusEl.textContent = "Scan failed: " + error.message;
  } finally {
    scanLine.style.display = "none";
    scanBtn.disabled = false;
  }
}

document.getElementById("saveHeightBtn").addEventListener("click", () => {
  const value = Number(document.getElementById("heightInput").value);
  const output = document.getElementById("heightResult");
  if (!Number.isFinite(value) || value < 50 || value > 250) {
    output.textContent = "Enter a valid measured height (50–250 cm).";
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
