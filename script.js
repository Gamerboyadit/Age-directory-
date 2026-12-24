const video = document.getElementById("video");
const overlay = document.getElementById("overlay");
const statusEl = document.getElementById("status");
const ageEl = document.getElementById("age");
const shapeEl = document.getElementById("shape");
const detectionEl = document.getElementById("detection");
const scanLine = document.getElementById("scanLine");
const startBtn = document.getElementById("startBtn");
const scanBtn = document.getElementById("scanBtn");

let modelsLoaded = false;
let cameraStream = null;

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

async function startCamera() {
  try {
    startBtn.disabled = true;
    statusEl.textContent = "Requesting camera permission...";

    cameraStream = await navigator.mediaDevices.getUserMedia({
      audio: false,
      video: { facingMode: "user" }
    });

    video.srcObject = cameraStream;
    await new Promise(resolve => {
      if (video.readyState >= 1) resolve();
      else video.onloadedmetadata = resolve;
    });
    await video.play();

    overlay.width = video.videoWidth;
    overlay.height = video.videoHeight;
    scanBtn.disabled = false;
    statusEl.textContent = "Camera ready. Position your face and scan.";
  } catch (error) {
    statusEl.textContent = "Could not start camera: " + error.message;
  } finally {
    startBtn.disabled = false;
  }
}

function estimateFaceShape(landmarks) {
  const points = landmarks.positions;
  const distance = (a, b) => Math.hypot(
    points[a].x - points[b].x,
    points[a].y - points[b].y
  );

  const jawWidth = distance(0, 16);
  const faceHeight = distance(8, 27);
  const cheekWidth = distance(1, 15);

  if (!jawWidth || !faceHeight || !cheekWidth) {
    return "Unable to estimate";
  }

  const heightWidth = faceHeight / jawWidth;
  const cheekJaw = cheekWidth / jawWidth;

  // A rough visual heuristic, not a reliable face-shape measurement.
  if (heightWidth > 1.45) return "Oblong / oval-like";
  if (heightWidth > 1.25 && cheekJaw > 1.05) return "Oval-like";
  if (heightWidth < 1.12) return "Round / broad-like";
  return "Oval / broad-like";
}

async function scanFace() {
  if (!modelsLoaded || video.readyState < 2) {
    statusEl.textContent = "Start the camera first.";
    return;
  }

  scanBtn.disabled = true;
  scanLine.style.display = "block";
  statusEl.textContent = "Scanning...";
  ageEl.textContent = "—";
  shapeEl.textContent = "—";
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

    ageEl.textContent = Math.round(face.age) + " years (AI estimate)";
    shapeEl.textContent = estimateFaceShape(face.landmarks);
    detectionEl.textContent = results.length > 1
      ? "Detected " + results.length + " faces"
      : "Face detected";
    statusEl.textContent = "Scan complete.";
  } catch (error) {
    statusEl.textContent = "Scan failed: " + error.message;
  } finally {
    scanLine.style.display = "none";
    scanBtn.disabled = false;
  }
}

startBtn.addEventListener("click", startCamera);
scanBtn.addEventListener("click", scanFace);

loadModels().catch(error => {
  statusEl.textContent = "Could not load AI models. Check your internet connection and refresh.";
  console.error(error);
});

window.addEventListener("beforeunload", () => {
  if (cameraStream) {
    cameraStream.getTracks().forEach(track => track.stop());
  }
});
