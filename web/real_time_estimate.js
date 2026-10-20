(() => {
const cameraPrompt = document.getElementById("real_time_estimate_prompt");
const cameraVideo = document.getElementById("real_time_estimate_video");
const cameraPanel = document.getElementById("real_time_estimate_panel");
const cameraOptions = document.getElementById("camera_options");
const liveLoadingFilename = document.getElementById("real_time_estimate_loading_filename");
const liveToggle = document.getElementById("real_time_estimate_toggle");
const liveStatus = document.getElementById("real_time_estimate_live_status");
const liveCountdown = document.getElementById("real_time_estimate_countdown");
const liveCountdownNumber = document.getElementById("real_time_estimate_countdown_number");
const liveStop = document.getElementById("real_time_estimate_stop");
const adviceList = document.getElementById("advice_list");

const clipDurationsMs = { squat: 3400, side_bend: 3400, plank: 3400 };
let clipDurationMs = clipDurationsMs.squat;
const countdownSeconds = 5;

const resultFields = {
  filename: document.getElementById("result_filename"),
  score: document.getElementById("result_score"),
  label: document.getElementById("result_label"),
  size: document.getElementById("result_size"),
  duration: document.getElementById("result_duration"),
  confidence: document.getElementById("result_confidence"),
  frames: document.getElementById("result_frames"),
  model: document.getElementById("result_model"),
  probLow: document.getElementById("prob_low"),
  probMid: document.getElementById("prob_mid"),
  probHigh: document.getElementById("prob_high")
};

let currentCameraStream = null;
let currentRecorder = null;
let activeUploadController = null;
let isRealtimeRunning = false;
let isSendingClip = false;
let clipIndex = 0;
let realtimeRunId = 0;
let realtimeExercise = "squat";

function updateLiveStatus(message) {
  if (liveStatus) {
    liveStatus.textContent = message;
    liveStatus.style.display = message ? "block" : "";
  }
}

function updateCountdown(secondsLeft) {
  if (!liveCountdown || !liveCountdownNumber) {
    return;
  }

  if (secondsLeft > 0) {
    liveCountdownNumber.textContent = String(secondsLeft);
    liveCountdown.hidden = false;
    return;
  }

  liveCountdown.hidden = true;
}

function wait(ms) {
  return new Promise(function (resolve) {
    window.setTimeout(resolve, ms);
  });
}

function getSelectedModelSize() {
  const selected = document.querySelector("input[name='pose_model_size']:checked");
  return selected ? selected.value : "large";
}

function setRealtimeState(state, keepResult) {
  if (!cameraPanel) {
    return;
  }

  cameraPanel.classList.toggle("is-loading", state === "loading");

  if (state === "result" || keepResult) {
    cameraPanel.classList.add("has-result");
  } else {
    cameraPanel.classList.remove("has-result");
  }
}

function formatBytes(bytes) {
  if (bytes >= 1024 * 1024) {
    return (bytes / 1024 / 1024).toFixed(1) + " MB";
  }
  if (bytes >= 1024) {
    return (bytes / 1024).toFixed(1) + " KB";
  }
  return bytes + " B";
}

function formatDuration(seconds) {
  return Number(seconds).toFixed(1) + "s";
}

function formatPercent(value) {
  if (value == null) return "--";
  const numeric = Number(value);
  if (!Number.isFinite(numeric)) {
    return "--";
  }
  return (numeric * 100).toFixed(1) + "%";
}

function getSupportedRecorderMimeType() {
  const candidates = [
    "video/webm;codecs=vp9",
    "video/webm;codecs=vp8",
    "video/webm",
    "video/mp4"
  ];

  return candidates.find(function (mimeType) {
    return window.MediaRecorder && MediaRecorder.isTypeSupported(mimeType);
  }) || "";
}

function getExtensionFromMimeType(mimeType) {
  return mimeType.includes("mp4") ? "mp4" : "webm";
}

function getCameraErrorMessage(error) {
  if (!window.isSecureContext) {
    return "Camera needs HTTPS or localhost. Open http://localhost:8000/real_time_estimate.html";
  }

  if (error.name === "NotAllowedError" || error.name === "SecurityError") {
    return "Camera permission was blocked. Please allow camera permission in the browser address bar.";
  }

  if (error.name === "NotFoundError" || error.name === "DevicesNotFoundError") {
    return "No camera was found on this device.";
  }

  if (error.name === "NotReadableError" || error.name === "TrackStartError") {
    return "The camera is busy or blocked by another app. Close other camera apps and try again.";
  }

  if (error.name === "OverconstrainedError") {
    return "The selected camera settings are not supported.";
  }

  return "Camera error: " + error.name + " - " + error.message;
}

function getSelectedDeviceId() {
  const selectedCamera = document.querySelector("input[name='camera_device']:checked");
  return selectedCamera ? selectedCamera.value : "";
}

function stopCurrentCamera() {
  if (!currentCameraStream) {
    return;
  }

  currentCameraStream.getTracks().forEach(function (track) {
    track.stop();
  });

  currentCameraStream = null;
}

async function openCamera() {
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    alert("This browser does not support camera access. Please use Chrome, Edge, or Safari.");
    return;
  }

  updateLiveStatus("正在要求相機權限...");

  try {
    const selectedDeviceId = getSelectedDeviceId();
    const videoConstraints = selectedDeviceId
      ? { deviceId: { exact: selectedDeviceId } }
      : true;

    stopCurrentCamera();
    const stream = await navigator.mediaDevices.getUserMedia({
      video: videoConstraints,
      audio: false
    });

    currentCameraStream = stream;
    cameraVideo.srcObject = stream;
    cameraPanel.classList.add("camera-active");
    await cameraVideo.play();
    window.poseVisualizer?.setCameraActive();
    updateLiveStatus("相機已啟動，5 秒後開始錄製。");
    await renderCameraOptions(selectedDeviceId);
    startRealtimeLoop();
  } catch (error) {
    console.error("Camera open failed:", error);
    alert(getCameraErrorMessage(error));
  }
}

function stopRealtimeLoop() {
  isRealtimeRunning = false;
  realtimeRunId += 1;
  updateCountdown(0);

  if (activeUploadController) {
    activeUploadController.abort();
    activeUploadController = null;
  }
  isSendingClip = false;

  if (currentRecorder && currentRecorder.state !== "inactive") {
    currentRecorder.stop();
  }

  if (liveToggle) {
    liveToggle.textContent = "開始即時估測";
  }

  updateLiveStatus("即時估測已停止。");
  setRealtimeState("idle", cameraPanel.classList.contains("has-result"));
}

function startRealtimeLoop() {
  if (!currentCameraStream || isRealtimeRunning) {
    return;
  }

  if (!window.MediaRecorder) {
    alert("This browser does not support MediaRecorder. Please use Chrome or Edge.");
    return;
  }

  isRealtimeRunning = true;
  realtimeExercise = getSelectedExercise();
  clipDurationMs = clipDurationsMs[realtimeExercise];
  realtimeRunId += 1;
  const runId = realtimeRunId;

  if (liveToggle) {
    liveToggle.textContent = "停止即時估測";
  }

  runCountdownThenRecord(runId);
}

async function runCountdownThenRecord(runId) {
  for (let secondsLeft = countdownSeconds; secondsLeft > 0; secondsLeft -= 1) {
    if (!isRealtimeRunning || runId !== realtimeRunId) {
      updateCountdown(0);
      return;
    }

    updateLiveStatus(secondsLeft + " 秒後開始錄製並上傳。");
    updateCountdown(secondsLeft);
    await wait(1000);
  }

  if (!isRealtimeRunning || runId !== realtimeRunId) {
    updateCountdown(0);
    return;
  }

  updateCountdown(0);
  recordAndSendNextClip(runId);
}

function recordClip(stream, durationMs, clipNumber) {
  return new Promise(function (resolve, reject) {
    const mimeType = getSupportedRecorderMimeType();
    const chunks = [];
    let recorder;

    try {
      recorder = mimeType
        ? new MediaRecorder(stream, { mimeType: mimeType })
        : new MediaRecorder(stream);
    } catch (error) {
      reject(error);
      return;
    }

    currentRecorder = recorder;

    recorder.ondataavailable = function (event) {
      if (event.data && event.data.size > 0) {
        chunks.push(event.data);
      }
    };

    recorder.onerror = function (event) {
      reject(event.error || new Error("MediaRecorder failed."));
    };

    recorder.onstop = function () {
      if (currentRecorder === recorder) {
        currentRecorder = null;
      }

      if (chunks.length === 0) {
        resolve(null);
        return;
      }

      const blobType = mimeType || chunks[0]?.type || "video/webm";
      const extension = getExtensionFromMimeType(blobType);
      const blob = new Blob(chunks, { type: blobType });
      const file = new File(
        [blob],
        "real_time_clip_" + String(clipNumber).padStart(4, "0") + "." + extension,
        { type: blobType }
      );

      resolve(file);
    };

    recorder.start();

    window.setTimeout(function () {
      if (recorder.state !== "inactive") {
        recorder.stop();
      }
    }, durationMs);
  });
}

async function recordAndSendNextClip(runId) {
  if (
    !isRealtimeRunning ||
    runId !== realtimeRunId ||
    isSendingClip ||
    !currentCameraStream
  ) {
    return;
  }

  try {
    clipIndex += 1;
    const exercise = realtimeExercise;
    const modelSize = getSelectedModelSize();
    updateLiveStatus("正在錄製第 " + clipIndex + " 段 " + clipDurationMs / 1000 + " 秒影片...");
    const file = await recordClip(currentCameraStream, clipDurationMs, clipIndex);

    if (!file) {
      if (isRealtimeRunning) {
        throw new Error("No recorded video data.");
      }
      return;
    }

    if (!isRealtimeRunning || runId !== realtimeRunId) {
      return;
    }

    updateLiveStatus(
      "第 " + clipIndex + " 段錄製完成，大小 " + formatBytes(file.size) + "，準備送出..."
    );
    await sendRealtimeClip(file, runId, exercise, modelSize);
  } catch (error) {
    if (runId !== realtimeRunId) {
      return;
    }
    if (!isRealtimeRunning || error.name === "AbortError") {
      updateLiveStatus("即時估測已停止。");
      return;
    }

    console.error("Real-time estimate failed:", error);
    stopRealtimeLoop();
    setRealtimeState("result", true);
    alert("Real-time estimate failed: " + error.message);
    return;
  }

  if (isRealtimeRunning && runId === realtimeRunId) {
    recordAndSendNextClip(runId);
  }
}

async function sendRealtimeClip(file, runId, exercise, modelSize) {
  if (!isRealtimeRunning || runId !== realtimeRunId) {
    return;
  }

  const formData = new FormData();
  formData.append("video", file);
  formData.append("model_size", modelSize);
  formData.append("exercise", exercise);

  isSendingClip = true;
  const uploadController = new AbortController();
  activeUploadController = uploadController;
  updateLiveStatus("正在送出第 " + clipIndex + " 段影片並等待模型回傳...");
  setRealtimeState("loading", cameraPanel.classList.contains("has-result"));

  if (liveLoadingFilename) {
    liveLoadingFilename.textContent = file.name;
  }

  try {
    const response = await fetch("/real-time-estimate", {
      method: "POST",
      body: formData,
      signal: uploadController.signal
    });
    const data = await response.json();

    if (!response.ok) {
      throw new Error(data.error || data.message || "Inference failed.");
    }

    if (isRealtimeRunning && runId === realtimeRunId) {
      window.latestRealtimeEstimateResponse = data;
      window.latestRealtimeAssessment = data.assessment || null;
      renderResult(data, file);
    }
  } finally {
    if (activeUploadController === uploadController) {
      isSendingClip = false;
      activeUploadController = null;
    }
  }
}

function renderAdvice(assessment, exercise) {
  if (window.exerciseFeedback?.render(assessment, exercise, adviceList)) return;
  if (!adviceList) {
    return;
  }

  adviceList.innerHTML = "";

  const notes = assessment?.summary?.notes || [];

  if (notes.length === 0) {
    const item = document.createElement("div");
    item.className = "advice-item advice-good";

    item.innerHTML = `
      <div class="advice-icon">✓</div>

      <div class="advice-content">
        <strong>目前沒有偵測到明顯問題</strong>
        <p>請繼續保持穩定的動作與節奏。</p>
      </div>
    `;

    adviceList.appendChild(item);
    return;
  }

  notes.forEach(function (note) {
    const advice = convertNoteToAdvice(note);

    const item = document.createElement("div");
    item.className = "advice-item";

    item.innerHTML = `
      <div class="advice-icon">!</div>

      <div class="advice-content">
        <strong>${advice.title}</strong>
        <p>${advice.message}</p>
      </div>
    `;

    adviceList.appendChild(item);
  });
}


function convertNoteToAdvice(note) {
  const text = String(note).toLowerCase();

  if (text.includes("below target depth")) {
    return {
      title: "下蹲深度不足",
      message: withAdviceRepPrefix(
        note,
        "下蹲時可以再降低臀部位置，讓膝關節達到較完整的彎曲幅度。"
      )
    };
  }

  if (text.includes("exceeded target depth")) {
    return {
      title: "下蹲深度過深",
      message: withAdviceRepPrefix(
        note,
        "目前下蹲幅度較深，建議控制下蹲深度並維持穩定姿勢。"
      )
    };
  }

  if (text.includes("trunk forward tilt")) {
    return {
      title: "上半身前傾過多",
      message: withAdviceRepPrefix(
        note,
        "下蹲時保持胸口抬起並收緊核心，避免身體過度向前傾。"
      )
    };
  }

  if (
    text.includes("wrist is not held near shoulder level")
  ) {
    return {
      title: "手臂位置需要調整",
      message: withAdviceRepPrefix(
        note,
        "建議保持手腕接近肩膀高度，讓上半身姿勢更加穩定。"
      )
    };
  }

  if (
    text.includes("elbow is not extended")
  ) {
    return {
      title: "手肘沒有完全伸展",
      message: withAdviceRepPrefix(
        note,
        "進行動作時可以將手肘伸直，維持較穩定的手臂姿勢。"
      )
    };
  }

  if (text.includes("rhythm variability is high")) {
    return {
      title: "動作節奏不穩定",
      message: withAdviceRepPrefix(
        note,
        "建議維持較一致的下蹲與起身速度，避免忽快忽慢。"
      )
    };
  }

  if (
    text.includes("camera") ||
    text.includes("keypoint")
  ) {
    return {
      title: "姿勢辨識不完整",
      message: withAdviceRepPrefix(
        note,
        "請確認身體完整出現在畫面中，並避免遮擋關節位置。"
      )
    };
  }

  return {
    title: "動作提醒",
    message: withAdviceRepPrefix(note, removeAdviceRepPrefix(note))
  };
}

function getAdviceRepPrefix(note) {
  const match = String(note).match(/^Reps?\s+([\d,\s]+):/i);
  if (!match) {
    return "";
  }

  const reps = match[1]
    .split(",")
    .map(function (rep) {
      return rep.trim();
    })
    .filter(Boolean);

  return reps.length ? "第 " + reps.join("、") + " 下：" : "";
}

function removeAdviceRepPrefix(note) {
  return String(note).replace(/^Reps?\s+[\d,\s]+:\s*/i, "");
}

function withAdviceRepPrefix(note, message) {
  return getAdviceRepPrefix(note) + message;
}

function renderResult(data, file) {
  resultFields.filename.textContent = file.name;
  resultFields.score.textContent = formatScore(data.score);
  resultFields.label.textContent = data.predicted_label_name ?? "--";
  resultFields.size.textContent = formatBytes(file.size);
  resultFields.duration.textContent = formatDuration(clipDurationMs / 1000);
  resultFields.confidence.textContent = formatPercent(data.confidence);
  resultFields.frames.textContent = data.total_frames ?? "--";
  resultFields.model.textContent = data.pose_model_size ?? getSelectedModelSize();
  resultFields.probLow.textContent = formatPercent(data.probabilities && data.probabilities.low);
  resultFields.probMid.textContent = formatPercent(data.probabilities && data.probabilities.mid);
  resultFields.probHigh.textContent = formatPercent(data.probabilities && data.probabilities.high);
  updatePlankScoreNotice(data.exercise);
  renderAdvice(data.assessment, data.exercise);
  window.poseVisualizer?.setAnimation(
    data.pose_animation,
    data.corrected_pose,
    data.assessment,
    clipIndex,
    data.exercise
  );

  updateLiveStatus("第 " + clipIndex + " 段分析完成，正在準備下一段...");
  setRealtimeState("result", true);
}

async function renderCameraOptions(selectedDeviceId) {
  if (!cameraOptions || !navigator.mediaDevices || !navigator.mediaDevices.enumerateDevices) {
    return;
  }

  const devices = await navigator.mediaDevices.enumerateDevices();
  const videoDevices = devices.filter(function (device) {
    return device.kind === "videoinput";
  });

  if (videoDevices.length === 0) {
    cameraOptions.innerHTML = "";
    return;
  }

  const activeDeviceId = selectedDeviceId || videoDevices[0].deviceId;

  cameraOptions.replaceChildren();

  videoDevices.forEach(function (device, index) {
    const deviceName = device.label || "Camera " + (index + 1);
    const label = document.createElement("label");
    const input = document.createElement("input");
    const name = document.createElement("span");
    const description = document.createElement("small");

    label.className = "camera-option";
    input.type = "radio";
    input.name = "camera_device";
    input.value = device.deviceId;
    input.checked = device.deviceId === activeDeviceId;
    name.className = "camera-name";
    name.textContent = deviceName;
    description.textContent = "Camera device";

    label.append(input, name, description);
    cameraOptions.append(label);
  });
}

if (cameraPrompt && cameraVideo && cameraPanel) {
  cameraPrompt.addEventListener("click", openCamera);

  cameraPrompt.addEventListener("keydown", function (event) {
    if (event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      openCamera();
    }
  });
}

if (cameraOptions) {
  renderCameraOptions("");

  cameraOptions.addEventListener("change", function () {
    if (cameraPanel && cameraPanel.classList.contains("camera-active")) {
      stopRealtimeLoop();
      openCamera();
    }
  });
}

if (liveToggle) {
  liveToggle.addEventListener("click", function () {
    if (isRealtimeRunning) {
      stopRealtimeLoop();
      return;
    }

    if (currentCameraStream) {
      startRealtimeLoop();
    } else {
      openCamera();
    }
  });
}

if (liveStop) {
  liveStop.addEventListener("click", stopRealtimeLoop);
}

document.querySelectorAll(".realtime-exercise-card").forEach(function (card) {
  card.addEventListener("click", function () {
    if (isRealtimeRunning && normalizeExercise(card.dataset.exercise) !== realtimeExercise) {
      stopRealtimeLoop();
    }
  });
});

})();
