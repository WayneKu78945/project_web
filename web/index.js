/*const entryBar = document.querySelector(".entry_bar");

function updateEntryBar() {
  if (!entryBar) {
    return;
  }

  if (window.scrollY > 0) {
    entryBar.classList.add("scrolled");
  } else {
    entryBar.classList.remove("scrolled");
  }
}

window.addEventListener("scroll", updateEntryBar);
updateEntryBar();*/

const videoUpload = document.getElementById("upload_video");
const maxSize = 150 * 1024 * 1024;
const maxTime = 90;
const uploadPanel = document.getElementById("upload_panel");
const uploadLoadingFilename = document.getElementById("upload_loading_filename");
const uploadAgain = document.getElementById("upload_again");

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

function getSelectedModelSize() {
  const selected = document.querySelector("input[name='pose_model_size']:checked");
  return selected ? selected.value : "large";
}

function setUploadState(state) {
  if (!uploadPanel) {
    return;
  }

  uploadPanel.classList.toggle("is-loading", state === "loading");
  uploadPanel.classList.toggle("has-result", state === "result");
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
  const safeSeconds = Number.isFinite(seconds) ? seconds : 0;
  const minutes = Math.floor(safeSeconds / 60);
  const remainSeconds = Math.round(safeSeconds % 60);
  return minutes + ":" + String(remainSeconds).padStart(2, "0");
}

function formatPercent(value) {
  const numeric = Number(value);
  if (!Number.isFinite(numeric)) {
    return "--";
  }
  return (numeric * 100).toFixed(1) + "%";
}

function renderResult(data, file, duration) {
  if (!uploadPanel) {
    return;
  }

  resultFields.filename.textContent = file.name;
  resultFields.score.textContent = data.score ?? "--";
  resultFields.label.textContent = data.predicted_label_name ?? "--";
  resultFields.size.textContent = formatBytes(file.size);
  resultFields.duration.textContent = formatDuration(duration);
  resultFields.confidence.textContent = formatPercent(data.confidence);
  resultFields.frames.textContent = data.total_frames ?? "--";
  resultFields.model.textContent = data.pose_model_size ?? getSelectedModelSize();
  resultFields.probLow.textContent = formatPercent(data.probabilities && data.probabilities.low);
  resultFields.probMid.textContent = formatPercent(data.probabilities && data.probabilities.mid);
  resultFields.probHigh.textContent = formatPercent(data.probabilities && data.probabilities.high);

  setUploadState("result");
}

if (uploadAgain && videoUpload) {
  uploadAgain.addEventListener("click", function () {
    videoUpload.value = "";
    setUploadState("idle");
    videoUpload.click();
  });
}

if (videoUpload) {
  videoUpload.addEventListener("change", function () {
    const file = videoUpload.files[0];

    if (!file) {
      return;
    }

    if (file.size > maxSize) {
      alert("Please upload an mp4 file smaller than 150 MB.");
      videoUpload.value = "";
      return;
    }

    if (!file.name.toLowerCase().endsWith(".mp4")) {
      alert("Only mp4 files are accepted.");
      videoUpload.value = "";
      return;
    }

    const video = document.createElement("video");
    video.preload = "metadata";
    video.onloadedmetadata = function () {
      URL.revokeObjectURL(video.src);

      if (video.duration > maxTime) {
        alert("Please upload a video shorter than 90 seconds.");
        videoUpload.value = "";
        return;
      }

      uploadFile(file, video.duration);
    };

    video.src = URL.createObjectURL(file);
  });
}

function uploadFile(file, duration) {
  const formData = new FormData();
  formData.append("video", file);
  formData.append("model_size", getSelectedModelSize());

  setUploadState("loading");
  if (uploadLoadingFilename) {
    uploadLoadingFilename.textContent = file.name;
  }

  fetch("http://127.0.0.1:5000/upload", {
    method: "POST",
    body: formData
  })
    .then(function (response) {
      return response.json().then(function (data) {
        if (!response.ok) {
          throw new Error(data.error || data.message || "Upload failed.");
        }
        return data;
      });
    })
    .then(function (data) {
      console.log(data);
      renderResult(data, file, duration);
    })
    .catch(function (error) {
      console.log(error);
      setUploadState("idle");
      alert("Upload or inference failed: " + error.message);
    });
}


// Scroll Animation
const revealElements = document.querySelectorAll(".reveal");

function revealOnScroll() {
  for (let i = 0; i < revealElements.length; i++) {
    const windowHeight = window.innerHeight;
    const elementTop = revealElements[i].getBoundingClientRect().top;
    const elementBottom = revealElements[i].getBoundingClientRect().bottom;
    const revealPoint = 120;

    if (elementTop < windowHeight - revealPoint && elementBottom > revealPoint) {
      revealElements[i].classList.add("active");
    } else {
      revealElements[i].classList.remove("active");
    }
  }
}

window.addEventListener("scroll", revealOnScroll);
revealOnScroll();

